//! The `hvcC` record is derived from the SPS: profile, tier, level,
//! constraints, conformance point and the parameter set arrays.

mod support;

use muxfin::api::{MuxerBuilder, VideoCodec};
use support::SharedBuffer;

// VPS/SPS/PPS captured from a Main-profile stream (emulation prevention
// included), with the driver's own values: profile 1, compatibility flags for
// Main + Main 10, constraints 0xB0…, level 63, 4:2:0 8-bit, no sub-layers.
const VPS: &[u8] = &[
    0x40, 0x01, 0x0c, 0x01, 0xff, 0xff, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0xb0, 0x00, 0x00, 0x03,
    0x00, 0x00, 0x03, 0x00, 0x3f, 0x2c, 0x0c, 0x00, 0x00, 0x03, 0x00, 0x04, 0x00, 0x00, 0x03, 0x00,
    0x7b, 0xa0,
];
const SPS: &[u8] = &[
    0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0xb0, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03,
    0x00, 0x3f, 0xa0, 0x05, 0x02, 0x01, 0x71, 0xf2, 0xe2, 0x4b, 0x92, 0x4d, 0xa3, 0x01, 0x68, 0x08,
    0x00, 0x00, 0x03, 0x00, 0x08, 0x00, 0x00, 0x03, 0x00, 0xf6, 0xbe, 0x10, 0x08, 0x20,
];
const PPS: &[u8] = &[0x44, 0x01, 0xc0, 0x62, 0x09, 0x30, 0x22, 0x40];

fn hevc_keyframe() -> Vec<u8> {
    let mut data = Vec::new();
    for nal in [VPS, SPS, PPS] {
        data.extend_from_slice(&[0, 0, 0, 1]);
        data.extend_from_slice(nal);
    }
    // IDR_W_RADL slice segment (payload contents do not matter here).
    data.extend_from_slice(&[0, 0, 0, 1, 0x26, 0x01, 0xaf, 0x18, 0x2f, 0xf6, 0xcb]);
    data
}

#[test]
fn hvcc_matches_the_streams_sps() {
    let (writer, buffer) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H265, 640, 480, 30.0)
        .build()
        .unwrap();
    muxer.write_video(0.0, &hevc_keyframe(), true).unwrap();
    muxer.finish().unwrap();
    let produced = buffer.lock().unwrap().clone();

    let mut expected = vec![
        1,    // configurationVersion
        0x01, // profile_space 0, tier 0, profile_idc 1 (Main)
        0x60, 0x00, 0x00, 0x00, // compatibility: Main + Main 10
        0xb0, 0x00, 0x00, 0x00, 0x00, 0x00, // constraint flags
        0x3f, // level 63
        0xf0, 0x00, // min_spatial_segmentation_idc 0
        0xfc, // parallelismType 0
        0xfd, // chromaFormat 1 (4:2:0)
        0xf8, // bitDepthLumaMinus8 0
        0xf8, // bitDepthChromaMinus8 0
        0x00, 0x00, // avgFrameRate 0
        0x0f, // constantFrameRate 0, numTemporalLayers 1, temporalIdNested 1, lengthSizeMinusOne 3
        0x03, // numOfArrays
    ];
    for (nal_type, nal) in [(0x80u8 | 32, VPS), (0x80 | 33, SPS), (0x80 | 34, PPS)] {
        expected.push(nal_type);
        expected.extend_from_slice(&1u16.to_be_bytes());
        expected.extend_from_slice(&(nal.len() as u16).to_be_bytes());
        expected.extend_from_slice(nal);
    }

    let found = produced
        .windows(4)
        .position(|w| w == b"hvcC")
        .map(|start| {
            let size = u32::from_be_bytes(produced[start - 4..start].try_into().unwrap()) as usize;
            produced[start + 4..start - 4 + size].to_vec()
        })
        .unwrap_or_default();
    let hex = |v: &[u8]| v.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert_eq!(hex(&found), hex(&expected), "hvcC payload mismatch");
}

#[test]
fn hvcc_has_three_well_formed_arrays() {
    let (writer, buffer) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H265, 640, 480, 30.0)
        .build()
        .unwrap();
    muxer.write_video(0.0, &hevc_keyframe(), true).unwrap();
    muxer.finish().unwrap();
    let produced = buffer.lock().unwrap().clone();

    let start = produced
        .windows(4)
        .position(|w| w == b"hvcC")
        .expect("hvcC box");
    let size = u32::from_be_bytes(produced[start - 4..start].try_into().unwrap()) as usize;
    let payload = &produced[start + 4..start - 4 + size];

    assert_eq!(payload[22], 3, "three NAL arrays");
    let mut offset = 23;
    for expected_type in [32u8, 33, 34] {
        let array = payload[offset];
        assert_eq!(array & 0x7f, expected_type, "array nal_unit_type");
        let count = u16::from_be_bytes([payload[offset + 1], payload[offset + 2]]) as usize;
        assert_eq!(count, 1);
        offset += 3;
        for _ in 0..count {
            let len = u16::from_be_bytes([payload[offset], payload[offset + 1]]) as usize;
            offset += 2 + len;
        }
    }
    assert_eq!(offset, payload.len(), "no stray bytes after the arrays");
}
