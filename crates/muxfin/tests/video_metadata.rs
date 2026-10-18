//! Colour and HDR metadata: `colr`/`mdcv`/`clli`/`pasp` in the MP4 sample
//! entry, and the Matroska `Colour` element.

mod support;

use muxfin::api::{ColourInfo, MasteringDisplay, MuxerBuilder, VideoCodec};
use support::SharedBuffer;

fn h264_keyframe() -> Vec<u8> {
    vec![
        0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1e, 0xda, 0x02, 0x80, 0x2d, 0x8b, 0x11, // SPS
        0, 0, 0, 1, 0x68, 0xce, 0x38, 0x80, // PPS
        0, 0, 0, 1, 0x65, 0x88, 0x84, 0x00, 0x11, 0x22, // IDR
    ]
}

fn h264_inter() -> Vec<u8> {
    vec![0, 0, 0, 1, 0x41, 0x9a, 0x11, 0x22, 0x33]
}

fn assert_has(haystack: &[u8], needle: &[u8], what: &str) {
    assert!(
        haystack.windows(needle.len()).any(|w| w == needle),
        "{what} missing from the output"
    );
}

fn assert_lacks(haystack: &[u8], needle: &[u8], what: &str) {
    assert!(
        !haystack.windows(needle.len()).any(|w| w == needle),
        "{what} unexpectedly present"
    );
}

fn box_bytes(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut v = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
    v.extend_from_slice(fourcc);
    v.extend_from_slice(payload);
    v
}

#[test]
fn mp4_sample_entry_carries_colour_and_hdr() {
    let colour = ColourInfo {
        primaries: 9,
        transfer: 14,
        matrix: 9,
        full_range: false,
    };
    let display = MasteringDisplay::bt2020(1000.0, 0.05);
    let (writer, buffer) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H264, 640, 480, 30.0)
        .video_colour(colour)
        .video_mastering_display(display)
        .video_content_light(1000, 400)
        .video_pixel_aspect_ratio(4, 3)
        .build()
        .unwrap();
    muxer.write_video(0.0, &h264_keyframe(), true).unwrap();
    muxer.write_video(0.033, &h264_inter(), false).unwrap();
    muxer.finish().unwrap();
    let produced = buffer.lock().unwrap().clone();

    let mut nclx = b"nclx".to_vec();
    nclx.extend_from_slice(&9u16.to_be_bytes());
    nclx.extend_from_slice(&14u16.to_be_bytes());
    nclx.extend_from_slice(&9u16.to_be_bytes());
    nclx.push(0);
    assert_has(&produced, &box_bytes(b"colr", &nclx), "colr (nclx)");
    assert_has(&produced, &box_bytes(b"mdcv", &display.to_bytes()), "mdcv");
    let mut clli = 1000u16.to_be_bytes().to_vec();
    clli.extend_from_slice(&400u16.to_be_bytes());
    assert_has(&produced, &box_bytes(b"clli", &clli), "clli");
    let mut pasp = 4u32.to_be_bytes().to_vec();
    pasp.extend_from_slice(&3u32.to_be_bytes());
    assert_has(&produced, &box_bytes(b"pasp", &pasp), "pasp");
}

#[test]
fn mp4_without_metadata_writes_no_colour_boxes() {
    let (writer, buffer) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H264, 640, 480, 30.0)
        .build()
        .unwrap();
    muxer.write_video(0.0, &h264_keyframe(), true).unwrap();
    muxer.finish().unwrap();
    let produced = buffer.lock().unwrap().clone();
    assert_lacks(&produced, b"colr", "colr");
    assert_lacks(&produced, b"mdcv", "mdcv");
    assert_lacks(&produced, b"clli", "clli");
    assert_lacks(&produced, b"pasp", "pasp");
}

#[test]
fn mkv_track_carries_colour_element() {
    let (writer, buffer) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H264, 640, 480, 30.0)
        .video_colour(ColourInfo {
            primaries: 9,
            transfer: 14,
            matrix: 9,
            full_range: true,
        })
        .video_mastering_display(MasteringDisplay::bt2020(1000.0, 0.05))
        .video_content_light(1000, 400)
        .build_mkv()
        .unwrap();
    muxer.write_video(0.0, &h264_keyframe(), true).unwrap();
    muxer.finish().unwrap();
    let produced = buffer.lock().unwrap().clone();

    // Colour (0x55B0) with MatrixCoefficients (0x55B1) = 9, Range (0x55B9) = 2
    // (full), Primaries (0x55BB) = 9, TransferCharacteristics (0x55BA) = 14.
    assert_has(&produced, &[0x55, 0xB0], "Colour element");
    assert_has(&produced, &[0x55, 0xB1, 0x81, 0x09], "MatrixCoefficients");
    assert_has(&produced, &[0x55, 0xB9, 0x81, 0x02], "Range");
    assert_has(&produced, &[0x55, 0xBB, 0x81, 0x09], "Primaries");
    assert_has(
        &produced,
        &[0x55, 0xBA, 0x81, 0x0E],
        "TransferCharacteristics",
    );
    assert_has(&produced, &[0x55, 0xBC], "MaxCLL");
    assert_has(&produced, &[0x55, 0xBD], "MaxFALL");
    // MasteringMetadata (0x55D0) with every chromaticity and both luminances.
    assert_has(&produced, &[0x55, 0xD0], "MasteringMetadata");
    assert_has(&produced, &[0x55, 0xD1], "PrimaryRChromaticityX");
    assert_has(&produced, &[0x55, 0xDA], "LuminanceMin");
}

#[test]
fn mkv_hdr_only_metadata_defaults_the_codes() {
    let (writer, buffer) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H264, 640, 480, 30.0)
        .video_content_light(1000, 400)
        .build_mkv()
        .unwrap();
    muxer.write_video(0.0, &h264_keyframe(), true).unwrap();
    muxer.finish().unwrap();
    let produced = buffer.lock().unwrap().clone();
    assert_has(&produced, &[0x55, 0xB0], "Colour element");
    // Unspecified codes (H.273 value 2) where the caller said nothing.
    assert_has(&produced, &[0x55, 0xB1, 0x81, 0x02], "MatrixCoefficients");
    assert_has(&produced, &[0x55, 0xBC], "MaxCLL");
}
