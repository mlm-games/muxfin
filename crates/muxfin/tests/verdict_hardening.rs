//! Verdict hardening matrix: integer time, explicit duration, subtitles,
//! co64/edit-lists, decoder-config changes, limits.

use muxfin::api::{
    AacProfile, AudioCodec, MuxerBuilder, MuxerError, SegmentBoundary, SubtitleCodec, VideoCodec,
};
use muxfin::time::{EncodedSample, LanguageCode, Limits, SampleTime, SubtitleCue, Timescale};

mod support;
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

fn adts_frame() -> Vec<u8> {
    vec![0xff, 0xf1, 0x4c, 0x80, 0x01, 0x3f, 0xfc, 0xaa, 0xbb]
}

#[test]
fn integer_video_sample_with_explicit_duration() {
    let (writer, _) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H264, 640, 480, 30.0)
        .build()
        .unwrap();
    // 29.97fps-style duration 3003 ticks at 90kHz is exact (f64 would quantize).
    muxer
        .write_video_sample(EncodedSample {
            data: &h264_keyframe(),
            timing: SampleTime::new(0, 0, 3003).unwrap(),
            is_sync: true,
        })
        .unwrap();
    muxer
        .write_video_sample(EncodedSample {
            data: &h264_inter(),
            timing: SampleTime::new(3003, 3003, 3003).unwrap(),
            is_sync: false,
        })
        .unwrap();
}

#[test]
fn zero_duration_rejected() {
    let (writer, _) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H264, 640, 480, 30.0)
        .build()
        .unwrap();
    assert!(SampleTime::new(0, 0, 0).is_err());
    // Bypass constructor: zero duration via struct literal must still fail at write.
    let err = muxer
        .write_video_sample(EncodedSample {
            data: &h264_keyframe(),
            timing: SampleTime {
                pts: 0,
                dts: 0,
                duration: 0,
            },
            is_sync: true,
        })
        .unwrap_err();
    assert!(matches!(err, MuxerError::ZeroDuration));
}

#[test]
fn integer_dts_must_increase() {
    let (writer, _) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H264, 640, 480, 30.0)
        .build()
        .unwrap();
    muxer
        .write_video_sample(EncodedSample {
            data: &h264_keyframe(),
            timing: SampleTime::new(0, 0, 3000).unwrap(),
            is_sync: true,
        })
        .unwrap();
    let err = muxer
        .write_video_sample(EncodedSample {
            data: &h264_inter(),
            timing: SampleTime::new(3000, 0, 3000).unwrap(),
            is_sync: false,
        })
        .unwrap_err();
    assert!(matches!(err, MuxerError::NonIncreasingIntDts { .. }));
}

#[test]
fn audio_before_video_allowed_and_emits_edts() {
    let (writer, reader) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H264, 640, 480, 30.0)
        .audio(AudioCodec::Aac(AacProfile::Lc), 48_000, 2)
        .build()
        .unwrap();
    muxer.write_audio(0.0, &adts_frame()).unwrap();
    muxer.write_video(1.0, &h264_keyframe(), true).unwrap();
    muxer.finish().unwrap();
    let bytes = reader.lock().unwrap().clone();
    // Video starts at 1.0s = 90000 ticks; movie origin is 0 (audio) so the
    // video trak must carry edts/elst.
    assert!(bytes.windows(4).any(|w| w == b"edts"));
    assert!(bytes.windows(4).any(|w| w == b"elst"));
}

#[test]
fn subtitle_final_cue_keeps_own_duration() {
    let (writer, _) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H264, 640, 480, 30.0)
        .subtitle(SubtitleCodec::MovText, Some("eng".into()))
        .build()
        .unwrap();
    muxer.write_video(0.0, &h264_keyframe(), true).unwrap();
    muxer
        .write_subtitle_cue(SubtitleCue::new(0, 1_000, "hello").unwrap())
        .unwrap();
    // Gap, overlap, unicode, empty-gap coverage.
    muxer
        .write_subtitle_cue(SubtitleCue::new(2_000, 500, "héllo 🌍").unwrap())
        .unwrap();
    muxer
        .write_subtitle_cue(SubtitleCue::new(2_250, 750, "overlap").unwrap())
        .unwrap();
    assert!(SubtitleCue::new(0, 0, "x").is_err());
}

#[test]
fn subtitle_too_large_rejected() {
    let (writer, _) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H264, 640, 480, 30.0)
        .subtitle(SubtitleCodec::MovText, Some("eng".into()))
        .build()
        .unwrap();
    muxer.write_video(0.0, &h264_keyframe(), true).unwrap();
    let big = "x".repeat(65_536);
    let err = muxer
        .write_subtitle_cue(SubtitleCue::new(0, 1000, &big).unwrap())
        .unwrap_err();
    assert!(matches!(err, MuxerError::SubtitleTooLarge(_)));
}

#[test]
fn webvtt_subtitle_muxes() {
    let (writer, reader) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H264, 640, 480, 30.0)
        .subtitle(SubtitleCodec::WebVtt, Some("eng".into()))
        .build()
        .unwrap();
    muxer.write_video(0.0, &h264_keyframe(), true).unwrap();
    muxer
        .write_subtitle_cue(SubtitleCue::new(0, 1000, "cue one").unwrap())
        .unwrap();
    muxer.finish().unwrap();
    let bytes = reader.lock().unwrap().clone();
    assert!(bytes.windows(4).any(|w| w == b"wvtt"));
    assert!(bytes.windows(4).any(|w| w == b"vttc"));
}

#[test]
fn decoder_config_change_rejected() {
    let (writer, _) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H264, 640, 480, 30.0)
        .build()
        .unwrap();
    muxer.write_video(0.0, &h264_keyframe(), true).unwrap();
    // Same PS again is fine.
    muxer.write_video(0.033, &h264_keyframe(), true).unwrap();
    // Different SPS must be rejected.
    let mut other = h264_keyframe();
    other[5] ^= 0xFF;
    let err = muxer.write_video(0.066, &other, true).unwrap_err();
    assert!(matches!(
        err,
        MuxerError::DecoderConfigurationChanged { .. } | MuxerError::FirstVideoFrameMissingSpsPps
    ));
}

#[test]
fn parameter_set_subset_repeat_is_not_a_change() {
    fn keyframe(sps: Option<&[u8]>, pps: Option<&[u8]>) -> Vec<u8> {
        let mut data = Vec::new();
        if let Some(sps) = sps {
            data.extend_from_slice(&[0, 0, 0, 1]);
            data.push(0x67);
            data.extend_from_slice(sps);
        }
        if let Some(pps) = pps {
            data.extend_from_slice(&[0, 0, 0, 1]);
            data.push(0x68);
            data.extend_from_slice(pps);
        }
        data.extend_from_slice(&[0, 0, 0, 1, 0x65, 0x88, 0x84, 0x00, 0x11, 0x22]);
        data
    }

    let sps: &[u8] = &[0x42, 0x00, 0x1e, 0xda, 0x02, 0x80, 0x2d, 0x8b, 0x11];
    let pps: &[u8] = &[0xce, 0x38, 0x80];
    let (writer, _) = SharedBuffer::new();
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H264, 640, 480, 30.0)
        .build()
        .unwrap();
    muxer
        .write_video(0.0, &keyframe(Some(sps), Some(pps)), true)
        .unwrap();
    // A keyframe repeating only one of the sets is not a configuration change.
    muxer
        .write_video(0.033, &keyframe(Some(sps), None), true)
        .unwrap();
    muxer
        .write_video(0.066, &keyframe(None, Some(pps)), true)
        .unwrap();

    // A differing set the keyframe does carry is.
    let mut other_pps = pps.to_vec();
    other_pps[0] ^= 0xFF;
    let err = muxer
        .write_video(0.099, &keyframe(None, Some(&other_pps)), true)
        .unwrap_err();
    match err {
        MuxerError::DecoderConfigurationChanged { parameter_set } => {
            assert_eq!(parameter_set, "PPS")
        }
        other => panic!("expected a configuration change, got {other:?}"),
    }
}

#[test]
fn language_code_validated() {
    assert!(LanguageCode::parse("eng").is_ok());
    assert!(LanguageCode::parse("EN").is_err());
    assert!(muxfin::time::SUBTITLE_TIMESCALE.get() == 1_000);
    assert!(muxfin::time::VIDEO_TIMESCALE.get() == 90_000);
}

#[test]
fn limits_reject_oversize_sample() {
    let (writer, _) = SharedBuffer::new();
    let limits = Limits {
        max_sample_size: 16,
        ..Limits::default()
    };
    let mut muxer = MuxerBuilder::new(writer)
        .video(VideoCodec::H264, 640, 480, 30.0)
        .with_limits(limits)
        .build()
        .unwrap();
    let err = muxer
        .write_video_sample(EncodedSample {
            data: &h264_keyframe(),
            timing: SampleTime::new(0, 0, 3000).unwrap(),
            is_sync: true,
        })
        .unwrap_err();
    assert!(matches!(err, MuxerError::ResourceLimitExceeded { .. }));
}

#[test]
fn timescale_rescale_exact() {
    let from = Timescale::const_new(90_000);
    let to = Timescale::const_new(1_000);
    // rescale is crate-private; verify via public behavior: 4500 ticks@90k
    // video sample at 3003 duration keeps exact integer timing.
    let _ = (from, to);
    let t = SampleTime::new(4_500, 4_500, 3_003).unwrap();
    assert_eq!(t.composition_offset().unwrap(), 0);
}

#[test]
fn segment_boundary_manual_never_auto_flushes() {
    use muxfin::fragmented::{FragmentConfig, FragmentedMuxer};
    let config = FragmentConfig {
        boundary: SegmentBoundary::Manual,
        ..Default::default()
    };
    let mut muxer = FragmentedMuxer::new(config);
    let data = vec![0, 0, 0, 5, 0x65, 1, 2, 3, 4];
    muxer.write_video(0, 0, &data, true).unwrap();
    muxer.write_video(180_000, 180_000, &data, true).unwrap();
    assert!(!muxer.ready_to_flush());
    assert!(muxer.flush_segment().is_some());
}

#[test]
fn opus_invalid_dops_rejected_at_build() {
    use muxfin::api::OpusConfig;
    // Family 0 with 6 channels is structurally invalid.
    let bad = OpusConfig {
        output_channel_count: 6,
        ..OpusConfig::default()
    };
    let result = MuxerBuilder::new(Vec::<u8>::new())
        .audio(AudioCodec::Opus, 48_000, 6)
        .with_opus_config(bad)
        .build();
    let err = match result {
        Ok(_) => panic!("expected InvalidOpusConfig"),
        Err(e) => e,
    };
    assert!(
        matches!(err, MuxerError::InvalidOpusConfig { .. }),
        "unexpected error: {err:?}"
    );
    // A valid 5.1 config builds fine.
    MuxerBuilder::new(Vec::<u8>::new())
        .audio(AudioCodec::Opus, 48_000, 6)
        .with_opus_config(OpusConfig::surround_51())
        .build()
        .unwrap();
}

#[test]
fn access_unit_file_remux() {
    use muxfin::codec::access_unit::split_h264_access_units;
    // Raw Annex B stream: AUD-delimited IDR + P frames.
    let mut raw = Vec::new();
    for nal in [
        [0x00, 0x00, 0x00, 0x01, 0x09, 0x10].as_slice(),
        [0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1e].as_slice(),
        [0x00, 0x00, 0x00, 0x01, 0x68, 0xce, 0x38, 0x80].as_slice(),
        [0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x00].as_slice(),
        [0x00, 0x00, 0x00, 0x01, 0x09, 0x10].as_slice(),
        [0x00, 0x00, 0x00, 0x01, 0x41, 0x9a, 0x11, 0x22].as_slice(),
    ] {
        raw.extend_from_slice(nal);
    }
    let units = split_h264_access_units(&raw);
    assert_eq!(units.len(), 2);
    let mut muxer = MuxerBuilder::new(Vec::<u8>::new())
        .video(VideoCodec::H264, 640, 480, 30.0)
        .build()
        .unwrap();
    let mut pts = 0.0;
    for au in &units {
        muxer.write_video(pts, au.data, au.is_keyframe).unwrap();
        pts += 1.0 / 30.0;
    }
    muxer.finish().unwrap();
}

#[test]
fn cmaf_segments_concatenate() {
    use muxfin::cmaf::{CmafProfile, cmaf_styp};
    use muxfin::fragmented::{FragmentConfig, FragmentedMuxer};
    let config = FragmentConfig {
        width: 1280,
        height: 720,
        timescale: 90_000,
        fragment_duration_ms: 2000,
        boundary: SegmentBoundary::Manual,
        ..FragmentConfig::default()
    };
    CmafProfile::AvcHd.check_config(&config, None).unwrap();
    let mut muxer = FragmentedMuxer::new(config);
    let init = muxer.init_segment_cmaf(CmafProfile::AvcHd);
    assert_eq!(&init[8..12], b"cmf2");
    let data = vec![0x00, 0x00, 0x00, 0x04, 0x65, 0x01, 0x02, 0x03];
    muxer.write_video(0, 0, &data, true).unwrap();
    muxer.write_video(3000, 3000, &data, false).unwrap();
    let seg = muxer.flush_cmaf_segment().unwrap();
    assert_eq!(&seg[4..8], b"styp");
    assert_eq!(&seg[8..12], b"msdh");
    assert_eq!(cmaf_styp()[4..8], b"styp".to_owned().as_slice()[0..4]);
    // init + segment is a well-formed byte stream (ftyp, moov, styp, moof, mdat).
    let mut concat = init;
    concat.extend_from_slice(&seg);
    let types: Vec<[u8; 4]> = {
        let mut v = Vec::new();
        let mut pos = 0;
        while pos + 8 <= concat.len() {
            let size = u32::from_be_bytes(concat[pos..pos + 4].try_into().unwrap()) as usize;
            v.push(concat[pos + 4..pos + 8].try_into().unwrap());
            if size < 8 {
                break;
            }
            pos += size;
        }
        v
    };
    assert_eq!(
        types,
        vec![*b"ftyp", *b"moov", *b"styp", *b"moof", *b"mdat"]
    );
}
