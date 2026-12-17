#![cfg(feature = "media")]

use muxfin::demux::media::{self, VideoCodecKind};
use std::process::Command;
use symphonia::core::formats::TrackType;

#[test]
#[ignore = "requires ffmpeg encoders"]
fn read_and_seek_encoded_frames() {
    let dir = tempfile::tempdir().unwrap();
    for (ext, codec, name) in [
        ("mp4", "libx264", "H.264"),
        ("mkv", "libx264", "H.264"),
        ("webm", "libvpx-vp9", "VP9"),
        ("ivf", "libvpx", "VP8"),
    ] {
        let path = dir.path().join(format!("fixture.{ext}"));
        let mut command = Command::new("ffmpeg");
        command.args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=96x64:r=10:d=2",
        ]);
        if ext != "ivf" {
            command.args(["-f", "lavfi", "-i", "sine=d=2", "-c:a", "libopus"]);
        }
        assert!(
            command
                .args(["-c:v", codec, "-g", "10", "-bf", "0"])
                .arg(&path)
                .status()
                .unwrap()
                .success()
        );
        let mut video = media::open_demuxer(&path).unwrap();
        assert_eq!(video.codec_name(), name);
        assert_eq!((video.width(), video.height()), (96, 64));
        let mut frames = Vec::new();
        while let Some(frame) = video.next_sample().unwrap() {
            if frame.is_eos {
                break;
            }
            frames.push(frame);
        }
        assert_eq!(frames.len(), 20);
        assert!(frames[0].is_sync && frames[10].is_sync);
        if ext == "mkv" {
            for t in [0, 500_000, 1_000_000, 1_500_000, 1_900_000] {
                let mut probe = media::open_demuxer(&path).unwrap();
                let sought = probe.seek_to_time_us(t);
                let next = if sought.is_ok() {
                    probe.next_sample().map(|frame| frame.map(|f| f.pts_us))
                } else {
                    None
                };
                eprintln!("mkv probe {t}: seek {sought:?} next {next:?}");
            }
        }
        // A reader that has reached EOS cannot be repositioned by Symphonia's
        // isomp4 demuxer, so seek on a fresh reader as a player would.
        drop(video);
        let mut video = media::open_demuxer(&path).unwrap();
        video
            .seek_to_time_us(1_500_000)
            .unwrap_or_else(|e| panic!("{ext}: time seek: {e:?}"));
        let landing = video.next_sample().unwrap().unwrap();
        assert!(landing.is_sync);
        assert_eq!(landing.pts_us, frames[10].pts_us);
        video
            .seek_to_sample(2)
            .unwrap_or_else(|e| panic!("{ext}: sample seek: {e:?}"));
        assert_eq!(
            video.next_sample().unwrap().unwrap().pts_us,
            frames[1].pts_us
        );
        video
            .reset()
            .unwrap_or_else(|e| panic!("{ext}: reset: {e:?}"));
        assert_eq!(frames[0].data, video.next_sample().unwrap().unwrap().data);
        if ext == "ivf" {
            continue;
        }
        let (stream, hint) = media::open_mss_from_path(&path).unwrap();
        let mut reader = media::probe(stream, hint.as_deref()).unwrap();
        let audio = media::track(&*reader, TrackType::Audio).unwrap().id;
        let video = media::track(&*reader, TrackType::Video).unwrap();
        let kind =
            VideoCodecKind::from_params(video.codec_params.as_ref().unwrap().video().unwrap());
        let id = video.id;
        let mut audio_packets = 0;
        let mut sync = 0;
        while let Some(packet) = media::next_playback_packet(&mut *reader).unwrap() {
            audio_packets += usize::from(packet.track_id == audio);
            sync += usize::from(packet.track_id == id && kind.packet_is_sync(&packet.data));
        }
        assert!(audio_packets > 0 && sync >= 2);
    }
}
