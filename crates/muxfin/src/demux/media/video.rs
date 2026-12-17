use std::fs::File;
use std::path::Path;

use rediakit_bitstream::{
    avcc_to_annexb, nal_length_size_avcc, nal_length_size_hvcc, parse_avcc, parse_hvcc, sync,
};
use symphonia::core::codecs::video::{VideoCodecId, VideoCodecParameters, well_known::*};
use symphonia::core::formats::{FormatReader, SeekMode, TrackType};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::units::{Time, TimeBase};

use super::{DemuxError, DemuxResult, DemuxedSample, Demuxer, VideoContainer};

pub fn decoder_config(params: &VideoCodecParameters) -> &[u8] {
    use extra_data::*;
    let id = match params.codec {
        CODEC_ID_HEVC => VIDEO_EXTRA_DATA_ID_HEVC_DECODER_CONFIG,
        CODEC_ID_AV1 => VIDEO_EXTRA_DATA_ID_AV1_DECODER_CONFIG,
        CODEC_ID_VP9 => VIDEO_EXTRA_DATA_ID_VP9_DECODER_CONFIG,
        _ => VIDEO_EXTRA_DATA_ID_AVC_DECODER_CONFIG,
    };
    params
        .extra_data
        .iter()
        .find(|data| data.id == id)
        .or_else(|| params.extra_data.first())
        .map_or(&[], |data| data.data.as_ref())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoCodecKind {
    H264 { nal_len_size: usize },
    Hevc { nal_len_size: usize },
    Av1,
    Vp8,
    Vp9,
    Other,
}

impl VideoCodecKind {
    pub fn from_params(params: &VideoCodecParameters) -> Self {
        let data = decoder_config(params);
        match params.codec {
            CODEC_ID_H264 => Self::H264 {
                nal_len_size: nal_length_size_avcc(data).into(),
            },
            CODEC_ID_HEVC => Self::Hevc {
                nal_len_size: nal_length_size_hvcc(data).into(),
            },
            CODEC_ID_AV1 => Self::Av1,
            CODEC_ID_VP8 => Self::Vp8,
            CODEC_ID_VP9 => Self::Vp9,
            _ => Self::Other,
        }
    }

    pub fn packet_is_sync(self, data: &[u8]) -> bool {
        match self {
            Self::H264 { nal_len_size } => sync::h264_avcc_has_idr(data, nal_len_size),
            Self::Hevc { nal_len_size } => sync::hevc_hvcc_has_keyframe(data, nal_len_size),
            Self::Av1 => sync::av1_is_keyframe(data),
            Self::Vp8 => sync::vp8_is_keyframe(data),
            Self::Vp9 => sync::vp9_is_keyframe(data),
            Self::Other => false,
        }
    }
}

fn codec_info(id: VideoCodecId) -> (&'static str, u32) {
    match id {
        CODEC_ID_VP8 => ("VP8", u32::from_le_bytes(*b"VP80")),
        CODEC_ID_VP9 => ("VP9", u32::from_le_bytes(*b"VP90")),
        CODEC_ID_AV1 => ("AV1", u32::from_le_bytes(*b"AV01")),
        CODEC_ID_H264 => ("H.264", u32::from_le_bytes(*b"avc1")),
        CODEC_ID_HEVC => ("H.265", u32::from_le_bytes(*b"hev1")),
        CODEC_ID_THEORA => ("Theora", 0x316854),
        CODEC_ID_MPEG1 => ("MPEG-1", 0x31676d),
        CODEC_ID_MPEG2 => ("MPEG-2", 0x32676d),
        CODEC_ID_MPEG4 => ("MPEG-4", 0x33475034),
        CODEC_ID_MJPEG => ("MJPEG", 0x676d696d),
        CODEC_ID_H263 => ("H.263", 0x33363248),
        _ => ("Unknown", 0),
    }
}

pub fn codec_name(id: VideoCodecId) -> String {
    codec_info(id).0.to_owned()
}

pub struct VideoReader {
    reader: Box<dyn FormatReader>,
    id: u32,
    base: TimeBase,
    width: u32,
    height: u32,
    samples: u32,
    codec: VideoCodecKind,
    info: (&'static str, u32),
    config: Vec<u8>,
    needs_config: bool,
}

impl VideoReader {
    pub fn open(path: &Path) -> DemuxResult<Self> {
        let file = File::open(path)?;
        let size = file.metadata()?.len();
        Self::from_file(file, size)
    }

    pub fn from_file(file: File, size: u64) -> DemuxResult<Self> {
        Self::from_reader(file, size)
    }

    pub fn from_reader<R: MediaSource + 'static>(source: R, _size: u64) -> DemuxResult<Self> {
        let reader = super::probe(
            MediaSourceStream::new(Box::new(source), Default::default()),
            None,
        )?;
        let track = super::track(&*reader, TrackType::Video).ok_or(DemuxError::NoVideoTrack)?;
        let params = track
            .codec_params
            .as_ref()
            .and_then(|p| p.video())
            .ok_or(DemuxError::NoVideoTrack)?;
        let data = decoder_config(params);
        let config = match params.codec {
            CODEC_ID_H264 => parse_avcc(data),
            CODEC_ID_HEVC => parse_hvcc(data),
            _ => Vec::new(),
        };
        Ok(Self {
            id: track.id,
            base: track
                .time_base
                .unwrap_or_else(|| TimeBase::try_new(1, 1000).unwrap()),
            width: params.width.unwrap_or_default().into(),
            height: params.height.unwrap_or_default().into(),
            samples: track.num_frames.unwrap_or_default().min(u32::MAX.into()) as u32,
            codec: VideoCodecKind::from_params(params),
            info: codec_info(params.codec),
            config,
            needs_config: true,
            reader,
        })
    }
}

impl Demuxer for VideoReader {
    fn container(&self) -> VideoContainer {
        VideoContainer::from_extension(Some(self.reader.format_info().short_name))
    }
    fn width(&self) -> u32 {
        self.width
    }
    fn height(&self) -> u32 {
        self.height
    }
    fn timescale(&self) -> u32 {
        (f64::from(self.base.denom.get()) / f64::from(self.base.numer.get())).round() as u32
    }
    fn total_samples(&self) -> u32 {
        self.samples
    }
    fn codec_name(&self) -> &str {
        self.info.0
    }
    fn fourcc(&self) -> u32 {
        self.info.1
    }
    fn codec_description(&self) -> &[u8] {
        &self.config
    }

    fn next_sample(&mut self) -> DemuxResult<Option<DemuxedSample>> {
        let Some(packet) = super::next_for_track(&mut *self.reader, self.id)? else {
            return Ok(Some(DemuxedSample::eos()));
        };
        let pts = super::packet_pts_us(&packet, &self.base);
        let is_sync = self.codec.packet_is_sync(&packet.data);
        let mut data = match self.codec {
            VideoCodecKind::H264 { nal_len_size } | VideoCodecKind::Hevc { nal_len_size } => {
                avcc_to_annexb(&packet.data, nal_len_size)
            }
            _ => packet.data.into_vec(),
        };
        if self.needs_config && !self.config.is_empty() {
            data.splice(..0, self.config.iter().copied());
            self.needs_config = false;
        }
        Ok(Some(DemuxedSample::new(data, pts, is_sync)))
    }

    fn seek_to_sample(&mut self, sample_id: u32) -> DemuxResult<()> {
        self.reset()?;
        for _ in 0..sample_id {
            if super::next_for_track(&mut *self.reader, self.id)?.is_none() {
                break;
            }
        }
        Ok(())
    }

    fn seek_to_time_us(&mut self, target_us: i64) -> DemuxResult<()> {
        let time =
            Time::try_from_secs_f64(target_us.max(0) as f64 / 1_000_000.0).unwrap_or_default();
        if self.codec == VideoCodecKind::Other {
            super::seek(&mut *self.reader, Some(self.id), time, SeekMode::Coarse)?;
        } else {
            super::seek_to_sync_sample(&mut *self.reader, self.id, self.base, self.codec, time)?;
        }
        self.needs_config = true;
        Ok(())
    }

    fn reset(&mut self) -> DemuxResult<()> {
        super::seek(
            &mut *self.reader,
            Some(self.id),
            Time::ZERO,
            SeekMode::Accurate,
        )?;
        self.needs_config = true;
        Ok(())
    }
}
