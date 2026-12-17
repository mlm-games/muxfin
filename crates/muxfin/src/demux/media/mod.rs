use std::fs::File;
use std::io::{self, Cursor};
use std::path::Path;

use symphonia::core::errors::{Error, Result};
use symphonia::core::formats::{FormatReader, SeekMode, SeekTo, Track, TrackType, probe::Hint};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::packet::Packet;
use symphonia::core::units::{Time, TimeBase};

pub mod ivf;
mod video;
pub use video::{VideoCodecKind, VideoReader, codec_name, decoder_config};

pub fn open_mss_from_path(path: &Path) -> io::Result<(MediaSourceStream<'static>, Option<String>)> {
    let file = File::open(path)?;
    let extension = path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_lowercase);
    Ok((
        MediaSourceStream::new(Box::new(file), Default::default()),
        extension,
    ))
}

pub fn open_mss_from_bytes<B: AsRef<[u8]> + Send + Sync + 'static>(
    bytes: B,
    extension: Option<&str>,
) -> (MediaSourceStream<'static>, Option<String>) {
    let source = Cursor::new(bytes);
    (
        MediaSourceStream::new(Box::new(source), Default::default()),
        extension.map(str::to_lowercase),
    )
}

pub fn probe<'a>(
    stream: MediaSourceStream<'a>,
    extension: Option<&str>,
) -> Result<Box<dyn FormatReader + 'a>> {
    let mut hint = Hint::new();
    if let Some(extension) = extension {
        hint.with_extension(extension);
    }
    symphonia::default::get_probe().probe(&hint, stream, Default::default(), Default::default())
}

pub fn track(reader: &dyn FormatReader, kind: TrackType) -> Option<&Track> {
    reader
        .default_track(kind)
        .or_else(|| reader.first_track_known_codec(kind))
}

pub fn next_playback_packet(reader: &mut dyn FormatReader) -> Result<Option<Packet>> {
    match reader.next_packet() {
        Err(Error::IoError(e)) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(None),
        other => other,
    }
}

pub fn next_for_track(reader: &mut dyn FormatReader, id: u32) -> Result<Option<Packet>> {
    while let Some(packet) = reader.next_packet()? {
        if packet.track_id == id {
            return Ok(Some(packet));
        }
    }
    Ok(None)
}

pub fn packet_pts_us(packet: &Packet, base: &TimeBase) -> i64 {
    let numerator = i128::from(packet.pts.get()) * i128::from(base.numer.get()) * 1_000_000;
    let denominator = i128::from(base.denom.get());
    let rounded = (numerator + numerator.signum() * (denominator / 2)) / denominator;
    rounded.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

pub fn seek(
    reader: &mut dyn FormatReader,
    id: Option<u32>,
    time: Time,
    mode: SeekMode,
) -> Result<()> {
    reader
        .seek(mode, SeekTo::Time { time, track_id: id })
        .map(|_| ())
}

pub fn seek_to_sync_sample(
    reader: &mut dyn FormatReader,
    id: u32,
    base: TimeBase,
    codec: VideoCodecKind,
    target: Time,
) -> Result<()> {
    eprintln!(
        "muxfin seek target={:?} base={:?} ts={:?}",
        target,
        base,
        base.calc_timestamp(target)
    );
    macro_rules! seek_at {
        ($label:expr, $time:expr, $mode:expr) => {{
            let result = seek(reader, Some(id), $time, $mode);
            eprintln!("muxfin seek {} at {:?}: {:?}", $label, $time, result);
            result?;
        }};
    }
    seek_at!("initial", target, SeekMode::Coarse);
    let Some(first) = next_for_track(reader, id)? else {
        seek_at!("empty", target, SeekMode::Coarse);
        return Ok(());
    };
    let landing = base.calc_time_saturating(first.pts);
    if landing <= target && codec.packet_is_sync(&first.data) {
        seek_at!("sync", landing, SeekMode::Coarse);
        return Ok(());
    }
    let mut end = landing.min(target).as_secs_f64();
    for power in 0..8 {
        let start = (end - f64::from(1 << power)).max(0.0);
        let time = Time::try_from_secs_f64(start).unwrap_or(Time::ZERO);
        seek_at!("window", time, SeekMode::Accurate);
        let mut best = None;
        while let Some(packet) = next_for_track(reader, id)? {
            let pts = base.calc_time_saturating(packet.pts);
            if pts > target {
                break;
            }
            if codec.packet_is_sync(&packet.data) {
                best = Some(packet.pts);
            }
        }
        if let Some(sync) = best {
            seek_at!("best", base.calc_time_saturating(sync), SeekMode::Coarse);
            return Ok(());
        }
        if start == 0.0 {
            break;
        }
        end = start;
    }
    seek_at!("zero", Time::ZERO, SeekMode::Accurate);
    Ok(())
}

#[derive(Debug, thiserror::Error)]
pub enum DemuxError {
    #[error("IO: {0}")]
    Io(#[from] io::Error),
    #[error("Symphonia: {0}")]
    Symphonia(#[from] Error),
    #[error("No video track")]
    NoVideoTrack,
    #[error("Unsupported format: {0}")]
    UnsupportedFormat(String),
    #[error("{0}")]
    Other(String),
}

pub type DemuxResult<T> = std::result::Result<T, DemuxError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoContainer {
    Mp4,
    Mkv,
    WebM,
    Avi,
    Ivf,
    Ogg,
    Unknown,
}

impl VideoContainer {
    pub fn from_extension(extension: Option<&str>) -> Self {
        match extension.unwrap_or_default().to_ascii_lowercase().as_str() {
            "isomp4" | "mp4" | "mov" | "m4v" | "3gp" => Self::Mp4,
            "matroska" | "mkv" => Self::Mkv,
            "webm" => Self::WebM,
            "avi" => Self::Avi,
            "ivf" => Self::Ivf,
            "ogg" | "ogv" => Self::Ogg,
            _ => Self::Unknown,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Mp4 => "MP4",
            Self::Mkv => "Matroska",
            Self::WebM => "WebM",
            Self::Avi => "AVI",
            Self::Ivf => "IVF",
            Self::Ogg => "Ogg",
            Self::Unknown => "Unknown",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DemuxedSample {
    pub data: Vec<u8>,
    pub pts_us: i64,
    pub is_sync: bool,
    pub is_eos: bool,
}

impl DemuxedSample {
    pub fn new(data: Vec<u8>, pts_us: i64, is_sync: bool) -> Self {
        Self {
            data,
            pts_us,
            is_sync,
            is_eos: false,
        }
    }

    pub fn eos() -> Self {
        Self {
            is_eos: true,
            ..Self::new(Vec::new(), 0, false)
        }
    }
}

pub trait Demuxer: Send {
    fn container(&self) -> VideoContainer;
    fn width(&self) -> u32;
    fn height(&self) -> u32;
    fn timescale(&self) -> u32;
    fn total_samples(&self) -> u32;
    fn codec_name(&self) -> &str;
    fn fourcc(&self) -> u32;
    fn codec_description(&self) -> &[u8];
    fn next_sample(&mut self) -> DemuxResult<Option<DemuxedSample>>;
    fn seek_to_sample(&mut self, sample_id: u32) -> DemuxResult<()>;
    fn seek_to_time_us(&mut self, target_us: i64) -> DemuxResult<()>;
    fn reset(&mut self) -> DemuxResult<()>;
    fn format_name(&self) -> &'static str {
        self.container().name()
    }
}

pub fn open_demuxer(path: &Path) -> DemuxResult<Box<dyn Demuxer>> {
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    open_demuxer_from_reader(file, size)
}

pub fn open_demuxer_from_reader<R: MediaSource + 'static>(
    mut reader: R,
    size: u64,
) -> DemuxResult<Box<dyn Demuxer>> {
    let mut magic = [0; 4];
    reader.read_exact(&mut magic)?;
    reader.rewind()?;
    if &magic == b"DKIF" {
        Ok(Box::new(ivf::IvfDemuxer::from_reader(reader, size)?))
    } else {
        Ok(Box::new(VideoReader::from_reader(reader, size)?))
    }
}
