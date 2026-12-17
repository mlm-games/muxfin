use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use super::{DemuxError, DemuxResult, DemuxedSample, Demuxer, VideoCodecKind, VideoContainer};

pub struct IvfDemuxer<R> {
    input: R,
    start: u64,
    end: u64,
    dimensions: (u16, u16),
    codec: VideoCodecKind,
    scale: u32,
    rate: u32,
    count: u32,
    index: u32,
}

impl IvfDemuxer<BufReader<File>> {
    pub fn open(path: &Path) -> DemuxResult<Self> {
        let file = File::open(path)?;
        let size = file.metadata()?.len();
        Self::from_reader(BufReader::new(file), size)
    }
}

impl<R: Read + Seek> IvfDemuxer<R> {
    pub fn from_reader(mut input: R, size: u64) -> DemuxResult<Self> {
        let mut header = [0; 32];
        input.read_exact(&mut header)?;
        let short = |i| u16::from_le_bytes([header[i], header[i + 1]]);
        let word = |i| u32::from_le_bytes(header[i..i + 4].try_into().unwrap());
        let start = u64::from(short(6));
        let (rate, scale) = (word(16), word(20));
        if &header[..4] != b"DKIF" || short(4) != 0 || start < 32 || rate == 0 || scale == 0 {
            return Err(DemuxError::Other("Invalid IVF header".into()));
        }
        let codec = match &header[8..12] {
            b"AV01" => VideoCodecKind::Av1,
            b"VP80" => VideoCodecKind::Vp8,
            b"VP90" => VideoCodecKind::Vp9,
            _ => return Err(DemuxError::UnsupportedFormat("IVF codec".into())),
        };
        let end = if size == 0 {
            input.seek(SeekFrom::End(0))?
        } else {
            size
        };
        input.seek(SeekFrom::Start(start))?;
        Ok(Self {
            input,
            start,
            end,
            dimensions: (short(12), short(14)),
            codec,
            rate,
            scale,
            count: word(24),
            index: 0,
        })
    }

    fn read_header(&mut self) -> DemuxResult<Option<(u32, i64)>> {
        let pos = self.input.stream_position()?;
        if pos == self.end || (self.count != 0 && self.index >= self.count) {
            return Ok(None);
        }
        let mut header = [0; 12];
        self.input.read_exact(&mut header)?;
        let len = u32::from_le_bytes(header[..4].try_into().unwrap());
        if len == 0 || u64::from(len) > self.end.saturating_sub(pos).saturating_sub(12) {
            return Err(DemuxError::Other("Invalid IVF frame size".into()));
        }
        let ticks = u64::from_le_bytes(header[4..].try_into().unwrap());
        let pts = u128::from(ticks) * u128::from(self.scale) * 1_000_000 / u128::from(self.rate);
        self.index += 1;
        Ok(Some((len, pts.min(i64::MAX as u128) as i64)))
    }

    fn read_frame(&mut self) -> DemuxResult<Option<DemuxedSample>> {
        let Some((len, pts)) = self.read_header()? else {
            return Ok(None);
        };
        let mut data = Vec::new();
        self.input
            .by_ref()
            .take(len.into())
            .read_to_end(&mut data)?;
        if data.len() != len as usize {
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into());
        }
        let sync = self.codec.packet_is_sync(&data);
        Ok(Some(DemuxedSample::new(data, pts, sync)))
    }
}

impl<R: Read + Seek + Send> Demuxer for IvfDemuxer<R> {
    fn container(&self) -> VideoContainer {
        VideoContainer::Ivf
    }
    fn width(&self) -> u32 {
        self.dimensions.0.into()
    }
    fn height(&self) -> u32 {
        self.dimensions.1.into()
    }
    fn timescale(&self) -> u32 {
        1_000_000
    }
    fn total_samples(&self) -> u32 {
        self.count
    }
    fn codec_name(&self) -> &str {
        match self.codec {
            VideoCodecKind::Vp8 => "VP8",
            VideoCodecKind::Vp9 => "VP9",
            _ => "AV1",
        }
    }
    fn fourcc(&self) -> u32 {
        u32::from_le_bytes(match self.codec {
            VideoCodecKind::Vp8 => *b"VP80",
            VideoCodecKind::Vp9 => *b"VP90",
            _ => *b"AV01",
        })
    }
    fn codec_description(&self) -> &[u8] {
        &[]
    }
    fn next_sample(&mut self) -> DemuxResult<Option<DemuxedSample>> {
        Ok(Some(self.read_frame()?.unwrap_or_else(DemuxedSample::eos)))
    }
    fn seek_to_sample(&mut self, sample_id: u32) -> DemuxResult<()> {
        self.reset()?;
        for _ in 1..sample_id {
            let Some((len, _)) = self.read_header()? else {
                break;
            };
            self.input.seek(SeekFrom::Current(len.into()))?;
        }
        Ok(())
    }
    fn seek_to_time_us(&mut self, target_us: i64) -> DemuxResult<()> {
        self.reset()?;
        let mut anchor = (self.start, 0);
        let mut prefix = Vec::new();
        loop {
            let offset = self.input.stream_position()?;
            let Some((len, pts)) = self.read_header()? else {
                break;
            };
            if pts > target_us {
                break;
            }
            let needed = if self.codec == VideoCodecKind::Av1 {
                len
            } else {
                len.min(16)
            };
            prefix.clear();
            self.input
                .by_ref()
                .take(needed.into())
                .read_to_end(&mut prefix)?;
            self.input.seek(SeekFrom::Current((len - needed).into()))?;
            if self.codec.packet_is_sync(&prefix) {
                anchor = (offset, self.index - 1);
            }
        }
        self.input.seek(SeekFrom::Start(anchor.0))?;
        self.index = anchor.1;
        Ok(())
    }
    fn reset(&mut self) -> DemuxResult<()> {
        self.input.seek(SeekFrom::Start(self.start))?;
        self.index = 0;
        Ok(())
    }
}
