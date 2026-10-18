//! Video colour and HDR metadata carried by the container.
//!
//! MP4 keeps it in the sample entry (`colr`, `mdcv`, `clli`, `pasp`) and
//! Matroska in the track's `Colour` element, so players that never read the
//! bitstream's VUI still see the signal.

/// ITU-T H.273 colour codes, as `colr`/`nclx` and Matroska `Colour` carry
/// them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColourInfo {
    /// `colour_primaries`.
    pub primaries: u16,
    /// `transfer_characteristics`.
    pub transfer: u16,
    /// `matrix_coefficients`.
    pub matrix: u16,
    /// Full-range (0..255) samples; limited (16..235 / 16..240) when false.
    pub full_range: bool,
}

/// SMPTE ST 2086 mastering display, in the units of the `mdcv` box and the
/// matching SEI: chromaticities in 0.00002 steps (order G, B, R), luminance
/// in 0.0001 cd/m².
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MasteringDisplay {
    /// Green, blue and red primary chromaticities.
    pub primaries: [(u16, u16); 3],
    /// White point chromaticity.
    pub white_point: (u16, u16),
    /// Peak luminance in 0.0001 cd/m².
    pub max_luminance: u32,
    /// Black luminance in 0.0001 cd/m².
    pub min_luminance: u32,
}

impl MasteringDisplay {
    /// BT.2020 primaries with D65, for the given peak and black in cd/m².
    pub fn bt2020(max_nits: f64, min_nits: f64) -> Self {
        let q = |v: f64| (v / 0.00002).round() as u16;
        Self {
            primaries: [
                (q(0.170), q(0.797)),
                (q(0.131), q(0.046)),
                (q(0.708), q(0.292)),
            ],
            white_point: (q(0.3127), q(0.3290)),
            max_luminance: (max_nits * 10_000.0).round() as u32,
            min_luminance: (min_nits * 10_000.0).round() as u32,
        }
    }

    /// Peak luminance in cd/m².
    pub fn max_nits(&self) -> f64 {
        f64::from(self.max_luminance) / 10_000.0
    }

    /// The 24-byte `mdcv` payload (also the SEI layout).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(24);
        for (x, y) in self.primaries {
            v.extend_from_slice(&x.to_be_bytes());
            v.extend_from_slice(&y.to_be_bytes());
        }
        v.extend_from_slice(&self.white_point.0.to_be_bytes());
        v.extend_from_slice(&self.white_point.1.to_be_bytes());
        v.extend_from_slice(&self.max_luminance.to_be_bytes());
        v.extend_from_slice(&self.min_luminance.to_be_bytes());
        v
    }
}

/// Video metadata the container can carry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VideoMetadata {
    /// Colour codes (`colr` / Matroska `Colour`).
    pub colour: Option<ColourInfo>,
    /// HDR mastering display (`mdcv` / Matroska `MasteringMetadata`).
    pub mastering_display: Option<MasteringDisplay>,
    /// Content light level `(MaxCLL, MaxFALL)` in cd/m² (`clli` / `MaxCLL`,
    /// `MaxFALL`).
    pub content_light: Option<(u16, u16)>,
    /// Pixel aspect ratio `(h_spacing, v_spacing)` (`pasp`).
    pub pixel_aspect: Option<(u32, u32)>,
}

impl VideoMetadata {
    /// Whether any of the fields is set.
    pub fn is_empty(&self) -> bool {
        self.colour.is_none()
            && self.mastering_display.is_none()
            && self.content_light.is_none()
            && self.pixel_aspect.is_none()
    }
}
