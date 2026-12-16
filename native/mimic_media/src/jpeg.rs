//! A PNG -> a JPEG, for a generated picture too large to post. The colour profile is carried
//! over; other metadata is not.

use std::io::Cursor;

use jpeg_encoder::{ColorType, Encoder};

use crate::{E_ALPHA, E_FORMAT, E_LIMIT, E_WRITE};

/// Refused from the header, before the pixels are allocated: 4096x4096 fits, at most 96 MB.
const MAX_STILL_PIXELS: u64 = 24_000_000;

pub fn convert(d: &[u8], out: &str, quality: u8) -> Result<(), i32> {
    let mut decoder = png::Decoder::new(Cursor::new(d));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|_| E_FORMAT)?;
    let (w, h) = (reader.info().width, reader.info().height);
    // A JPEG's sides are 16-bit.
    if w > u16::MAX.into() || h > u16::MAX.into() || u64::from(w) * u64::from(h) > MAX_STILL_PIXELS {
        return Err(E_LIMIT);
    }
    let mut pixels = vec![0; reader.output_buffer_size().ok_or(E_LIMIT)?];
    let info = reader.next_frame(&mut pixels).map_err(|_| E_FORMAT)?;
    let color = match info.color_type {
        png::ColorType::Rgb => ColorType::Rgb,
        png::ColorType::Grayscale => ColorType::Luma,
        // The encoder ignores alpha, so only a fully opaque picture may pass.
        png::ColorType::Rgba if pixels.chunks_exact(4).all(|p| p[3] == 255) => ColorType::Rgba,
        png::ColorType::Rgba | png::ColorType::GrayscaleAlpha => return Err(E_ALPHA),
        png::ColorType::Indexed => return Err(E_FORMAT),
    };
    // Into memory first: a `BufWriter` dropped on a full disk says nothing.
    let mut jpeg = Vec::new();
    let mut encoder = Encoder::new(&mut jpeg, quality);
    if let Some(icc) = &reader.info().icc_profile {
        encoder.add_icc_profile(icc).map_err(|_| E_FORMAT)?;
    }
    encoder
        .encode(&pixels, w as u16, h as u16, color)
        .map_err(|_| E_FORMAT)?;
    std::fs::write(out, &jpeg).map_err(|_| E_WRITE)
}
