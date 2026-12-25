//! The colour a picture reads as, for a profile's accent: the hue most of its coloured
//! pixels share, not their average -- red hair on a blue background averages to grey-purple,
//! a colour the picture never shows. Python settles it into a band both Discord themes can
//! see (`cogs/utils/accent.py`).

use std::io::Cursor;

use crate::{E_FORMAT, E_LIMIT};

const BINS: usize = 36;
/// Below this chroma (max - min, of 255) a pixel is grey and votes for no hue.
const MIN_CHROMA: u8 = 24;
/// Fewer coloured pixels than this share of the opaque ones, and the picture is grey.
const CHROMATIC_SHARE: f64 = 0.05;
/// A PNG over this many pixels is refused from its header: an avatar is never one.
const MAX_PNG_PIXELS: u64 = 4_000_000;

/// (0xRRGGBB, whether the picture has a hue at all). A grey one gets the mean of its opaque
/// pixels; a coloured one the mean of the pixels in its fullest three neighbouring hue bins,
/// each counted by its chroma, so a faint tint barely votes.
pub fn pick(pixels: impl Iterator<Item = [u8; 4]>) -> Result<(u32, bool), i32> {
    let mut bins = [[0f64; 4]; BINS]; // weight, r, g, b
    let (mut all, mut opaque, mut coloured) = ([0f64; 3], 0u64, 0u64);
    for [r, g, b, a] in pixels {
        if a < 128 {
            continue;
        }
        opaque += 1;
        all[0] += r as f64;
        all[1] += g as f64;
        all[2] += b as f64;
        let (max, min) = (r.max(g).max(b), r.min(g).min(b));
        let chroma = max - min;
        if chroma < MIN_CHROMA {
            continue;
        }
        coloured += 1;
        let (rf, gf, bf, c) = (r as f64, g as f64, b as f64, chroma as f64);
        let hue = if max == r {
            ((gf - bf) / c).rem_euclid(6.0)
        } else if max == g {
            (bf - rf) / c + 2.0
        } else {
            (rf - gf) / c + 4.0
        }; // 0..6
        let bin = ((hue / 6.0 * BINS as f64) as usize).min(BINS - 1);
        let w = c;
        let slot = &mut bins[bin];
        slot[0] += w;
        slot[1] += rf * w;
        slot[2] += gf * w;
        slot[3] += bf * w;
    }
    if opaque == 0 {
        return Err(E_FORMAT);
    }
    let rgb = |r: f64, g: f64, b: f64| ((r.round() as u32) << 16) | ((g.round() as u32) << 8) | b.round() as u32;
    if (coloured as f64) < opaque as f64 * CHROMATIC_SHARE {
        let n = opaque as f64;
        return Ok((rgb(all[0] / n, all[1] / n, all[2] / n), false));
    }
    // A hue split across a bin edge still wins: each bin is judged with its neighbours.
    let window = |i: usize| [(i + BINS - 1) % BINS, i, (i + 1) % BINS];
    let best = (0..BINS)
        .max_by(|&a, &b| {
            let sum = |i| window(i).iter().map(|&j| bins[j][0]).sum::<f64>();
            sum(a).total_cmp(&sum(b))
        })
        .unwrap();
    let mut t = [0f64; 4];
    for j in window(best) {
        for k in 0..4 {
            t[k] += bins[j][k];
        }
    }
    Ok((rgb(t[1] / t[0], t[2] / t[0], t[3] / t[0]), true))
}

/// A PNG's pixels as RGBA, any colour type.
pub fn png_pixels(d: &[u8]) -> Result<Vec<[u8; 4]>, i32> {
    let mut decoder = png::Decoder::new(Cursor::new(d));
    // Neither is read here, and a 60 KB file can hold a profile that inflates to 60 MB.
    decoder.set_ignore_iccp_chunk(true);
    decoder.set_ignore_text_chunk(true);
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|_| E_FORMAT)?;
    let (w, h) = (reader.info().width, reader.info().height);
    if u64::from(w) * u64::from(h) > MAX_PNG_PIXELS {
        return Err(E_LIMIT);
    }
    let mut buf = vec![0; reader.output_buffer_size().ok_or(E_LIMIT)?];
    let info = reader.next_frame(&mut buf).map_err(|_| E_FORMAT)?;
    let buf = &buf[..info.buffer_size()];
    let px = match info.color_type {
        png::ColorType::Rgba => buf.chunks_exact(4).map(|p| [p[0], p[1], p[2], p[3]]).collect(),
        png::ColorType::Rgb => buf.chunks_exact(3).map(|p| [p[0], p[1], p[2], 255]).collect(),
        png::ColorType::GrayscaleAlpha => buf.chunks_exact(2).map(|p| [p[0], p[0], p[0], p[1]]).collect(),
        png::ColorType::Grayscale => buf.iter().map(|&v| [v, v, v, 255]).collect(),
        png::ColorType::Indexed => return Err(E_FORMAT), // expanded by normalize_to_color8
    };
    Ok(px)
}
