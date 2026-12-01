//! Animated WebP -> the same canvas the GIF decoder fills. Klipy's GIF previews are animated
//! WebP, and Discord flattens its own copy of one to a single frame.
//!
//! Pass one walks the RIFF chunks here, nothing decoded: each frame's rectangle, duration,
//! flags and bitstream. `image-webp` decodes one frame's pixels at a time, handed that frame
//! as a file of its own; the compositing is here, so a frame is rebuilt from the last
//! keyframe before it rather than from frame 0 (`plan`). Klipy's files carry a keyframe
//! every few frames, so four picks of a 200-frame clip decode about twenty frames.

use std::io::Cursor;

use image_webp::WebPDecoder;

use crate::{E_FORMAT, E_LIMIT, MAX_CANVAS_PIXELS, MAX_FRAMES};

/// What decoding one WebP pixel costs, in the budget's GIF pixels: lossy VP8 is a
/// transform codec, LZW a table walk.
/// ponytail: measured on the dev Mac (see DOCS/GIF_project.md); retune from prod's log lines.
pub(crate) const WORK: usize = 3;

type Span = (usize, usize);

pub(crate) struct Frame {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    pub(crate) ms: u32,
    blend: bool,
    dispose: bool,
    /// The ALPH chunk, if any, and the VP8/VP8L chunk: headers included, padding not.
    alph: Option<Span>,
    bits: Span,
    /// Overwrites the whole canvas, so decoding can start here.
    key: bool,
}

pub(crate) struct Webp<'a> {
    d: &'a [u8],
    pub(crate) w: usize,
    pub(crate) h: usize,
    /// Empty for a still WebP, which is one frame: the whole file.
    frames: Vec<Frame>,
}

fn u24(d: &[u8], i: usize) -> usize {
    d[i] as usize | (d[i + 1] as usize) << 8 | (d[i + 2] as usize) << 16
}

/// Each whole chunk in `d[i..end]`: (fourcc, body start, body length). Stops at one that
/// runs past `end`.
fn chunks(d: &[u8], mut i: usize, end: usize) -> impl Iterator<Item = ([u8; 4], usize, usize)> + '_ {
    std::iter::from_fn(move || {
        if i.checked_add(8)? > end {
            return None;
        }
        let tag: [u8; 4] = d[i..i + 4].try_into().ok()?;
        let len = u32::from_le_bytes(d[i + 4..i + 8].try_into().ok()?) as usize;
        let stop = (i + 8).checked_add(len).filter(|&s| s <= end)?;
        let body = i + 8;
        i = stop + (len & 1);
        Some((tag, body, len))
    })
}

pub(crate) fn parse(d: &[u8]) -> Result<Webp<'_>, i32> {
    if d.len() < 12 || &d[..4] != b"RIFF" || &d[8..12] != b"WEBP" {
        return Err(E_FORMAT);
    }
    let end = d.len().min(8usize.saturating_add(u32::from_le_bytes(d[4..8].try_into().unwrap()) as usize));
    let mut canvas = None;
    let mut frames: Vec<Frame> = Vec::new();
    for (tag, body, len) in chunks(d, 12, end) {
        match &tag {
            // The first only: a second after the frames would shrink the canvas they were
            // checked against, and compositing would index past it.
            b"VP8X" if canvas.is_none() && len >= 10 => {
                let (w, h) = (u24(d, body + 4) + 1, u24(d, body + 7) + 1);
                // Refused before anything is allocated, as for a GIF: 2^24 a side is legal.
                if w * h > MAX_CANVAS_PIXELS {
                    return Err(E_LIMIT);
                }
                canvas = Some((w, h));
            }
            b"ANMF" if len >= 16 => {
                // VP8X comes first in any file with frames (the container spec).
                let (cw, ch) = canvas.ok_or(E_FORMAT)?;
                if frames.len() == MAX_FRAMES {
                    return Err(E_LIMIT);
                }
                let (mut alph, mut bits, mut alpha) = (None, None, false);
                for (t, b, l) in chunks(d, body + 16, body + len) {
                    match &t {
                        b"ALPH" => (alph, alpha) = (Some((b - 8, b + l)), true),
                        b"VP8 " | b"VP8L" => {
                            // A lossless frame says itself whether it uses alpha.
                            alpha |= &t == b"VP8L" && l >= 5 && d[b + 4] & 0x10 != 0;
                            bits = Some((b - 8, b + l));
                            break;
                        }
                        _ => {}
                    }
                }
                let flags = d[body + 15];
                let (x, y, w, h) = (u24(d, body) * 2, u24(d, body + 3) * 2, u24(d, body + 6) + 1, u24(d, body + 9) + 1);
                if x + w > cw || y + h > ch {
                    return Err(E_FORMAT);
                }
                let blend = flags & 2 == 0;
                frames.push(Frame {
                    x,
                    y,
                    w,
                    h,
                    ms: u24(d, body + 12) as u32,
                    blend,
                    dispose: flags & 1 != 0,
                    alph,
                    bits: bits.ok_or(E_FORMAT)?,
                    key: frames.is_empty() || (w == cw && h == ch && (!blend || !alpha)),
                });
            }
            _ => {}
        }
    }
    let (w, h) = match canvas {
        Some(c) => c,
        None => {
            let (w, h) = WebPDecoder::new(Cursor::new(d)).map_err(|_| E_FORMAT)?.dimensions();
            (w as usize, h as usize)
        }
    };
    // A plain VP8/VP8L still says at most 16384 a side.
    if w * h > MAX_CANVAS_PIXELS {
        return Err(E_LIMIT);
    }
    Ok(Webp { d, w, h, frames })
}

impl Webp<'_> {
    pub(crate) fn len(&self) -> usize {
        self.frames.len().max(1)
    }

    pub(crate) fn delay_ms(&self, i: usize) -> u64 {
        self.frames.get(i).map_or(0, |f| f.ms as u64)
    }

    fn cost(&self, j: usize) -> usize {
        WORK * self.frames.get(j).map_or(self.w * self.h, |f| f.w * f.h)
    }

    /// The frames to decode, in order, to show each of `wanted` (ascending, no repeats):
    /// from the last keyframe at or before it, or on from the frame before it when nearer.
    fn plan(&self, wanted: &[usize]) -> Vec<usize> {
        let mut plan = Vec::new();
        let mut next = 0;
        for &i in wanted {
            let key = (0..=i).rev().find(|&j| self.frames.get(j).is_none_or(|f| f.key)).unwrap_or(0);
            plan.extend(key.max(next)..=i);
            next = i + 1;
        }
        plan
    }

    pub(crate) fn decode_cost(&self, wanted: &[usize]) -> usize {
        self.plan(wanted).into_iter().map(|j| self.cost(j)).sum()
    }

    /// Each of `wanted` (ascending, no repeats) composited, handed to `seen`.
    pub(crate) fn render(&self, wanted: &[usize], mut budget: usize, mut seen: impl FnMut(usize, &[u32])) -> Result<(), i32> {
        let mut canvas = vec![0u32; self.w * self.h];
        let (mut file, mut px) = (Vec::new(), Vec::new());
        let mut last: Option<usize> = None;
        for j in self.plan(wanted) {
            budget = budget.checked_sub(self.cost(j)).ok_or(E_LIMIT)?;
            let Some(f) = self.frames.get(j) else {
                // A still WebP: the whole file is its one frame.
                let bpp = decode(self.d, self.w, self.h, &mut px)?;
                fill_rgba(&mut canvas, &px, bpp);
                seen(0, &canvas);
                continue;
            };
            // Disposal clears the frame before, if this one follows it. A jump lands on a
            // keyframe, which covers the whole canvas whatever was there.
            if let Some(p) = last.filter(|&p| p + 1 == j && self.frames[p].dispose) {
                let pf = &self.frames[p];
                for row in canvas.chunks_exact_mut(self.w).skip(pf.y).take(pf.h) {
                    row[pf.x..pf.x + pf.w].fill(0);
                }
            }
            file.clear();
            file.extend_from_slice(b"RIFF\0\0\0\0WEBP");
            if let Some(a) = f.alph {
                // ALPH beside VP8 is only read from an extended file.
                file.extend_from_slice(b"VP8X\x0a\0\0\0\x10\0\0\0");
                file.extend_from_slice(&((f.w - 1) as u32).to_le_bytes()[..3]);
                file.extend_from_slice(&((f.h - 1) as u32).to_le_bytes()[..3]);
                chunk(&mut file, &self.d[a.0..a.1]);
            }
            chunk(&mut file, &self.d[f.bits.0..f.bits.1]);
            let size = (file.len() - 8) as u32;
            file[4..8].copy_from_slice(&size.to_le_bytes());
            let bpp = decode(&file, f.w, f.h, &mut px)?;
            composite(&mut canvas, self.w, f, &px, bpp);
            last = Some(j);
            if wanted.binary_search(&j).is_ok() {
                seen(j, &canvas);
            }
        }
        Ok(())
    }
}

/// A chunk copied whole, with the padding byte an odd length needs.
fn chunk(file: &mut Vec<u8>, c: &[u8]) {
    file.extend_from_slice(c);
    if c.len() % 2 == 1 {
        file.push(0);
    }
}

/// One still WebP's pixels into `px`, RGB or RGBA: returns the bytes per pixel.
fn decode(file: &[u8], w: usize, h: usize, px: &mut Vec<u8>) -> Result<usize, i32> {
    let mut dec = WebPDecoder::new(Cursor::new(file)).map_err(|_| E_FORMAT)?;
    if dec.dimensions() != (w as u32, h as u32) {
        return Err(E_FORMAT);
    }
    let bpp = if dec.has_alpha() { 4 } else { 3 };
    px.resize(w * h * bpp, 0);
    dec.read_image(px).map_err(|_| E_FORMAT)?;
    Ok(bpp)
}

fn fill_rgba(canvas: &mut [u32], px: &[u8], bpp: usize) {
    for (c, p) in canvas.iter_mut().zip(px.chunks_exact(bpp)) {
        *c = u32::from_le_bytes([p[0], p[1], p[2], if bpp == 4 { p[3] } else { 255 }]);
    }
}

/// The frame onto the canvas at its offset: alpha-blended, or overwriting when its blend
/// flag says not to (the WebP container spec's formula).
fn composite(canvas: &mut [u32], cw: usize, f: &Frame, px: &[u8], bpp: usize) {
    for (row, src) in px.chunks_exact(f.w * bpp).enumerate() {
        let dst = &mut canvas[(f.y + row) * cw + f.x..][..f.w];
        for (d, s) in dst.iter_mut().zip(src.chunks_exact(bpp)) {
            let sa = if bpp == 4 { s[3] } else { 255 };
            if !f.blend || sa == 255 {
                *d = u32::from_le_bytes([s[0], s[1], s[2], sa]);
            } else if sa != 0 {
                let [dr, dg, db, da] = d.to_le_bytes();
                let (sa, dw) = (sa as u32, da as u32 * (255 - sa as u32) / 255);
                let a = sa + dw;
                let mix = |s: u8, d: u8| ((s as u32 * sa + d as u32 * dw) / a) as u8;
                *d = u32::from_le_bytes([mix(s[0], dr), mix(s[1], dg), mix(s[2], db), a as u8]);
            }
        }
    }
}
