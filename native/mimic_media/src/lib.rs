//! Animated GIF or WebP -> one contact sheet of its frames, for a model to read.
//! The GIF decoder is handwritten against the GIF89a spec; a WebP's frames are decoded by
//! `image-webp` and composited in `webp.rs`. A C ABI so Python reaches it through stdlib
//! ctypes (`cogs/utils/mimic_media.py`), which releases the GIL for the call. The exports
//! keep their `gif_` names: each takes either format, told apart by its first bytes.

// The exports are the C ABI: each takes raw pointers, checks them for null, and trusts
// its caller for the lengths, as any C function does. Marking them `unsafe` changes nothing
// ctypes sees.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::panic::{catch_unwind, AssertUnwindSafe};

mod colour;
mod jpeg;
mod webp;

/// Bumped on any change to an export's arguments or meaning. ctypes checks no signatures:
/// an old library called with a new argument list is memory corruption, not an error, so
/// the loader refuses a library whose number is not its own. 2: WebP as well as GIF.
/// 3: `png_to_jpeg`. 4: `dominant_colour`.
const ABI_VERSION: u32 = 4;

#[no_mangle]
pub extern "C" fn mimic_abi_version() -> u32 {
    ABI_VERSION
}

/// Refused before anything is allocated: a 13-byte header can claim 65535 x 65535.
const MAX_CANVAS_PIXELS: usize = 4_000_000;
const MAX_FRAMES: usize = 5_000;
/// Pixels decoded across all frames: the ceiling on whatever budget the caller passes.
const MAX_DECODED_PIXELS: u64 = 64_000_000;

const OK: i32 = 0;
const E_FORMAT: i32 = -1;
const E_LIMIT: i32 = -2;
const E_ARGS: i32 = -3;
const E_PANIC: i32 = -4;
const E_ALPHA: i32 = -5;
const E_WRITE: i32 = -6;

struct Frame {
    left: usize,
    top: usize,
    w: usize,
    h: usize,
    interlaced: bool,
    lct: (usize, usize),
    data: usize,
    delay_cs: u32,
    disposal: u8,
    transparent: Option<u8>,
}

struct Gif<'a> {
    d: &'a [u8],
    w: usize,
    h: usize,
    gct: (usize, usize),
    frames: Vec<Frame>,
}

type Rect = (usize, usize, usize, usize);

#[inline]
fn u16le(d: &[u8], i: usize) -> Option<usize> {
    Some(u16::from_le_bytes([*d.get(i)?, *d.get(i + 1)?]) as usize)
}

/// Index past a chain of data sub-blocks, or None if the file ends inside it.
fn skip_blocks(d: &[u8], mut i: usize) -> Option<usize> {
    loop {
        let n = *d.get(i)? as usize;
        i += 1 + n;
        if n == 0 {
            return Some(i);
        }
        if i > d.len() {
            return None;
        }
    }
}

/// Pass one: every frame's position, size, timing and disposal, without decoding any.
fn parse(d: &[u8]) -> Result<Gif<'_>, i32> {
    if d.len() < 13 || &d[..3] != b"GIF" {
        return Err(E_FORMAT);
    }
    let (w, h) = (u16le(d, 6).unwrap(), u16le(d, 8).unwrap());
    if w == 0 || h == 0 {
        return Err(E_FORMAT);
    }
    if w * h > MAX_CANVAS_PIXELS {
        return Err(E_LIMIT);
    }
    let mut i = 13;
    let gct = if d[10] & 0x80 != 0 {
        let n = 3 << ((d[10] & 7) + 1);
        if i + n > d.len() {
            return Err(E_FORMAT);
        }
        i += n;
        (13, n)
    } else {
        (0, 0)
    };
    let mut frames = Vec::new();
    let (mut delay, mut disposal, mut transparent) = (0u32, 0u8, None);
    while let Some(&tag) = d.get(i) {
        match tag {
            0x21 => {
                if d.get(i + 1) == Some(&0xF9) && d.get(i + 2) == Some(&4) && i + 6 < d.len() {
                    let p = d[i + 3];
                    disposal = (p >> 2) & 7;
                    delay = u16le(d, i + 4).unwrap() as u32;
                    transparent = if p & 1 != 0 { Some(d[i + 6]) } else { None };
                }
                match skip_blocks(d, i + 2) {
                    Some(n) => i = n,
                    None => break,
                }
            }
            0x2C => {
                let (Some(left), Some(top), Some(fw), Some(fh), Some(&p)) =
                    (u16le(d, i + 1), u16le(d, i + 3), u16le(d, i + 5), u16le(d, i + 7), d.get(i + 9))
                else {
                    break;
                };
                i += 10;
                let lct = if p & 0x80 != 0 {
                    let n = 3 << ((p & 7) + 1);
                    if i + n > d.len() {
                        break;
                    }
                    i += n;
                    (i - n, n)
                } else {
                    (0, 0)
                };
                if fw * fh > MAX_CANVAS_PIXELS {
                    return Err(E_LIMIT);
                }
                frames.push(Frame {
                    left, top, w: fw, h: fh, interlaced: p & 0x40 != 0, lct, data: i,
                    delay_cs: delay, disposal, transparent,
                });
                if frames.len() > MAX_FRAMES {
                    return Err(E_LIMIT);
                }
                (delay, disposal, transparent) = (0, 0, None);
                match skip_blocks(d, i + 1) {
                    Some(n) => i = n,
                    None => break, // truncated: decode what is there
                }
            }
            _ => break, // 0x3B trailer, or junk: keep the frames found so far
        }
    }
    if frames.is_empty() {
        return Err(E_FORMAT);
    }
    Ok(Gif { d, w, h, gct, frames })
}

/// LSB-first codes read across the 255-byte sub-blocks.
struct Bits<'a> {
    d: &'a [u8],
    i: usize,
    left: usize,
    buf: u32,
    n: u32,
}

impl Bits<'_> {
    #[inline]
    fn byte(&mut self) -> Option<u8> {
        if self.left == 0 {
            let n = *self.d.get(self.i)? as usize;
            if n == 0 {
                return None;
            }
            self.i += 1;
            self.left = n;
        }
        let b = *self.d.get(self.i)?;
        self.i += 1;
        self.left -= 1;
        Some(b)
    }

    #[inline]
    fn code(&mut self, size: u32) -> Option<usize> {
        while self.n < size {
            self.buf |= (self.byte()? as u32) << self.n;
            self.n += 8;
        }
        let c = self.buf & ((1 << size) - 1);
        self.buf >>= size;
        self.n -= size;
        Some(c as usize)
    }
}

/// The string table: each code is its prefix code plus one byte, with its length and
/// first byte cached so a string is written backwards in one walk, never reversed.
struct Lzw {
    prefix: [u16; 4096],
    suffix: [u8; 4096],
    first: [u8; 4096],
    len: [u16; 4096],
}

impl Lzw {
    /// One frame's palette indices into `out`; returns how many were written.
    fn decode(&mut self, d: &[u8], at: usize, out: &mut [u8]) -> usize {
        let Some(&min) = d.get(at) else { return 0 };
        let min = min as u32;
        if !(2..=8).contains(&min) {
            return 0;
        }
        let clear = 1usize << min;
        let end = clear + 1;
        for c in 0..clear {
            self.suffix[c] = c as u8;
            self.first[c] = c as u8;
            self.len[c] = 1;
        }
        let mut size = min + 1;
        let mut next = end + 1;
        let mut prev: Option<usize> = None;
        let mut bits = Bits { d, i: at + 1, left: 0, buf: 0, n: 0 };
        let mut pos = 0;
        while pos < out.len() {
            let Some(code) = bits.code(size) else { break };
            if code == clear {
                size = min + 1;
                next = end + 1;
                prev = None;
                continue;
            }
            if code == end {
                break;
            }
            let Some(p) = prev else {
                if code >= clear {
                    break;
                }
                out[pos] = code as u8;
                pos += 1;
                prev = Some(code);
                continue;
            };
            // code == next is the one code not yet in the table: prev's string plus its own first byte.
            let kwkwk = code == next;
            let src = if code < next { code } else if kwkwk { p } else { break };
            let n = self.len[src] as usize + kwkwk as usize;
            let room = out.len() - pos;
            if n <= room {
                self.write(src, &mut out[pos..pos + n], kwkwk);
            } else {
                // The frame's last string runs past its rectangle: keep what fits.
                let mut tmp = [0u8; 4097];
                self.write(src, &mut tmp[..n], kwkwk);
                out[pos..].copy_from_slice(&tmp[..room]);
            }
            pos += n.min(room);
            if next < 4096 {
                self.prefix[next] = p as u16;
                self.suffix[next] = self.first[src];
                self.first[next] = self.first[p];
                self.len[next] = self.len[p] + 1;
                next += 1;
                if next == 1 << size && size < 12 {
                    size += 1;
                }
            }
            prev = Some(code);
        }
        pos
    }

    #[inline]
    fn write(&self, mut c: usize, dst: &mut [u8], kwkwk: bool) {
        let mut k = self.len[c] as usize;
        if kwkwk {
            dst[k] = self.first[c];
        }
        loop {
            k -= 1;
            dst[k] = self.suffix[c];
            if k == 0 {
                break;
            }
            c = self.prefix[c] as usize;
        }
    }
}

fn palette(d: &[u8], (off, n): (usize, usize)) -> [u32; 256] {
    let mut pal = [0xFF00_0000u32; 256]; // opaque black past the table's end
    for (k, rgb) in d[off..off + n].chunks_exact(3).enumerate() {
        pal[k] = u32::from_le_bytes([rgb[0], rgb[1], rgb[2], 255]);
    }
    pal
}

/// Where decoded row `r` of an interlaced frame `h` rows tall lands.
fn interlaced_row(r: usize, h: usize) -> usize {
    let p1 = h.div_ceil(8);
    if r < p1 {
        return r * 8;
    }
    let r = r - p1;
    let p2 = (h + 3) / 8;
    if r < p2 {
        return r * 8 + 4;
    }
    let r = r - p2;
    let p3 = (h + 1) / 4;
    if r < p3 {
        return r * 4 + 2;
    }
    (r - p3) * 2 + 1
}

/// The part of the canvas a frame covers. One with no width covers no rows either: its area
/// charges the budget nothing, and 5,000 of them 65,535 rows tall took a second to walk.
fn clip(f: &Frame, cw: usize, ch: usize) -> Rect {
    if f.w == 0 || f.left >= cw {
        return (0, 0, 0, 0);
    }
    (f.left.min(cw), f.top.min(ch), (f.left + f.w).min(cw), (f.top + f.h).min(ch))
}

fn fill(c: &mut [u32], cw: usize, (x0, y0, x1, y1): Rect, v: u32) {
    for y in y0..y1 {
        c[y * cw + x0..y * cw + x1].fill(v);
    }
}

fn save(c: &[u32], cw: usize, (x0, y0, x1, y1): Rect, out: &mut Vec<u32>) {
    out.clear();
    for y in y0..y1 {
        out.extend_from_slice(&c[y * cw + x0..y * cw + x1]);
    }
}

fn restore(c: &mut [u32], cw: usize, (x0, y0, x1, y1): Rect, saved: &[u32]) {
    let w = x1 - x0;
    for (k, y) in (y0..y1).enumerate() {
        c[y * cw + x0..y * cw + x1].copy_from_slice(&saved[k * w..k * w + w]);
    }
}

fn draw(canvas: &mut [u32], cw: usize, ch: usize, f: &Frame, idx: &[u8], pal: &[u32; 256]) {
    let t = f.transparent.map_or(256, |t| t as usize);
    if f.left >= cw {
        return;
    }
    for r in 0..f.h {
        let start = r * f.w;
        if start >= idx.len() {
            break;
        }
        let row = &idx[start..(start + f.w).min(idx.len())];
        let y = f.top + if f.interlaced { interlaced_row(r, f.h) } else { r };
        if y >= ch {
            continue;
        }
        let span = row.len().min(cw - f.left);
        let dst = &mut canvas[y * cw + f.left..y * cw + f.left + span];
        for (o, &c) in dst.iter_mut().zip(&row[..span]) {
            if c as usize != t {
                *o = pal[c as usize];
            }
        }
    }
}

/// Pass two: composite frames 0..=upto on one canvas, handing each to `seen`. Stops at
/// `upto`: later frames are never decoded.
fn render(gif: &Gif, upto: usize, mut budget: usize, mut seen: impl FnMut(usize, &[u32])) -> Result<(), i32> {
    let (cw, ch) = (gif.w, gif.h);
    let mut canvas = vec![0u32; cw * ch];
    let mut idx: Vec<u8> = Vec::new();
    let mut saved: Vec<u32> = Vec::new();
    let mut lzw = Box::new(Lzw { prefix: [0; 4096], suffix: [0; 4096], first: [0; 4096], len: [0; 4096] });
    let mut pending: Option<(u8, Rect)> = None;
    for (i, f) in gif.frames.iter().enumerate().take(upto + 1) {
        if let Some((disposal, rect)) = pending.take() {
            match disposal {
                2 => fill(&mut canvas, cw, rect, 0),
                3 => restore(&mut canvas, cw, rect, &saved),
                _ => {}
            }
        }
        let rect = clip(f, cw, ch);
        if f.disposal == 3 {
            save(&canvas, cw, rect, &mut saved);
        }
        let n = f.w * f.h;
        budget = budget.checked_sub(n).ok_or(E_LIMIT)?;
        if idx.len() < n {
            idx.resize(n, 0);
        }
        let got = lzw.decode(gif.d, f.data, &mut idx[..n]);
        let pal = palette(gif.d, if f.lct.1 > 0 { f.lct } else { gif.gct });
        draw(&mut canvas, cw, ch, f, &idx[..got], &pal);
        seen(i, &canvas);
        pending = Some((f.disposal, rect));
    }
    Ok(())
}

/// A GIF or a WebP. Everything past here sees only the canvas size, each frame's timing,
/// what decoding costs, and composited canvases.
enum Anim<'a> {
    Gif(Gif<'a>),
    Webp(webp::Webp<'a>),
}

/// `wanted` in time order, once each: picks can repeat a frame that holds a long time.
fn in_order(wanted: &[usize]) -> Vec<usize> {
    let mut w = wanted.to_vec();
    w.sort_unstable();
    w.dedup();
    w
}

impl Anim<'_> {
    fn parse(d: &[u8]) -> Result<Anim<'_>, i32> {
        if d.starts_with(b"RIFF") { webp::parse(d).map(Anim::Webp) } else { parse(d).map(Anim::Gif) }
    }

    fn size(&self) -> (usize, usize) {
        match self {
            Anim::Gif(g) => (g.w, g.h),
            Anim::Webp(w) => (w.w, w.h),
        }
    }

    fn len(&self) -> usize {
        match self {
            Anim::Gif(g) => g.frames.len(),
            Anim::Webp(w) => w.len(),
        }
    }

    /// How long frame `i` shows, in ms. Browsers play 10 ms or less as 100.
    fn delay_ms(&self, i: usize) -> u64 {
        let ms = match self {
            Anim::Gif(g) => g.frames[i].delay_cs as u64 * 10,
            Anim::Webp(w) => w.delay_ms(i),
        };
        if ms <= 10 { 100 } else { ms }
    }

    /// The budget's pixels spent decoding what showing each of `wanted` takes: every GIF
    /// frame up to the last one wanted; a WebP's from the keyframe before each.
    fn decode_cost(&self, wanted: &[usize]) -> usize {
        match self {
            Anim::Gif(g) => g.frames[..=*wanted.iter().max().unwrap()].iter().map(|f| f.w * f.h).sum(),
            Anim::Webp(w) => w.decode_cost(&in_order(wanted)),
        }
    }

    /// Each of `wanted` composited, handed to `seen` in time order.
    fn render(&self, wanted: &[usize], budget: usize, mut seen: impl FnMut(usize, &[u32])) -> Result<(), i32> {
        let wanted = in_order(wanted);
        match self {
            Anim::Gif(g) => render(g, *wanted.last().unwrap(), budget, |i, canvas| {
                if wanted.binary_search(&i).is_ok() {
                    seen(i, canvas);
                }
            }),
            Anim::Webp(w) => w.render(&wanted, budget, seen),
        }
    }
}

/// `n` frames spread evenly over the running time, by delay rather than by count.
fn pick(a: &Anim, n: usize) -> Vec<usize> {
    let delays: Vec<u64> = (0..a.len()).map(|i| a.delay_ms(i)).collect();
    let total: u64 = delays.iter().sum();
    let (mut i, mut start) = (0usize, 0u64);
    (0..n)
        .map(|k| {
            let t = total * k as u64 / n as u64;
            while i + 1 < delays.len() && start + delays[i] <= t {
                start += delays[i];
                i += 1;
            }
            i
        })
        .collect()
}

fn tile_dims(cw: usize, ch: usize, tile: usize) -> (usize, usize) {
    if cw.max(ch) <= tile {
        (cw, ch)
    } else if cw >= ch {
        (tile, (ch * tile / cw).max(1))
    } else {
        ((cw * tile / ch).max(1), tile)
    }
}

/// A canvas pixel as it shows on the sheet's white: straight alpha, blended. A GIF's are
/// only ever 0 or 255; a WebP's soft edges are neither, and read opaque they show as fringes.
#[inline]
fn on_white(px: u32) -> [u32; 3] {
    let [r, g, b, a] = px.to_le_bytes();
    let (a, white) = (a as u32, 255 * (255 - a as u32));
    [(r as u32 * a + white) / 255, (g as u32 * a + white) / 255, (b as u32 * a + white) / 255]
}

/// Box-filter the canvas straight into one tile of the RGB sheet, over white.
#[allow(clippy::too_many_arguments)]
fn shrink_into(canvas: &[u32], cw: usize, ch: usize, sheet: &mut [u8], sw: usize, ox: usize, oy: usize, dw: usize, dh: usize) {
    for y in 0..dh {
        let (y0, y1) = (y * ch / dh, ((y + 1) * ch / dh).max(y * ch / dh + 1));
        for x in 0..dw {
            let (x0, x1) = (x * cw / dw, ((x + 1) * cw / dw).max(x * cw / dw + 1));
            let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
            for sy in y0..y1 {
                for &px in &canvas[sy * cw + x0..sy * cw + x1] {
                    let [pr, pg, pb] = on_white(px);
                    r += pr;
                    g += pg;
                    b += pb;
                }
            }
            let area = ((y1 - y0) * (x1 - x0)) as u32;
            let o = ((oy + y) * sw + ox + x) * 3;
            sheet[o] = (r / area) as u8;
            sheet[o + 1] = (g / area) as u8;
            sheet[o + 2] = (b / area) as u8;
        }
    }
}

/// The PNG in `data` written as a JPEG to the UTF-8 path in `out`. 0, or a negative error:
/// E_ALPHA for a picture with see-through pixels, which a JPEG cannot hold.
#[no_mangle]
pub extern "C" fn png_to_jpeg(data: *const u8, len: usize, out: *const u8, out_len: usize,
                              quality: u32) -> i32 {
    if data.is_null() || out.is_null() || !(1..=100).contains(&quality) {
        return E_ARGS;
    }
    let d = unsafe { std::slice::from_raw_parts(data, len) };
    let path = unsafe { std::slice::from_raw_parts(out, out_len) };
    guarded(|| {
        let path = std::str::from_utf8(path).map_err(|_| E_ARGS)?;
        jpeg::convert(d, path, quality as u8)
    })
}

/// The colour a PNG, GIF or WebP reads as (`colour::pick`), a GIF or WebP by its first frame:
/// 0xRRGGBB in `out_rgb`, and in `out_chromatic` 1 if it has a hue, 0 if it is grey.
#[no_mangle]
pub extern "C" fn dominant_colour(data: *const u8, len: usize, out_rgb: *mut u32, out_chromatic: *mut u32) -> i32 {
    if data.is_null() || out_rgb.is_null() || out_chromatic.is_null() {
        return E_ARGS;
    }
    let d = unsafe { std::slice::from_raw_parts(data, len) };
    guarded(|| {
        let picked = if d.starts_with(b"\x89PNG") {
            colour::pick(colour::png_pixels(d)?.into_iter())?
        } else {
            let a = Anim::parse(d)?;
            let mut picked = Err(E_FORMAT);
            a.render(&[0], MAX_DECODED_PIXELS as usize, |_, canvas| {
                picked = colour::pick(canvas.iter().map(|px| px.to_le_bytes()));
            })?;
            picked?
        };
        unsafe {
            *out_rgb = picked.0;
            *out_chromatic = picked.1 as u32;
        }
        Ok(())
    })
}

fn guarded(f: impl FnOnce() -> Result<(), i32>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => OK,
        Ok(Err(e)) => e,
        Err(_) => E_PANIC,
    }
}

/// The contact sheet: `frames` frames, each at most `tile` px on its long side, as raw RGB
/// in `out`, its size in `out_w`/`out_h` and the frames it holds in `out_frames`.
///
/// `max_pixels` is the work budget (capped at MAX_DECODED_PIXELS): every frame decoded up
/// to the last pick, plus one pass over the canvas for each frame shrunk onto the sheet.
/// Known from pass one, before anything is decoded. Over it, the sheet is the first frame
/// alone; over it even then, E_LIMIT. 0, or a negative error.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gif_sheet(data: *const u8, len: usize, frames: u32, tile: u32, max_pixels: u64,
                            out: *mut u8, cap: usize, out_w: *mut u32, out_h: *mut u32,
                            out_frames: *mut u32) -> i32 {
    if data.is_null() || out.is_null() || out_w.is_null() || out_h.is_null() || out_frames.is_null()
        || !(1..=16).contains(&frames) || !(1..=1024).contains(&tile) {
        return E_ARGS;
    }
    let d = unsafe { std::slice::from_raw_parts(data, len) };
    let o = unsafe { std::slice::from_raw_parts_mut(out, cap) };
    guarded(|| {
        let a = Anim::parse(d)?;
        let budget = max_pixels.min(MAX_DECODED_PIXELS) as usize;
        let picks = even_within(&a, frames as usize, budget)?;
        let (sw, sh) = write_sheet(&a, &picks, tile as usize, budget, o)?;
        unsafe {
            *out_w = sw as u32;
            *out_h = sh as u32;
            *out_frames = picks.len() as u32;
        }
        Ok(())
    })
}

/// Evenly timed picks the budget affords: all `k`, else the first frame alone, else E_LIMIT.
fn even_within(a: &Anim, k: usize, budget: usize) -> Result<Vec<usize>, i32> {
    let mut picks = pick(a, k);
    if sheet_cost(a, &picks) > budget {
        picks = vec![0];
    }
    if sheet_cost(a, &picks) > budget {
        return Err(E_LIMIT);
    }
    Ok(picks)
}

/// Frames decoded to show the picks, plus one canvas pass per frame shrunk onto the sheet.
fn sheet_cost(a: &Anim, picks: &[usize]) -> usize {
    let (w, h) = a.size();
    a.decode_cost(picks) + picks.len() * w * h
}

/// Pass two: `picks` (in time order) tiled into `o`. Returns the sheet's size.
fn write_sheet(a: &Anim, picks: &[usize], tile: usize, budget: usize, o: &mut [u8]) -> Result<(usize, usize), i32> {
    let n = picks.len();
    let (cw, ch) = a.size();
    let (dw, dh) = tile_dims(cw, ch, tile);
    let cols = (n as f64).sqrt().ceil() as usize;
    let rows = n.div_ceil(cols);
    let (sw, sh) = (cols * dw, rows * dh);
    if sw * sh * 3 > o.len() {
        return Err(E_ARGS);
    }
    let sheet = &mut o[..sw * sh * 3];
    sheet.fill(255);
    a.render(picks, budget, |i, canvas| {
        for (slot, _) in picks.iter().enumerate().filter(|&(_, &p)| p == i) {
            shrink_into(canvas, cw, ch, sheet, sw, (slot % cols) * dw, (slot / cols) * dh, dw, dh);
        }
    })?;
    Ok((sw, sh))
}

// --- Distinct frames: the ones that differ, not the ones evenly spaced ---

/// Frames compared at most, spread evenly over a longer GIF. Bounds the signatures' memory
/// (128 x 12 KB) and the selection's work, whatever the frame count.
/// ponytail: a 2-frame event in a GIF of more than 128 frames can fall between candidates.
const MAX_CANDIDATES: usize = 128;
/// Signature cells on the canvas's long side: about four sheet pixels per cell at a
/// 256 px tile, so a change too small to see on the sheet is too small to count.
const SIG_CELLS: usize = 64;

/// The most a whole-frame colour shift is discounted, in levels of 255.
/// shortcut: picked to clear the corpus's 7-11 flicker, retune if pulsing GIFs waste tiles.
const MAX_FLICKER: i64 = 16;

struct Grid {
    cs: usize,
    gw: usize,
    gh: usize,
    stride: usize,
}

fn grid(cw: usize, ch: usize) -> Grid {
    let cs = cw.max(ch).div_ceil(SIG_CELLS).max(2);
    // Every other pixel each way where a cell is big enough that a quarter still averages.
    Grid { cs, gw: cw.div_ceil(cs), gh: ch.div_ceil(cs), stride: if cs >= 4 { 2 } else { 1 } }
}

/// The frame as each cell's average colour, over white as on the sheet.
/// Averaging is the first noise filter: dither speckle cancels inside a cell.
fn signature(canvas: &[u32], cw: usize, ch: usize, g: &Grid, out: &mut Vec<u8>) {
    for gy in 0..g.gh {
        let (y0, y1) = (gy * g.cs, ((gy + 1) * g.cs).min(ch));
        for gx in 0..g.gw {
            let (x0, x1) = (gx * g.cs, ((gx + 1) * g.cs).min(cw));
            let (mut r, mut gg, mut b, mut n) = (0u32, 0u32, 0u32, 0u32);
            for y in (y0..y1).step_by(g.stride) {
                for &px in canvas[y * cw + x0..y * cw + x1].iter().step_by(g.stride) {
                    let [pr, pg, pb] = on_white(px);
                    r += pr;
                    gg += pg;
                    b += pb;
                    n += 1;
                }
            }
            out.extend_from_slice(&[(r / n) as u8, (gg / n) as u8, (b / n) as u8]);
        }
    }
}

/// Per cell, how far `b` moved from `a` once the change common to the whole frame is taken
/// out: a palette or brightness shift moves every cell alike, a blink moves a few a lot.
/// The common part is the mean, not the median: a change small enough to matter here
/// barely moves the mean, and the mean costs one pass. Only up to `MAX_FLICKER` of it: a cut
/// from one flat colour to another also moves every cell alike.
fn cell_changes(a: &[u8], b: &[u8], out: &mut Vec<u8>) {
    let n = (a.len() / 3).max(1) as i64;
    let mut sum = [0i64; 3];
    for (pa, pb) in a.chunks_exact(3).zip(b.chunks_exact(3)) {
        for c in 0..3 {
            sum[c] += pb[c] as i64 - pa[c] as i64;
        }
    }
    let shift = sum.map(|s| (s / n).clamp(-MAX_FLICKER, MAX_FLICKER) as i16);
    out.clear();
    for (pa, pb) in a.chunks_exact(3).zip(b.chunks_exact(3)) {
        let mut m = 0u16;
        for c in 0..3 {
            m = m.max((pb[c] as i16 - pa[c] as i16 - shift[c]).unsigned_abs());
        }
        out.push(m.min(255) as u8);
    }
}

/// How much of a change rises above the noise: each cell's movement past `t`, summed over
/// the cells with a neighbour that moved past `t` too. Dither noise lands in stray cells;
/// a blink, a gesture or a cut moves a patch.
fn change_score(d: &[u8], t: u8, gw: usize, gh: usize) -> u32 {
    let over = |j: usize| d[j] > t;
    let mut s = 0;
    for y in 0..gh {
        for x in 0..gw {
            let i = y * gw + x;
            if d[i] <= t {
                continue;
            }
            if (x > 0 && over(i - 1)) || (x + 1 < gw && over(i + 1))
                || (y > 0 && over(i - gw)) || (y + 1 < gh && over(i + gw)) {
                s += (d[i] - t) as u32;
            }
        }
    }
    s
}

fn median(v: &mut [u8]) -> u8 {
    if v.is_empty() {
        return 0;
    }
    let mid = v.len() / 2;
    *v.select_nth_unstable(mid).1
}

/// Farthest-point selection over the candidates' signatures: frame 0, then repeatedly the
/// frame least like anything already chosen, until `k` or until nothing left differs by
/// more than noise. Returns frame indices in time order.
///
/// `stats`: [noise, threshold, minimum score, best score left unchosen, then the score each
/// pick after the first was taken at] -- the numbers a tuning pass needs.
fn distinct_picks(sigs: &[u8], g: &Grid, cands: &[usize], k: usize, stats: &mut [u32]) -> Vec<usize> {
    let m = cands.len();
    let sig_len = g.gw * g.gh * 3;
    let sig = |j: usize| &sigs[j * sig_len..(j + 1) * sig_len];
    let mut d = Vec::with_capacity(sig_len / 3);

    // This GIF's own noise: the typical cell movement between neighbouring frames. A
    // still GIF with dithering moves every cell a little; a blink moves a few cells a lot,
    // and leaves the typical one where the noise is.
    // The floor of 12 (about 5% of the range, in a cell already averaged) is what still
    // shows on a 256 px sheet. Measured on the test corpus: per-frame palette flicker moves
    // ~110 cells by 7-11 and none past 12; a blink moves 138 cells past 12, the most by 152.
    // ponytail: 12..16 and 3x are tuned on the test corpus, not on traffic.
    let mut typical: Vec<u8> = (1..m).map(|j| {
        cell_changes(sig(j - 1), sig(j), &mut d);
        median(&mut d)
    }).collect();
    let noise = median(&mut typical);
    let t = (noise as u32 * 3).clamp(12, 16) as u8;
    let cells = (sig_len / 3) as u32;
    // A real change moves a patch, not a stray cell: at least 1/32 of the cells' worth.
    let d_min = (cells / 32).max(4 * t as u32);

    let mut best = vec![u32::MAX; m];
    let mut update = |c: usize, best: &mut [u32]| {
        for (j, b) in best.iter_mut().enumerate() {
            cell_changes(sig(c), sig(j), &mut d);
            *b = (*b).min(change_score(&d, t, g.gw, g.gh));
        }
    };
    let mut chosen = vec![0usize];
    update(0, &mut best);
    stats[..4].copy_from_slice(&[noise as u32, t as u32, d_min, 0]);
    while chosen.len() < k {
        let (j, &score) = best.iter().enumerate().max_by_key(|&(_, &v)| v).unwrap();
        if score < d_min {
            break;
        }
        stats[3 + chosen.len()] = score;
        chosen.push(j);
        update(j, &mut best);
    }
    stats[3] = best.iter().copied().max().unwrap_or(0);
    chosen.sort_unstable();
    chosen.into_iter().map(|j| cands[j]).collect()
}

/// The frames compared: all of them, or MAX_CANDIDATES spread evenly over a longer one.
fn candidates(f: usize) -> Vec<usize> {
    let m = f.min(MAX_CANDIDATES);
    if m == f { (0..f).collect() } else { (0..m).map(|j| j * (f - 1) / (m - 1)).collect() }
}

/// The work choosing distinct frames costs, in the budget's pixels: the candidates decoded,
/// their signatures, and the comparisons.
fn choosing_cost(a: &Anim, cands: &[usize], k: usize) -> usize {
    let (w, h) = a.size();
    let m = cands.len();
    let g = grid(w, h);
    a.decode_cost(cands) + m * w * h / (g.stride * g.stride) + m * k * g.gw * g.gh
}

/// The dearest sheet `k` picks from `cands` can be, known before any is chosen: they decode
/// no more than all the candidates do (a GIF's bound), nor than `k` times the dearest one
/// alone (a WebP's, each rebuilt from its keyframe).
fn sheet_bound(a: &Anim, cands: &[usize], k: usize) -> usize {
    let (w, h) = a.size();
    let one = cands.iter().map(|&c| a.decode_cost(&[c])).max().unwrap_or(0);
    a.decode_cost(cands).min(k * one) + k * w * h
}

/// As `gif_sheet`, choosing the frames that differ rather than evenly timed ones: as few
/// as one for a GIF that never really changes. When choosing and the dearest sheet it can
/// lead to are over the budget together, it is `gif_sheet`'s evenly timed choice instead
/// (stats[0] = u32::MAX says so), with the same fallbacks and the whole budget.
/// `out_picks` (room for `frames`) receives the frame indices; `stats` (room for 4 +
/// `frames`) the selection's numbers.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gif_sheet_distinct(data: *const u8, len: usize, frames: u32, tile: u32, max_pixels: u64,
                                     out: *mut u8, cap: usize, out_w: *mut u32, out_h: *mut u32,
                                     out_frames: *mut u32, out_picks: *mut u32, stats: *mut u32) -> i32 {
    if data.is_null() || out.is_null() || out_w.is_null() || out_h.is_null() || out_frames.is_null()
        || out_picks.is_null() || stats.is_null() || !(1..=16).contains(&frames) || !(1..=1024).contains(&tile) {
        return E_ARGS;
    }
    let d = unsafe { std::slice::from_raw_parts(data, len) };
    let o = unsafe { std::slice::from_raw_parts_mut(out, cap) };
    let op = unsafe { std::slice::from_raw_parts_mut(out_picks, frames as usize) };
    let st = unsafe { std::slice::from_raw_parts_mut(stats, 4 + frames as usize) };
    guarded(|| {
        let a = Anim::parse(d)?;
        let budget = max_pixels.min(MAX_DECODED_PIXELS) as usize;
        let k = frames as usize;
        st.fill(0);
        let (w, h) = a.size();
        let cands = candidates(a.len());
        // Decided before anything is decoded. Choosing first and checking the sheet after
        // left a fallback only the remainder: one frame, or none, where gif_sheet gave four.
        let picks = if choosing_cost(&a, &cands, k) + sheet_bound(&a, &cands, k) <= budget {
            let g = grid(w, h);
            let mut sigs = Vec::with_capacity(cands.len() * g.gw * g.gh * 3);
            // Handed in time order, once each: the candidates are both.
            a.render(&cands, budget, |_, canvas| signature(canvas, w, h, &g, &mut sigs))?;
            distinct_picks(&sigs, &g, &cands, k, st)
        } else {
            st[0] = u32::MAX;
            even_within(&a, k, budget)?
        };
        let (sw, sh) = write_sheet(&a, &picks, tile as usize, budget, o)?;
        for (dst, &p) in op.iter_mut().zip(&picks) {
            *dst = p as u32;
        }
        unsafe {
            *out_w = sw as u32;
            *out_h = sh as u32;
            *out_frames = picks.len() as u32;
        }
        Ok(())
    })
}

/// Canvas size and frame count.
#[no_mangle]
pub extern "C" fn gif_info(data: *const u8, len: usize, w: *mut u32, h: *mut u32, n: *mut u32) -> i32 {
    if data.is_null() || w.is_null() || h.is_null() || n.is_null() {
        return E_ARGS;
    }
    let d = unsafe { std::slice::from_raw_parts(data, len) };
    guarded(|| {
        let a = Anim::parse(d)?;
        let (cw, ch) = a.size();
        unsafe {
            *w = cw as u32;
            *h = ch as u32;
            *n = a.len() as u32;
        }
        Ok(())
    })
}

/// Frame `index` composited at full size as RGBA, for checking against another decoder
/// (`tests/test_animated_media.py`, against Pillow).
#[no_mangle]
pub extern "C" fn gif_frame(data: *const u8, len: usize, index: u32, out: *mut u8, cap: usize) -> i32 {
    if data.is_null() || out.is_null() {
        return E_ARGS;
    }
    let d = unsafe { std::slice::from_raw_parts(data, len) };
    let o = unsafe { std::slice::from_raw_parts_mut(out, cap) };
    guarded(|| {
        let a = Anim::parse(d)?;
        let (cw, ch) = a.size();
        let i = index as usize;
        if i >= a.len() || cap < cw * ch * 4 {
            return Err(E_ARGS);
        }
        a.render(&[i], MAX_DECODED_PIXELS as usize, |_, canvas| {
            for (dst, px) in o.chunks_exact_mut(4).zip(canvas) {
                dst.copy_from_slice(&px.to_le_bytes());
            }
        })
    })
}
