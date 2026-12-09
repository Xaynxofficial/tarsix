//! Zero-dependency, 100% safe Rust PNG encoder and YOLO detection PNG renderer.
//!
//! Produces valid 8-bit RGB PNG files (`IHDR` + uncompressed zlib `IDAT` + `IEND`)
//! with IEEE 802.3 CRC-32 and Adler-32 checksums, requiring no external crates.

use as_core::{Error, Result};

use crate::detect::Detection;
use crate::preprocess::ImageBuffer;

/// Encodes raw 8-bit RGB pixel data (`width * height * 3` bytes, row-major) into a PNG byte stream.
pub fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err(Error::InvalidArgument {
            context: "encode_rgb_png",
            reason: "PNG width and height must be non-zero".to_owned(),
        });
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| Error::InvalidArgument {
            context: "encode_rgb_png",
            reason: "image dimensions overflow byte size".to_owned(),
        })?;
    if rgb.len() != expected {
        return Err(Error::InvalidArgument {
            context: "encode_rgb_png",
            reason: format!(
                "RGB buffer length {} does not match {}x{}x3 ({expected})",
                rgb.len(),
                width,
                height
            ),
        });
    }

    let row_bytes = (width as usize) * 3;
    let raw_len = (row_bytes + 1) * (height as usize);
    let mut raw = Vec::with_capacity(raw_len);
    for y in 0..(height as usize) {
        raw.push(0u8); // Filter type 0 (None)
        let start = y * row_bytes;
        if let Some(row) = rgb.get(start..start + row_bytes) {
            raw.extend_from_slice(row);
        }
    }

    let zlib_data = zlib_store(&raw);

    let mut out = Vec::with_capacity(64 + zlib_data.len());
    // PNG 8-byte signature
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    // IHDR chunk (13 bytes): width, height, bit depth=8, color type=2 (RGB), compression=0, filter=0, interlace=0
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2;
    write_chunk(&mut out, *b"IHDR", &ihdr);

    // IDAT chunk
    write_chunk(&mut out, *b"IDAT", &zlib_data);

    // IEND chunk
    write_chunk(&mut out, *b"IEND", &[]);

    Ok(out)
}

/// Renders an [`ImageBuffer`] with overlaid YOLO [`Detection`] bounding boxes and labels
/// as a crisp, minimal white-framed PNG (`400x440`).
pub fn render_detections_png(img: &ImageBuffer, detections: &[Detection]) -> Result<Vec<u8>> {
    let w = 400usize;
    let h = 440usize;
    let mut canvas = RgbCanvas::new(w, h, [255, 255, 255]);

    // Outer subtle border
    canvas.stroke_rect(0, 0, w, h, 1, [229, 231, 235]);

    // Header text
    canvas.draw_text(24, 20, "TARSIX - YOLO DETECTION OUTPUT", 2, [17, 24, 39]);
    let subtitle = format!(
        "{}X{} RGB | {} OBJECT(S) DETECTED",
        img.width,
        img.height,
        detections.len()
    );
    canvas.draw_text(24, 42, &subtitle, 1, [107, 114, 128]);
    canvas.fill_rect(24, 56, w - 48, 1, [243, 244, 246]);

    // Draw upscaled image pixels inside 352x352 viewport starting at (24, 66)
    let pad_x = 24usize;
    let pad_y = 66usize;
    let img_box = 352usize;
    let iw = img.width.max(1);
    let ih = img.height.max(1);

    for py in 0..img_box {
        let sy = (py * ih) / img_box;
        for px in 0..img_box {
            let sx = (px * iw) / img_box;
            let base = (sy * img.width + sx) * img.channels;
            let r = img.data.get(base).copied().unwrap_or(0);
            let g = img.data.get(base + 1).copied().unwrap_or(r);
            let b = img.data.get(base + 2).copied().unwrap_or(r);
            canvas.set_pixel(pad_x + px, pad_y + py, [r, g, b]);
        }
    }

    // Draw YOLO bounding boxes and confidence badges
    let palette: [[u8; 3]; 4] = [
        [16, 185, 129],  // emerald
        [37, 99, 235],   // blue
        [245, 158, 11],  // amber
        [239, 68, 68],   // red
    ];
    for d in detections {
        let (x1, y1, x2, y2) = d.bbox.to_xyxy();
        let bx = pad_x + ((x1.clamp(0.0, 1.0) * (img_box as f32)).round() as usize);
        let by = pad_y + ((y1.clamp(0.0, 1.0) * (img_box as f32)).round() as usize);
        let bw = (((x2 - x1).clamp(0.0, 1.0) * (img_box as f32)).round() as usize).max(2);
        let bh = (((y2 - y1).clamp(0.0, 1.0) * (img_box as f32)).round() as usize).max(2);
        let color = palette
            .get(d.class_id % palette.len())
            .copied()
            .unwrap_or([16, 185, 129]);

        canvas.stroke_rect(bx, by, bw, bh, 3, color);

        let pct = (d.confidence.clamp(0.0, 1.0) * 100.0).round() as u32;
        let label = format!("CLS:{} {}%", d.class_id, pct);
        let badge_w = label.len() * 6 + 10;
        let badge_h = 15usize;
        let lbl_y = by.saturating_sub(badge_h).max(pad_y);
        canvas.fill_rect(bx, lbl_y, badge_w, badge_h, color);
        canvas.draw_text(bx + 5, lbl_y + 4, &label, 1, [255, 255, 255]);
    }

    encode_rgb_png(w as u32, h as u32, &canvas.pixels)
}

fn zlib_store(raw: &[u8]) -> Vec<u8> {
    let max_block = 65_535usize;
    let num_blocks = raw.len().div_ceil(max_block).max(1);
    let mut out = Vec::with_capacity(2 + raw.len() + num_blocks * 5 + 4);
    // Zlib header: CMF=0x78 (DEFLATE, 32K window), FLG=0x01 (no dict, check bits)
    out.push(0x78);
    out.push(0x01);

    let mut offset = 0usize;
    loop {
        let remaining = raw.len().saturating_sub(offset);
        let len = remaining.min(max_block);
        let is_final = offset + len >= raw.len();
        out.push(u8::from(is_final));
        let len_u16 = len as u16;
        let nlen_u16 = !len_u16;
        out.extend_from_slice(&len_u16.to_le_bytes());
        out.extend_from_slice(&nlen_u16.to_le_bytes());
        if let Some(slice) = raw.get(offset..offset + len) {
            out.extend_from_slice(slice);
        }
        offset += len;
        if is_final {
            break;
        }
    }

    let adler = adler32(raw);
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + u32::from(byte)) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

fn crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn write_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    let len = data.len() as u32;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let checksum = crc32(&chunk_type, data);
    out.extend_from_slice(&checksum.to_be_bytes());
}

struct RgbCanvas {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

impl RgbCanvas {
    fn new(width: usize, height: usize, bg: [u8; 3]) -> Self {
        let mut pixels = vec![0u8; width * height * 3];
        for chunk in pixels.chunks_exact_mut(3) {
            chunk.copy_from_slice(&bg);
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    fn set_pixel(&mut self, x: usize, y: usize, color: [u8; 3]) {
        if x >= self.width || y >= self.height {
            return;
        }
        let idx = (y * self.width + x) * 3;
        if let Some(slot) = self.pixels.get_mut(idx..idx + 3) {
            slot.copy_from_slice(&color);
        }
    }

    fn fill_rect(&mut self, x: usize, y: usize, w: usize, h: usize, color: [u8; 3]) {
        let x_end = (x + w).min(self.width);
        let y_end = (y + h).min(self.height);
        for py in y..y_end {
            for px in x..x_end {
                self.set_pixel(px, py, color);
            }
        }
    }

    fn stroke_rect(
        &mut self,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        thickness: usize,
        color: [u8; 3],
    ) {
        if w == 0 || h == 0 || thickness == 0 {
            return;
        }
        let t = thickness.min(w).min(h);
        self.fill_rect(x, y, w, t, color);
        self.fill_rect(x, y + h.saturating_sub(t), w, t, color);
        self.fill_rect(x, y, t, h, color);
        self.fill_rect(x + w.saturating_sub(t), y, t, h, color);
    }

    fn draw_text(&mut self, x: usize, y: usize, text: &str, scale: usize, color: [u8; 3]) {
        let s = scale.max(1);
        let mut cursor_x = x;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch.to_ascii_uppercase());
            for (row_idx, &row_bits) in glyph.iter().enumerate() {
                for col_idx in 0..5usize {
                    if (row_bits & (1 << (4 - col_idx))) != 0 {
                        self.fill_rect(
                            cursor_x + col_idx * s,
                            y + row_idx * s,
                            s,
                            s,
                            color,
                        );
                    }
                }
            }
            cursor_x += 6 * s;
        }
    }
}

/// Compact 5x7 uppercase ASCII bitmap font (each row uses the lower 5 bits, MSB on left).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        '/' => [0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b00000],
        _ => [0u8; 7],
    }
}
