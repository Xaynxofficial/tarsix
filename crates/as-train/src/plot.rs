//! Zero-dependency, minimal light-mode SVG training report generator.
//!
//! Renders clean, publication-ready **Training Loss** and **Validation Accuracy (%)**
//! curves directly from [`crate::EpochMetrics`] without external plotting libraries.

use std::fmt::Write as _;

use as_core::{Error, Result};

use crate::metrics::EpochMetrics;

/// Renders a crisp, minimal white `960x400` SVG report showing Training Loss (left)
/// and Validation Accuracy (right) over epochs.
pub fn render_training_svg(title: &str, history: &[EpochMetrics]) -> Result<String> {
    if history.is_empty() {
        return Err(Error::InvalidArgument {
            context: "render_training_svg",
            reason: "cannot render training chart from empty metrics history".to_owned(),
        });
    }

    let safe_title = escape_xml(title);
    let epochs = history.len();
    let final_loss = history.last().map_or(0.0, |m| m.train_loss);
    let best_acc = history
        .iter()
        .filter_map(|m| m.val_accuracy)
        .fold(0.0f64, f64::max);

    let max_loss = history
        .iter()
        .map(|m| m.train_loss)
        .fold(0.0f64, f64::max)
        .max(1e-6);
    let min_loss = history
        .iter()
        .map(|m| m.train_loss)
        .fold(f64::INFINITY, f64::min)
        .min(0.0);
    let loss_span = (max_loss - min_loss).max(1e-6);

    let left_x = 68.0f64;
    let right_x = 532.0f64;
    let plot_y = 112.0f64;
    let plot_w = 388.0f64;
    let plot_h = 228.0f64;

    let mut loss_pts = String::new();
    let mut loss_area = String::new();
    let mut acc_pts = String::new();
    let mut acc_area = String::new();
    let mut last_loss_xy = (left_x, plot_y + plot_h);
    let mut last_acc_xy = (right_x, plot_y + plot_h);
    let mut acc_count = 0usize;

    let denom_x = (epochs.saturating_sub(1)).max(1) as f64;
    for (i, m) in history.iter().enumerate() {
        let t = (i as f64) / denom_x;
        let lx = left_x + t * plot_w;
        let ly = plot_y + plot_h - ((m.train_loss - min_loss) / loss_span) * plot_h;
        last_loss_xy = (lx, ly);
        let _ = write!(loss_pts, "{lx:.1},{ly:.1} ");
        if i == 0 {
            let _ = write!(loss_area, "M {lx:.1},{:.1} L {lx:.1},{ly:.1}", plot_y + plot_h);
        } else {
            let _ = write!(loss_area, " L {lx:.1},{ly:.1}");
        }

        if let Some(acc) = m.val_accuracy {
            let ax = right_x + t * plot_w;
            let clamped = acc.clamp(0.0, 1.0);
            let ay = plot_y + plot_h - clamped * plot_h;
            last_acc_xy = (ax, ay);
            let _ = write!(acc_pts, "{ax:.1},{ay:.1} ");
            if acc_count == 0 {
                let _ = write!(acc_area, "M {ax:.1},{:.1} L {ax:.1},{ay:.1}", plot_y + plot_h);
            } else {
                let _ = write!(acc_area, " L {ax:.1},{ay:.1}");
            }
            acc_count += 1;
        }
    }
    let _ = write!(
        loss_area,
        " L {:.1},{:.1} Z",
        left_x + plot_w,
        plot_y + plot_h
    );
    if acc_count > 0 {
        let _ = write!(
            acc_area,
            " L {:.1},{:.1} Z",
            right_x + plot_w,
            plot_y + plot_h
        );
    }

    let mut svg = String::with_capacity(4096);
    let _ = write!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 400" width="960" height="400">
  <defs>
    <linearGradient id="lossWash" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#111827" stop-opacity="0.08"/>
      <stop offset="100%" stop-color="#111827" stop-opacity="0.0"/>
    </linearGradient>
    <linearGradient id="accWash" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#059669" stop-opacity="0.10"/>
      <stop offset="100%" stop-color="#059669" stop-opacity="0.0"/>
    </linearGradient>
  </defs>

  <rect x="0.5" y="0.5" width="959" height="399" rx="12" fill="#ffffff" stroke="#e5e7eb"/>

  <!-- Header -->
  <text x="36" y="42" fill="#111827" font-family="-apple-system,BlinkMacSystemFont,Inter,Segoe UI,sans-serif" font-size="18" font-weight="600" letter-spacing="-0.02em">Tarsix · {safe_title}</text>
  <text x="36" y="64" fill="#6b7280" font-family="-apple-system,BlinkMacSystemFont,Inter,Segoe UI,sans-serif" font-size="12.5">Epochs {epochs}   ·   Final Loss {final_loss:.4}   ·   Best Val Accuracy {best_pct:.1}%</text>
  <line x1="36" y1="80" x2="924" y2="80" stroke="#f3f4f6"/>

  <!-- Left Panel: Training Loss -->
  <text x="{left_x}" y="102" fill="#374151" font-family="-apple-system,BlinkMacSystemFont,Inter,Segoe UI,sans-serif" font-size="12" font-weight="600">Training Loss</text>
  <line x1="{left_x}" y1="{plot_y}" x2="{lx_end}" y2="{plot_y}" stroke="#f3f4f6"/>
  <line x1="{left_x}" y1="{mid_y}" x2="{lx_end}" y2="{mid_y}" stroke="#f3f4f6"/>
  <line x1="{left_x}" y1="{bot_y}" x2="{lx_end}" y2="{bot_y}" stroke="#e5e7eb"/>
  <text x="58" y="{y_top_lbl}" text-anchor="end" fill="#9ca3af" font-family="ui-monospace,SFMono-Regular,monospace" font-size="10">{max_loss:.2}</text>
  <text x="58" y="{y_mid_lbl}" text-anchor="end" fill="#9ca3af" font-family="ui-monospace,SFMono-Regular,monospace" font-size="10">{mid_loss:.2}</text>
  <text x="58" y="{y_bot_lbl}" text-anchor="end" fill="#9ca3af" font-family="ui-monospace,SFMono-Regular,monospace" font-size="10">{min_loss:.2}</text>
  <text x="{left_x}" y="362" fill="#9ca3af" font-family="ui-monospace,SFMono-Regular,monospace" font-size="10">1</text>
  <text x="{lx_end}" y="362" text-anchor="end" fill="#9ca3af" font-family="ui-monospace,SFMono-Regular,monospace" font-size="10">{epochs}</text>
  <path d="{loss_area}" fill="url(#lossWash)"/>
  <polyline fill="none" stroke="#111827" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" points="{loss_pts}"/>
  <circle cx="{llx:.1}" cy="{lly:.1}" r="3.2" fill="#111827"/>

  <!-- Right Panel: Validation Accuracy -->
  <text x="{right_x}" y="102" fill="#374151" font-family="-apple-system,BlinkMacSystemFont,Inter,Segoe UI,sans-serif" font-size="12" font-weight="600">Validation Accuracy</text>
  <line x1="{right_x}" y1="{plot_y}" x2="{rx_end}" y2="{plot_y}" stroke="#f3f4f6"/>
  <line x1="{right_x}" y1="{mid_y}" x2="{rx_end}" y2="{mid_y}" stroke="#f3f4f6"/>
  <line x1="{right_x}" y1="{bot_y}" x2="{rx_end}" y2="{bot_y}" stroke="#e5e7eb"/>
  <text x="522" y="{y_top_lbl}" text-anchor="end" fill="#9ca3af" font-family="ui-monospace,SFMono-Regular,monospace" font-size="10">100%</text>
  <text x="522" y="{y_mid_lbl}" text-anchor="end" fill="#9ca3af" font-family="ui-monospace,SFMono-Regular,monospace" font-size="10">50%</text>
  <text x="522" y="{y_bot_lbl}" text-anchor="end" fill="#9ca3af" font-family="ui-monospace,SFMono-Regular,monospace" font-size="10">0%</text>
  <text x="{right_x}" y="362" fill="#9ca3af" font-family="ui-monospace,SFMono-Regular,monospace" font-size="10">1</text>
  <text x="{rx_end}" y="362" text-anchor="end" fill="#9ca3af" font-family="ui-monospace,SFMono-Regular,monospace" font-size="10">{epochs}</text>
  <path d="{acc_area}" fill="url(#accWash)"/>
  <polyline fill="none" stroke="#059669" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" points="{acc_pts}"/>
  <circle cx="{lax:.1}" cy="{lay:.1}" r="3.2" fill="#059669"/>
</svg>
"##,
        best_pct = best_acc * 100.0,
        lx_end = left_x + plot_w,
        rx_end = right_x + plot_w,
        mid_y = plot_y + plot_h * 0.5,
        bot_y = plot_y + plot_h,
        y_top_lbl = plot_y + 4.0,
        y_mid_lbl = plot_y + plot_h * 0.5 + 4.0,
        y_bot_lbl = plot_y + plot_h + 4.0,
        mid_loss = (max_loss + min_loss) * 0.5,
        llx = last_loss_xy.0,
        lly = last_loss_xy.1,
        lax = last_acc_xy.0,
        lay = last_acc_xy.1,
    );

    Ok(svg)
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Renders a crisp, minimal white `960x400` PNG report showing Training Loss (left)
/// and Validation Accuracy (right) over epochs with zero external dependencies.
pub fn render_training_png(title: &str, history: &[EpochMetrics]) -> Result<Vec<u8>> {
    if history.is_empty() {
        return Err(Error::InvalidArgument {
            context: "render_training_png",
            reason: "cannot render training chart from empty metrics history".to_owned(),
        });
    }

    let w = 960usize;
    let h = 400usize;
    let mut canvas = PngCanvas::new(w, h, [255, 255, 255]);
    canvas.stroke_rect(0, 0, w, h, 1, [229, 231, 235]);

    let epochs = history.len();
    let final_loss = history.last().map_or(0.0, |m| m.train_loss);
    let best_acc = history
        .iter()
        .filter_map(|m| m.val_accuracy)
        .fold(0.0f64, f64::max);

    let max_loss = history
        .iter()
        .map(|m| m.train_loss)
        .fold(0.0f64, f64::max)
        .max(1e-6);
    let min_loss = history
        .iter()
        .map(|m| m.train_loss)
        .fold(f64::INFINITY, f64::min)
        .min(0.0);
    let loss_span = (max_loss - min_loss).max(1e-6);

    // Header
    let header = format!("TARSIX - {title}");
    canvas.draw_text(36, 24, &header, 2, [17, 24, 39]);
    let summary = format!(
        "EPOCHS {epochs} | FINAL LOSS {final_loss:.4} | BEST VAL ACC {:.1}%",
        best_acc * 100.0
    );
    canvas.draw_text(36, 50, &summary, 1, [107, 114, 128]);
    canvas.fill_rect(36, 74, w - 72, 1, [243, 244, 246]);

    let left_x = 74usize;
    let right_x = 538usize;
    let plot_y = 112usize;
    let plot_w = 382usize;
    let plot_h = 228usize;
    let mid_y = plot_y + plot_h / 2;
    let bot_y = plot_y + plot_h;

    // Left Panel: Training Loss
    canvas.draw_text(left_x, 92, "TRAINING LOSS", 1, [55, 65, 81]);
    canvas.fill_rect(left_x, plot_y, plot_w, 1, [243, 244, 246]);
    canvas.fill_rect(left_x, mid_y, plot_w, 1, [243, 244, 246]);
    canvas.fill_rect(left_x, bot_y, plot_w, 1, [229, 231, 235]);
    canvas.draw_text_right(left_x - 8, plot_y.saturating_sub(3), &format!("{max_loss:.3}"), 1, [156, 163, 175]);
    canvas.draw_text_right(left_x - 8, mid_y.saturating_sub(3), &format!("{:.3}", (max_loss + min_loss) * 0.5), 1, [156, 163, 175]);
    canvas.draw_text_right(left_x - 8, bot_y.saturating_sub(3), &format!("{min_loss:.3}"), 1, [156, 163, 175]);
    canvas.draw_text(left_x, bot_y + 14, "1", 1, [156, 163, 175]);
    canvas.draw_text_right(left_x + plot_w, bot_y + 14, &format!("{epochs}"), 1, [156, 163, 175]);

    // Right Panel: Validation Accuracy
    canvas.draw_text(right_x, 92, "VALIDATION ACCURACY", 1, [55, 65, 81]);
    canvas.fill_rect(right_x, plot_y, plot_w, 1, [243, 244, 246]);
    canvas.fill_rect(right_x, mid_y, plot_w, 1, [243, 244, 246]);
    canvas.fill_rect(right_x, bot_y, plot_w, 1, [229, 231, 235]);
    canvas.draw_text_right(right_x - 8, plot_y.saturating_sub(3), "100%", 1, [156, 163, 175]);
    canvas.draw_text_right(right_x - 8, mid_y.saturating_sub(3), "50%", 1, [156, 163, 175]);
    canvas.draw_text_right(right_x - 8, bot_y.saturating_sub(3), "0%", 1, [156, 163, 175]);
    canvas.draw_text(right_x, bot_y + 14, "1", 1, [156, 163, 175]);
    canvas.draw_text_right(right_x + plot_w, bot_y + 14, &format!("{epochs}"), 1, [156, 163, 175]);

    let denom_x = (epochs.saturating_sub(1)).max(1) as f64;
    let mut loss_pts: Vec<(isize, isize)> = Vec::with_capacity(epochs);
    let mut acc_pts: Vec<(isize, isize)> = Vec::new();

    for (i, m) in history.iter().enumerate() {
        let t = (i as f64) / denom_x;
        let lx = (left_x as f64) + t * (plot_w as f64);
        let ly = (bot_y as f64) - ((m.train_loss - min_loss) / loss_span) * (plot_h as f64);
        loss_pts.push((lx.round() as isize, ly.round() as isize));

        if let Some(acc) = m.val_accuracy {
            let ax = (right_x as f64) + t * (plot_w as f64);
            let ay = (bot_y as f64) - acc.clamp(0.0, 1.0) * (plot_h as f64);
            acc_pts.push((ax.round() as isize, ay.round() as isize));
        }
    }

    // Soft vertical wash + polyline for Training Loss
    canvas.draw_area_and_curve(&loss_pts, bot_y, [241, 243, 247], [17, 24, 39]);

    // Soft vertical wash + polyline for Validation Accuracy
    if !acc_pts.is_empty() {
        canvas.draw_area_and_curve(&acc_pts, bot_y, [236, 253, 245], [5, 150, 105]);
    } else {
        canvas.draw_text(right_x + 96, mid_y.saturating_sub(3), "NO VAL METRICS", 1, [156, 163, 175]);
    }

    encode_rgb_png(w as u32, h as u32, &canvas.pixels)
}

fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>> {
    let row_bytes = (width as usize) * 3;
    let mut raw = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for y in 0..(height as usize) {
        raw.push(0u8);
        let start = y * row_bytes;
        if let Some(row) = rgb.get(start..start + row_bytes) {
            raw.extend_from_slice(row);
        }
    }

    let max_block = 65_535usize;
    let num_blocks = raw.len().div_ceil(max_block).max(1);
    let mut zlib = Vec::with_capacity(2 + raw.len() + num_blocks * 5 + 4);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut offset = 0usize;
    loop {
        let remaining = raw.len().saturating_sub(offset);
        let len = remaining.min(max_block);
        let is_final = offset + len >= raw.len();
        zlib.push(u8::from(is_final));
        let len_u16 = len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        if let Some(slice) = raw.get(offset..offset + len) {
            zlib.extend_from_slice(slice);
        }
        offset += len;
        if is_final {
            break;
        }
    }
    let adler = adler32(&raw);
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut out = Vec::with_capacity(64 + zlib.len());
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2;
    write_png_chunk(&mut out, *b"IHDR", &ihdr);
    write_png_chunk(&mut out, *b"IDAT", &zlib);
    write_png_chunk(&mut out, *b"IEND", &[]);
    Ok(out)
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

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(&chunk_type, data).to_be_bytes());
}

struct PngCanvas {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

impl PngCanvas {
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

    fn stroke_rect(&mut self, x: usize, y: usize, w: usize, h: usize, t: usize, color: [u8; 3]) {
        let t = t.min(w).min(h);
        self.fill_rect(x, y, w, t, color);
        self.fill_rect(x, y + h.saturating_sub(t), w, t, color);
        self.fill_rect(x, y, t, h, color);
        self.fill_rect(x + w.saturating_sub(t), y, t, h, color);
    }

    fn fill_circle(&mut self, cx: isize, cy: isize, radius: isize, color: [u8; 3]) {
        let r2 = radius * radius;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy <= r2 {
                    let px = cx + dx;
                    let py = cy + dy;
                    if px >= 0 && py >= 0 {
                        self.set_pixel(px as usize, py as usize, color);
                    }
                }
            }
        }
    }

    fn draw_line(&mut self, x0: isize, y0: isize, x1: isize, y1: isize, radius: isize, color: [u8; 3]) {
        let dx = (x1 - x0).abs();
        let dy = (y1 - y0).abs();
        let steps = dx.max(dy).max(1);
        for i in 0..=steps {
            let x = x0 + ((x1 - x0) * i) / steps;
            let y = y0 + ((y1 - y0) * i) / steps;
            self.fill_circle(x, y, radius, color);
        }
    }

    fn draw_area_and_curve(
        &mut self,
        pts: &[(isize, isize)],
        baseline_y: usize,
        fill_color: [u8; 3],
        stroke_color: [u8; 3],
    ) {
        for win in pts.windows(2) {
            if let (Some(&(x0, y0)), Some(&(x1, y1))) = (win.first(), win.get(1)) {
                let steps = (x1 - x0).abs().max(1);
                for i in 0..=steps {
                    let x = x0 + ((x1 - x0) * i) / steps;
                    let y = y0 + ((y1 - y0) * i) / steps;
                    if x >= 0 && y >= 0 {
                        let ux = x as usize;
                        let uy = y as usize;
                        if uy < baseline_y {
                            self.fill_rect(ux, uy, 1, baseline_y - uy, fill_color);
                        }
                    }
                }
            }
        }
        for win in pts.windows(2) {
            if let (Some(&(x0, y0)), Some(&(x1, y1))) = (win.first(), win.get(1)) {
                self.draw_line(x0, y0, x1, y1, 1, stroke_color);
            }
        }
        if let Some(&(lx, ly)) = pts.last() {
            self.fill_circle(lx, ly, 3, stroke_color);
        }
    }

    fn draw_text(&mut self, x: usize, y: usize, text: &str, scale: usize, color: [u8; 3]) {
        let s = scale.max(1);
        let mut cursor_x = x;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch.to_ascii_uppercase());
            for (row_idx, &row_bits) in glyph.iter().enumerate() {
                for col_idx in 0..5usize {
                    if (row_bits & (1 << (4 - col_idx))) != 0 {
                        self.fill_rect(cursor_x + col_idx * s, y + row_idx * s, s, s, color);
                    }
                }
            }
            cursor_x += 6 * s;
        }
    }

    fn draw_text_right(&mut self, right_x: usize, y: usize, text: &str, scale: usize, color: [u8; 3]) {
        let text_w = text.chars().count() * 6 * scale.max(1);
        self.draw_text(right_x.saturating_sub(text_w), y, text, scale, color);
    }
}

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
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        _ => [0u8; 7],
    }
}
