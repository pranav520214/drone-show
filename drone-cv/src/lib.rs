use std::alloc::{alloc, dealloc, Layout};

const MAX_OUTPUT_FLOATS: usize = 24000 * 3;
static mut OUTPUT_BUF: [f32; MAX_OUTPUT_FLOATS] = [0.0; MAX_OUTPUT_FLOATS];

#[no_mangle]
pub extern "C" fn alloc_bytes(len: usize) -> *mut u8 {
    let layout = Layout::from_size_align(len.max(1), 4).unwrap();
    unsafe { alloc(layout) }
}

#[no_mangle]
pub extern "C" fn free_bytes(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let layout = Layout::from_size_align(len, 4).unwrap();
    unsafe { dealloc(ptr, layout) }
}

#[no_mangle]
pub extern "C" fn get_output_ptr() -> *const f32 {
    unsafe { OUTPUT_BUF.as_ptr() }
}

fn gaussian_blur(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    // Separable 1D box/tent approximation (2 passes) for fast O(N) Gaussian-like blur
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let r = radius as isize;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            for dx in -r..=r {
                let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                let weight = (r + 1 - dx.abs()) as f32;
                sum += src[row + nx] * weight;
                wsum += weight;
            }
            tmp[row + x] = sum / wsum;
        }
    }

    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            for dy in -r..=r {
                let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                let weight = (r + 1 - dy.abs()) as f32;
                sum += tmp[ny * w + x] * weight;
                wsum += weight;
            }
            dst[y * w + x] = sum / wsum;
        }
    }
    dst
}

/// Runs the full CV pipeline in Rust/WASM:
/// 1) Local contrast normalization (CLAHE-style via integral images) + global percentile stretch
/// 2) Difference of Gaussians (DoG) + Sobel contour extraction
/// 3) Jarvis-Judice-Ninke (JJN) 12-neighbor error-diffusion stippling
/// Returns the number of generated (x, y, alpha) points written to OUTPUT_BUF.
#[no_mangle]
pub extern "C" fn process_portrait(
    rgba_ptr: *const u8,
    mask_ptr: *const f32,
    w: usize,
    h: usize,
    use_mask: u32,
    threshold: f32,
    max_points: usize,
) -> usize {
    if rgba_ptr.is_null() || w < 4 || h < 4 {
        return 0;
    }

    let n = w * h;
    let rgba = unsafe { std::slice::from_raw_parts(rgba_ptr, n * 4) };
    let mask = if use_mask != 0 && !mask_ptr.is_null() {
        Some(unsafe { std::slice::from_raw_parts(mask_ptr, n) })
    } else {
        None
    };

    // 1. Luminance extraction
    let mut lum = vec![0.0f32; n];
    let mut fg_vals = Vec::with_capacity(n);
    for i in 0..n {
        let idx = i * 4;
        let a = rgba[idx + 3] as f32 / 255.0;
        let y = (0.299 * rgba[idx] as f32 + 0.587 * rgba[idx + 1] as f32 + 0.114 * rgba[idx + 2] as f32) * a / 255.0;
        lum[i] = y;
        if mask.map_or(true, |m| m[i] > 0.45) {
            fg_vals.push(y);
        }
    }

    // Global percentile stretch (5%..95%)
    fg_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let low = if fg_vals.is_empty() { 0.0 } else { fg_vals[fg_vals.len() * 5 / 100] };
    let high = if fg_vals.is_empty() { 1.0 } else { fg_vals[fg_vals.len() * 95 / 100] };
    let range = (high - low).max(0.12);

    // 2. Local Contrast Normalization using 2D Integral Image (13x13 window)
    let iw = w + 1;
    let mut integ = vec![0.0f32; (w + 1) * (h + 1)];
    let mut integ_sq = vec![0.0f32; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row_s = 0.0f32;
        let mut row_sq = 0.0f32;
        for x in 0..w {
            let v = lum[y * w + x];
            row_s += v;
            row_sq += v * v;
            integ[(y + 1) * iw + (x + 1)] = integ[y * iw + (x + 1)] + row_s;
            integ_sq[(y + 1) * iw + (x + 1)] = integ_sq[y * iw + (x + 1)] + row_sq;
        }
    }

    let win = 7isize; // 15x15 window
    let mut enhanced = vec![0.0f32; n];
    for y in 0..h {
        let y0 = (y as isize - win).max(0) as usize;
        let y1 = (y as isize + win + 1).min(h as isize) as usize;
        for x in 0..w {
            let x0 = (x as isize - win).max(0) as usize;
            let x1 = (x as isize + win + 1).min(w as isize) as usize;
            let area = ((y1 - y0) * (x1 - x0)) as f32;

            let sum = integ[y1 * iw + x1] - integ[y0 * iw + x1] - integ[y1 * iw + x0] + integ[y0 * iw + x0];
            let sum_sq = integ_sq[y1 * iw + x1] - integ_sq[y0 * iw + x1] - integ_sq[y1 * iw + x0] + integ_sq[y0 * iw + x0];
            let mean = sum / area;
            let var = (sum_sq / area - mean * mean).max(0.0);
            let std = var.sqrt().max(0.07);

            let v = lum[y * w + x];
            let local_norm = ((v - mean) / std * 0.25 + 0.5).clamp(0.0, 1.0);
            let global_norm = ((v - low) / range).clamp(0.0, 1.0).powf(0.78);
            enhanced[y * w + x] = (global_norm * 0.45 + local_norm * 0.55).clamp(0.0, 1.0);
        }
    }

    // 3. Difference of Gaussians (DoG) + Sobel contours
    let g1 = gaussian_blur(&lum, w, h, 1);
    let g2 = gaussian_blur(&lum, w, h, 3);
    let mut edges = vec![0.0f32; n];

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let i = y * w + x;
            // Dark-on-light lines (hair, eyes, smile, fingers)
            let dog = ((g2[i] - g1[i]) * 4.8).clamp(0.0, 1.0);
            let gx = -g1[i - w - 1] + g1[i - w + 1] - 2.0 * g1[i - 1] + 2.0 * g1[i + 1] - g1[i + w - 1] + g1[i + w + 1];
            let gy = -g1[i - w - 1] - 2.0 * g1[i - w] - g1[i - w + 1] + g1[i + w - 1] + 2.0 * g1[i + w] + g1[i + w + 1];
            let sobel = ((gx * gx + gy * gy).sqrt() * 0.75).clamp(0.0, 1.0);
            edges[i] = (dog * 0.65 + sobel * 0.55).clamp(0.0, 1.0);
        }
    }

    // 4. Fused importance map + Jarvis-Judice-Ninke (JJN) 12-neighbor error diffusion
    let mut work = vec![0.0f32; n];
    for i in 0..n {
        if mask.map_or(false, |m| m[i] < 0.45) {
            work[i] = 0.0;
        } else {
            work[i] = (enhanced[i] * 0.62 + edges[i] * 0.52).clamp(0.0, 1.0);
        }
    }

    let cutoff = (0.36 + (threshold - 75.0) / 360.0).clamp(0.15, 0.78);
    let mut pts: Vec<(f32, f32, f32)> = Vec::with_capacity(max_points.min(n));

    for py in 0..h {
        for px in 0..w {
            let idx = py * w + px;
            if mask.map_or(false, |m| m[idx] < 0.45) {
                continue;
            }

            let is_rim = if let Some(m) = mask {
                px > 0 && px + 1 < w && py > 0 && py + 1 < h
                    && (m[idx - 1] < 0.45 || m[idx + 1] < 0.45 || m[idx - w] < 0.45 || m[idx + w] < 0.45)
            } else {
                false
            };

            let old_val = work[idx];
            let strong_edge = edges[idx] > 0.38;
            let on = is_rim || strong_edge || old_val > cutoff;
            let new_val = if on { 1.0 } else { 0.0 };
            let err = (old_val - new_val) * 0.85;

            // Jarvis-Judice-Ninke kernel (/ 48)
            if px + 1 < w { work[idx + 1] += err * (7.0 / 48.0); }
            if px + 2 < w { work[idx + 2] += err * (5.0 / 48.0); }
            if py + 1 < h {
                let r1 = idx + w;
                if px >= 2 { work[r1 - 2] += err * (3.0 / 48.0); }
                if px >= 1 { work[r1 - 1] += err * (5.0 / 48.0); }
                work[r1] += err * (7.0 / 48.0);
                if px + 1 < w { work[r1 + 1] += err * (5.0 / 48.0); }
                if px + 2 < w { work[r1 + 2] += err * (3.0 / 48.0); }
            }
            if py + 2 < h {
                let r2 = idx + 2 * w;
                if px >= 2 { work[r2 - 2] += err * (1.0 / 48.0); }
                if px >= 1 { work[r2 - 1] += err * (3.0 / 48.0); }
                work[r2] += err * (5.0 / 48.0);
                if px + 1 < w { work[r2 + 1] += err * (3.0 / 48.0); }
                if px + 2 < w { work[r2 + 2] += err * (1.0 / 48.0); }
            }

            if on {
                let nx = px as f32 / w as f32 - 0.5;
                let ny = py as f32 / h as f32 - 0.5;
                let alpha = if is_rim {
                    0.85
                } else {
                    (0.62 + enhanced[idx] * 0.28 + edges[idx] * 0.2).clamp(0.6, 1.0)
                };
                pts.push((nx, ny, alpha));
            }
        }
    }

    // Uniform stride downsample if over max_points
    let limit = max_points.min(MAX_OUTPUT_FLOATS / 3);
    let out_count = pts.len().min(limit);
    unsafe {
        if pts.len() <= limit {
            for (i, (x, y, a)) in pts.iter().enumerate() {
                OUTPUT_BUF[i * 3] = *x;
                OUTPUT_BUF[i * 3 + 1] = *y;
                OUTPUT_BUF[i * 3 + 2] = *a;
            }
        } else {
            let stride = pts.len() as f32 / limit as f32;
            for i in 0..limit {
                let (x, y, a) = pts[(i as f32 * stride) as usize];
                OUTPUT_BUF[i * 3] = x;
                OUTPUT_BUF[i * 3 + 1] = y;
                OUTPUT_BUF[i * 3 + 2] = a;
            }
        }
    }
    out_count
}
