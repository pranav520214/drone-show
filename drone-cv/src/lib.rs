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

/// Clean hexagonal-grid drone portrait CV pipeline:
/// 1) Uniform hex-grid fill for bright skin (no noisy dithering holes)
/// 2) Dark-feature DoG subtraction keeps eyes, brows, nostrils, and lips as crisp dark gaps
/// 3) Light-ridge DoG adds flowing hair/collar strands in dark regions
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

    let mut lum = vec![0.0f32; n];
    let mut fg_vals = Vec::with_capacity(n);
    for i in 0..n {
        let idx = i * 4;
        let a = rgba[idx + 3] as f32 / 255.0;
        let y = (0.299 * rgba[idx] as f32 + 0.587 * rgba[idx + 1] as f32 + 0.114 * rgba[idx + 2] as f32) * a / 255.0;
        lum[i] = y;
        if mask.map_or(true, |m| m[i] > 0.55) {
            fg_vals.push(y);
        }
    }

    fg_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let low = if fg_vals.is_empty() { 0.0 } else { fg_vals[fg_vals.len() * 8 / 100] };
    let high = if fg_vals.is_empty() { 1.0 } else { fg_vals[fg_vals.len() * 92 / 100] };
    let range = (high - low).max(0.16);

    let g1 = gaussian_blur(&lum, w, h, 1);
    let g2 = gaussian_blur(&lum, w, h, 3);

    // Clean cutoff controlled by UI slider (default 75 -> ~0.24 so shaded cheeks stay filled)
    let cutoff = (0.24 + (threshold - 75.0) / 320.0).clamp(0.10, 0.65);
    let mut pts: Vec<(f32, f32, f32)> = Vec::with_capacity(max_points.min(n));

    for py in 0..h {
        let hex_shift = if py % 2 == 1 { 0.5 } else { 0.0 };
        for px in 0..w {
            let idx = py * w + px;
            // Strict foreground mask (> 0.58) avoids wall/background bleed around hair
            if mask.map_or(false, |m| m[idx] < 0.58) {
                continue;
            }

            let norm = ((g1[idx] - low) / range).clamp(0.0, 1.0);
            // Delicate dark-feature cutout (eyes, brows, nostrils, smile)
            let dark_cut = ((g2[idx] - g1[idx]) * 1.5).clamp(0.0, 0.28);

            // Subtle Sobel contour inside foreground for hair strands, glasses rim, earrings
            let mut is_contour = false;
            if px > 0 && px + 1 < w && py > 0 && py + 1 < h {
                let gx = -g1[idx - w - 1] + g1[idx - w + 1] - 2.0 * g1[idx - 1] + 2.0 * g1[idx + 1] - g1[idx + w - 1] + g1[idx + w + 1];
                let gy = -g1[idx - w - 1] - 2.0 * g1[idx - w] - g1[idx - w + 1] + g1[idx + w - 1] + 2.0 * g1[idx + w] + g1[idx + w + 1];
                let sobel = (gx * gx + gy * gy).sqrt();
                if sobel > 0.22 && (g1[idx] - g2[idx]) > -0.015 {
                    is_contour = true;
                }
            }

            let score = norm - dark_cut;
            if score > cutoff || is_contour {
                let nx = (px as f32 + hex_shift) / w as f32 - 0.5;
                let ny = py as f32 / h as f32 - 0.5;
                let alpha = if score > cutoff {
                    (0.72 + norm * 0.28).clamp(0.72, 1.0)
                } else {
                    0.8
                };
                pts.push((nx, ny, alpha));
            }
        }
    }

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
