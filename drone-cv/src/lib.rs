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

/// Drone-portrait CV pipeline in Rust/WASM:
/// 1) Percentile contrast stretch + S-curve (keeps skin bright and eyes/brows/mouth dark)
/// 2) Dark-line DoG subtraction (sharpens glasses, eyelashes, nostrils, lips as dark gaps)
/// 3) Jarvis-Judice-Ninke (JJN) 12-neighbor error-diffusion halftone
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
        if mask.map_or(true, |m| m[i] > 0.5) {
            fg_vals.push(y);
        }
    }

    // Percentile stretch (5%..95%) inside foreground
    fg_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let low = if fg_vals.is_empty() { 0.0 } else { fg_vals[fg_vals.len() * 5 / 100] };
    let high = if fg_vals.is_empty() { 1.0 } else { fg_vals[fg_vals.len() * 95 / 100] };
    let range = (high - low).max(0.15);

    // Smooth slightly (radius 1) + S-curve contrast so bright skin glows and dark eyes/mouth stay empty
    let g1 = gaussian_blur(&lum, w, h, 1);
    let g2 = gaussian_blur(&lum, w, h, 2);

    let mut tone = vec![0.0f32; n];
    for i in 0..n {
        if mask.map_or(false, |m| m[i] < 0.5) {
            tone[i] = 0.0;
            continue;
        }
        let norm = ((g1[i] - low) / range).clamp(0.0, 1.0);
        // S-curve contrast: boosts brights & midtones while pushing dark features cleanly toward 0
        let s_curve = norm * norm * (3.0 - 2.0 * norm);

        // Dark-feature DoG: where g2 > g1 (eyes, glasses rim, nostrils, lips), SUBTRACT to keep dark gaps crisp
        let dark_detail = ((g2[i] - g1[i]) * 2.6).clamp(0.0, 0.45);
        tone[i] = (s_curve * 0.92 + norm * 0.12 - dark_detail).clamp(0.0, 1.0);
    }

    // 2. Jarvis-Judice-Ninke (JJN) 12-neighbor error-diffusion halftone
    let mut work = tone.clone();
    let cutoff = (0.46 + (threshold - 75.0) / 320.0).clamp(0.2, 0.8);
    let mut pts: Vec<(f32, f32, f32)> = Vec::with_capacity(max_points.min(n));

    for py in 0..h {
        for px in 0..w {
            let idx = py * w + px;
            if mask.map_or(false, |m| m[idx] < 0.5) {
                continue;
            }

            let old_val = work[idx];
            let on = old_val > cutoff;
            let new_val = if on { 1.0 } else { 0.0 };
            let err = (old_val - new_val) * 0.85;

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
                let alpha = (0.65 + tone[idx] * 0.35).clamp(0.65, 1.0);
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
