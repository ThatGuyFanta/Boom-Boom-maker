//! High-quality distortion and saturation for hard dance.

#[inline]
pub fn soft_clip(x: f32, drive: f32) -> f32 {
    (x * drive.max(0.1)).tanh()
}

pub fn soft_clip_buf(buf: &mut [f32], drive: f32) {
    let d = drive.max(0.1);
    for s in buf.iter_mut() {
        *s = (*s * d).tanh();
    }
}

pub fn hard_clip_buf(buf: &mut [f32], threshold: f32) {
    let t = threshold.max(0.05);
    for s in buf.iter_mut() {
        *s = s.clamp(-t, t) / t;
    }
}

pub fn tube_saturation_buf(buf: &mut [f32], drive: f32, bias: f32) {
    let bias_t = bias.tanh();
    for s in buf.iter_mut() {
        let driven = *s * drive + bias;
        *s = driven.tanh() - bias_t;
    }
}

pub fn polynomial_waveshaper_buf(buf: &mut [f32], amount: f32) {
    let a = amount.clamp(0.0, 1.0);
    for s in buf.iter_mut() {
        let x = *s;
        *s = x - a * 0.7 * x.powi(3) + a * 0.2 * x.powi(5);
    }
}

pub fn foldback_buf(buf: &mut [f32], threshold: f32) {
    let t = threshold.max(0.05);
    for s in buf.iter_mut() {
        let y = ((*s + t).rem_euclid(4.0 * t) - 2.0 * t).abs() - t;
        *s = y / t;
    }
}

#[inline]
pub fn bitcrush(x: f32, bits: f32) -> f32 {
    let bits = bits.clamp(1.0, 16.0);
    let levels = 2.0f32.powf(bits);
    (x * (levels * 0.5)).round() / (levels * 0.5)
}

pub fn soft_limit_buf(buf: &mut [f32], ceiling: f32) {
    let c = ceiling.clamp(0.5, 0.99);
    for s in buf.iter_mut() {
        let x = *s;
        let ax = x.abs();
        if ax > c * 0.7 {
            let over = (ax - c * 0.7) / (c * 0.3);
            let shaped = c * 0.7 + c * 0.3 * over.tanh();
            *s = x.signum() * shaped.min(c);
        }
    }
}

pub fn safe_normalize(buf: &mut [f32], ceiling: f32) {
    let peak = buf.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if peak < 1e-9 || !peak.is_finite() {
        buf.fill(0.0);
        return;
    }
    let g = ceiling / peak;
    for s in buf.iter_mut() {
        *s = (*s * g).clamp(-1.0, 1.0);
        if !s.is_finite() {
            *s = 0.0;
        }
    }
}

pub fn apply_fade(buf: &mut [f32], fade_ms: f32, sample_rate: u32) {
    let n = ((fade_ms * sample_rate as f32 / 1000.0) as usize).max(1);
    if buf.len() < 2 * n {
        return;
    }
    for i in 0..n {
        let g = i as f32 / n as f32;
        buf[i] *= g;
        buf[buf.len() - 1 - i] *= g;
    }
}

/// Parallel saturation: clean path + driven path. Keeps transient impact.
pub fn parallel_sat(buf: &mut [f32], drive: f32, mix: f32) {
    let mix = mix.clamp(0.0, 1.0);
    let d = drive.max(0.5);
    for s in buf.iter_mut() {
        let clean = *s;
        let wet = (clean * d).tanh();
        *s = clean * (1.0 - mix) + wet * mix;
    }
}