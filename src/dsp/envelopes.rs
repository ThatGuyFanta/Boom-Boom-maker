//! Professional envelopes for hard dance kicks.

/// Exponential decay. `curvature > 1` = faster initial drop.
pub fn exponential_decay(length: usize, decay_time: f64, sample_rate: u32, curvature: f64) -> Vec<f32> {
    let sr = sample_rate as f64;
    let tau = decay_time.max(1e-6);
    let mut env = vec![0.0f32; length];
    for (i, e) in env.iter_mut().enumerate() {
        let t = i as f64 / sr;
        *e = (-curvature * t / tau).exp() as f32;
    }
    env
}

/// Classic hard-style pitch envelope with aggressive early snap.
pub fn pitch_envelope(
    length: usize,
    start_hz: f64,
    end_hz: f64,
    drop_time: f64,
    sample_rate: u32,
    curve: f64,
) -> Vec<f32> {
    let sr = sample_rate as f64;
    let drop_time = drop_time.max(1e-6);
    let log_start = start_hz.max(1.0).ln();
    let log_end = end_hz.max(1.0).ln();
    let inv_curve = 1.0 / curve.max(0.15);

    let mut freq = vec![0.0f32; length];
    for (i, f) in freq.iter_mut().enumerate() {
        let t = i as f64 / sr;
        let ratio = (t / drop_time).clamp(0.0, 1.0);
        let shaped = ratio.powf(inv_curve);
        *f = (log_start + (log_end - log_start) * shaped).exp() as f32;
    }
    freq
}

/// Modern multi-stage pitch: fast snap → body settle → slow sub glide.
/// Sounds much closer to real hard dance kicks than a single curve.
pub fn pitch_envelope_hd(
    length: usize,
    start_hz: f64,
    end_hz: f64,
    drop_ms: f64,
    sample_rate: u32,
    snap: f64,
) -> Vec<f32> {
    let sr = sample_rate as f64;
    let drop_s = (drop_ms / 1000.0).max(0.02);
    let mid_hz = end_hz + (start_hz - end_hz) * 0.22;

    let mut freq = vec![0.0f32; length];
    for (i, f) in freq.iter_mut().enumerate() {
        let t = i as f64 / sr;
        let log_s = start_hz.max(1.0).ln();
        let log_m = mid_hz.max(1.0).ln();
        let log_e = end_hz.max(1.0).ln();

        let snap_t = 0.012 + (1.0 - snap.clamp(0.0, 1.0)) * 0.02;
        if t < snap_t {
            let r = (t / snap_t).clamp(0.0, 1.0);
            let shaped = r.powf(0.35);
            *f = (log_s + (log_m - log_s) * shaped).exp() as f32;
        } else if t < drop_s {
            let r = ((t - snap_t) / (drop_s - snap_t).max(1e-6)).clamp(0.0, 1.0);
            let shaped = r.powf(1.4);
            *f = (log_m + (log_e - log_m) * shaped).exp() as f32;
        } else {
            let extra = ((t - drop_s) / 0.3).clamp(0.0, 1.0);
            *f = (log_e - extra * 0.03).exp() as f32;
        }
    }
    freq
}

fn interp(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if x <= xs[0] {
        return ys[0];
    }
    if x >= *xs.last().unwrap() {
        return *ys.last().unwrap();
    }
    for i in 0..xs.len() - 1 {
        if x >= xs[i] && x <= xs[i + 1] {
            let t = (x - xs[i]) / (xs[i + 1] - xs[i]);
            return ys[i] + t * (ys[i + 1] - ys[i]);
        }
    }
    *ys.last().unwrap()
}

pub fn multi_stage_pitch(
    length: usize,
    breakpoints: &[(f64, f64)],
    sample_rate: u32,
) -> Vec<f32> {
    if breakpoints.is_empty() {
        return vec![60.0; length];
    }
    let mut bps: Vec<(f64, f64)> = breakpoints.to_vec();
    bps.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let times: Vec<f64> = bps.iter().map(|b| b.0).collect();
    let log_freqs: Vec<f64> = bps.iter().map(|b| b.1.max(1.0).ln()).collect();
    let sr = sample_rate as f64;
    let mut out = vec![0.0f32; length];
    for (i, f) in out.iter_mut().enumerate() {
        let t = i as f64 / sr;
        *f = interp(&times, &log_freqs, t).exp() as f32;
    }
    out
}

/// Punch envelope: ~1ms rise then controlled decay.
pub fn punch_envelope(length: usize, sample_rate: u32, amount: f32, width_ms: f32) -> Vec<f32> {
    let sr = sample_rate as f32;
    let w = (width_ms / 1000.0).max(0.004);
    let mut env = vec![0.0f32; length];
    for (i, e) in env.iter_mut().enumerate() {
        let t = i as f32 / sr;
        let attack = if t < 0.001 { t / 0.001 } else { 1.0 };
        let decay = (-t / w).exp();
        *e = attack * decay * amount;
    }
    env
}