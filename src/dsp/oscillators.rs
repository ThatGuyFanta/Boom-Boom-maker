//! Oscillators and basic waveform generators. Zero external deps.

/// Simple LCG for reproducible noise (no rand crate needed).
struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }
    fn next_f32(&mut self) -> f32 {
        // Numerical Recipes LCG
        self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = (self.state >> 8) as u32;
        (u as f32 / 0x0100_0000 as f32) * 2.0 - 1.0
    }
}

pub fn phase_from_freq(freq: &[f32], sample_rate: u32, start_phase: f32) -> Vec<f32> {
    let sr = sample_rate as f32;
    let mut phase = vec![0.0f32; freq.len()];
    let mut p = start_phase;
    for (i, &f) in freq.iter().enumerate() {
        phase[i] = p;
        p += f / sr * std::f32::consts::TAU;
    }
    phase
}

#[inline]
pub fn sine(phase: f32) -> f32 {
    phase.sin()
}

#[inline]
pub fn triangle(phase: f32) -> f32 {
    let p = (phase / std::f32::consts::TAU).rem_euclid(1.0);
    1.0 - 4.0 * (p - 0.5).abs()
}

#[inline]
pub fn saw(phase: f32) -> f32 {
    let p = (phase / std::f32::consts::TAU).rem_euclid(1.0);
    2.0 * p - 1.0
}

pub fn noise(length: usize, seed: u64) -> Vec<f32> {
    let mut rng = Lcg::new(seed);
    (0..length).map(|_| rng.next_f32()).collect()
}

/// Rough pink noise via filtering white noise.
pub fn pink_noise(length: usize, seed: u64) -> Vec<f32> {
    let white = noise(length, seed);
    let b = [0.049922035f32, -0.095993537, 0.050612699, -0.004408786];
    let a = [1.0f32, -2.494956002, 2.017265875, -0.522189400];
    let mut y = vec![0.0f32; length];
    let mut xhist = [0.0f32; 4];
    let mut yhist = [0.0f32; 3];
    for i in 0..length {
        let x0 = white[i];
        let mut acc = b[0] * x0;
        for k in 1..4 {
            acc += b[k] * xhist[k - 1];
        }
        for k in 0..3 {
            acc -= a[k + 1] * yhist[k];
        }
        y[i] = acc;
        xhist = [x0, xhist[0], xhist[1], xhist[2]];
        yhist = [acc, yhist[0], yhist[1]];
    }
    let peak = y.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-12);
    y.iter_mut().for_each(|v| *v /= peak);
    y
}

pub enum Waveform {
    Sine,
    Triangle,
    Saw,
}

/// Core layer: pitch env + amp env + optional simple FM.
pub fn generate_layer(
    length: usize,
    freq_env: &[f32],
    amp_env: &[f32],
    waveform: Waveform,
    sample_rate: u32,
    start_phase: f32,
    fm_index: f32,
    fm_ratio: f32,
) -> Vec<f32> {
    let mut phase = phase_from_freq(freq_env, sample_rate, start_phase);
    if fm_index > 0.0 {
        let mod_freq: Vec<f32> = freq_env.iter().map(|f| f * fm_ratio).collect();
        let mod_phase = phase_from_freq(&mod_freq, sample_rate, 0.0);
        for i in 0..length {
            phase[i] += fm_index * mod_phase[i].sin();
        }
    }

    let mut out = vec![0.0f32; length];
    for i in 0..length {
        let osc = match waveform {
            Waveform::Sine => sine(phase[i]),
            Waveform::Triangle => triangle(phase[i]),
            Waveform::Saw => saw(phase[i]),
        };
        out[i] = osc * amp_env.get(i).copied().unwrap_or(0.0);
    }
    out
}

/// Multi-layer tok / attack transient — critical for modern uptempo & zaag punch.
/// Combines: noise burst + fast sine chirp + short square tick.
pub fn transient_click(
    length: usize,
    sample_rate: u32,
    brightness: f32,
    decay: f32,
) -> Vec<f32> {
    let sr = sample_rate as f32;
    let decay = decay.max(1e-5);
    let mut n = noise(length, 42);
    // Differentiate for high-frequency emphasis
    for i in (1..length).rev() {
        n[i] -= n[i - 1];
    }
    n[0] = 0.0;

    let chirp_f0 = 1200.0 + brightness * 3500.0;
    let chirp_f1 = 400.0 + brightness * 800.0;
    let mut out = vec![0.0f32; length];
    for i in 0..length {
        let t = i as f32 / sr;
        let env = (-t / decay).exp();
        let env_fast = (-t / (decay * 0.35)).exp();
        // Frequency sweeps down quickly
        let f = chirp_f0 + (chirp_f1 - chirp_f0) * (t / decay.max(1e-5)).min(1.0);
        let chirp = (std::f32::consts::TAU * f * t).sin() * env_fast;
        // Short metallic tick
        let tick = if t < 0.002 {
            (std::f32::consts::TAU * (2800.0 + brightness * 2000.0) * t).sin()
                * (1.0 - t / 0.002)
        } else {
            0.0
        };
        out[i] = (0.45 * n[i] * env + 0.40 * chirp + 0.35 * tick) * (0.55 + 0.45 * brightness);
    }
    let peak = out.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-12);
    out.iter_mut().for_each(|v| *v = *v / peak * 0.95);
    out
}