//! High-quality IIR filters for hard dance kick synthesis.

/// One-pole low-pass.
pub fn one_pole_lp(buf: &mut [f32], cutoff_hz: f32, sample_rate: u32) {
    let sr = sample_rate as f32;
    let x = (-std::f32::consts::TAU * cutoff_hz.max(1.0) / sr).exp();
    let a0 = 1.0 - x;
    let mut z = 0.0f32;
    for s in buf.iter_mut() {
        z = a0 * *s + x * z;
        *s = z;
    }
}

/// One-pole high-pass.
pub fn one_pole_hp(buf: &mut [f32], cutoff_hz: f32, sample_rate: u32) {
    let sr = sample_rate as f32;
    let x = (-std::f32::consts::TAU * cutoff_hz.max(1.0) / sr).exp();
    let a0 = (1.0 + x) * 0.5;
    let mut z = 0.0f32;
    let mut prev = 0.0f32;
    for s in buf.iter_mut() {
        let y = a0 * (*s - prev) + x * z;
        prev = *s;
        z = y;
        *s = y;
    }
}

/// DC blocker (removes offset after heavy distortion).
pub fn dc_block(buf: &mut [f32]) {
    let mut x1 = 0.0f32;
    let mut y1 = 0.0f32;
    let r = 0.995f32;
    for s in buf.iter_mut() {
        let y = *s - x1 + r * y1;
        x1 = *s;
        y1 = y;
        *s = y;
    }
}

/// RBJ biquad — resonant low-pass (for body shaping).
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    pub fn lowpass(cutoff_hz: f32, q: f32, sample_rate: u32) -> Self {
        let sr = sample_rate as f32;
        let w0 = std::f32::consts::TAU * cutoff_hz.clamp(20.0, sr * 0.45) / sr;
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let cos_w0 = w0.cos();
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w0) * 0.5) / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: ((1.0 - cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn highpass(cutoff_hz: f32, q: f32, sample_rate: u32) -> Self {
        let sr = sample_rate as f32;
        let w0 = std::f32::consts::TAU * cutoff_hz.clamp(20.0, sr * 0.45) / sr;
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let cos_w0 = w0.cos();
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w0) * 0.5) / a0,
            b1: (-(1.0 + cos_w0)) / a0,
            b2: ((1.0 + cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Peaking EQ — the core of Zaag scream. gain_db typically +6..+18 before drive.
    pub fn peak(center_hz: f32, q: f32, gain_db: f32, sample_rate: u32) -> Self {
        let sr = sample_rate as f32;
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = std::f32::consts::TAU * center_hz.clamp(80.0, sr * 0.45) / sr;
        let alpha = w0.sin() / (2.0 * q.max(0.3));
        let cos_w0 = w0.cos();
        let a0 = 1.0 + alpha / a;
        Self {
            b0: (1.0 + alpha * a) / a0,
            b1: (-2.0 * cos_w0) / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha / a) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Bandpass (constant skirt gain) — for isolating scream band.
    pub fn bandpass(center_hz: f32, q: f32, sample_rate: u32) -> Self {
        let sr = sample_rate as f32;
        let w0 = std::f32::consts::TAU * center_hz.clamp(80.0, sr * 0.45) / sr;
        let alpha = w0.sin() / (2.0 * q.max(0.3));
        let cos_w0 = w0.cos();
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    pub fn process_buf(&mut self, buf: &mut [f32]) {
        for s in buf.iter_mut() {
            *s = self.process(*s);
        }
    }
}

/// Aggressive Zaag scream chain.
/// Real zaags: resonant filter INTO hard distortion (not the other way around),
/// multiple harmonic peaks, sawing/buzzing mid texture.
pub fn screaming_mid_distort(
    buf: &mut [f32],
    sample_rate: u32,
    center_hz: f32,
    q: f32,
    drive: f32,
) {
    let n = buf.len();

    // 1) Isolate mid band hard
    let mut bp = Biquad::bandpass(center_hz, q.max(2.5), sample_rate);
    let mut mid = buf.to_vec();
    bp.process_buf(&mut mid);

    // 2) Strong peak boost before clip (filter → drive is the zaag trick)
    let mut peak = Biquad::peak(center_hz, q.max(3.0), 18.0, sample_rate);
    peak.process_buf(&mut mid);

    // 3) Hard asymmetric clip — creates the "saw/buzz" harmonic stack
    let d = drive.max(1.0) * 2.2;
    for s in mid.iter_mut() {
        let x = *s * d;
        // hard-ish clip with asymmetry (even harmonics = body in the scream)
        let y = x.tanh();
        let y = if y > 0.0 {
            (y * 1.3).min(1.0)
        } else {
            (y * 0.85).max(-1.0)
        };
        // extra fold for metallic edge
        *s = if y.abs() > 0.7 {
            y.signum() * (0.7 + (y.abs() - 0.7) * 0.35)
        } else {
            y
        };
    }

    // 4) Second peak higher for "screech" partials
    let mut peak2 = Biquad::peak(center_hz * 1.35, q * 0.9, 10.0, sample_rate);
    peak2.process_buf(&mut mid);
    for s in mid.iter_mut() {
        *s = (*s * 1.8).tanh();
    }

    // 5) Third narrower peak ~2k area for cutting presence
    let mut peak3 = Biquad::peak((center_hz * 1.8).min(3200.0), 5.0, 7.0, sample_rate);
    peak3.process_buf(&mut mid);

    // Blend: keep some original low body, scream dominates mids
    for i in 0..n {
        buf[i] = 0.18 * buf[i] + 0.82 * mid[i];
    }
}

/// Multi-band distortion — critical for powerful yet controlled kicks.
/// Sub stays relatively clean; mids get the aggression; highs get texture.
pub fn multi_band_distort(
    buf: &mut [f32],
    sample_rate: u32,
    low_drive: f32,
    mid_drive: f32,
    high_drive: f32,
    low_cut: f32,
    high_cut: f32,
) {
    let n = buf.len();
    let mut low = buf.to_vec();
    let mut mid = buf.to_vec();
    let mut high = buf.to_vec();

    // Split with proper filters
    let mut lp = Biquad::lowpass(low_cut, 0.707, sample_rate);
    lp.process_buf(&mut low);

    for i in 0..n {
        mid[i] -= low[i];
    }
    let mut mid_lp = Biquad::lowpass(high_cut, 0.707, sample_rate);
    mid_lp.process_buf(&mut mid);

    for i in 0..n {
        high[i] = buf[i] - low[i] - mid[i];
    }

    // Low: gentle tube-like saturation (keep punch, add weight)
    for s in low.iter_mut() {
        let x = *s * low_drive;
        *s = x.tanh() * 0.95;
    }

    // Mid: aggressive polynomial + soft clip (the character)
    for s in mid.iter_mut() {
        let x = *s * mid_drive;
        let y = x - 0.55 * x.powi(3) + 0.12 * x.powi(5);
        *s = y.tanh();
    }

    // High: brighter, thinner distortion
    for s in high.iter_mut() {
        let x = *s * high_drive;
        *s = (x * 1.2).tanh() * 0.85;
    }

    for i in 0..n {
        buf[i] = low[i] + mid[i] + high[i];
    }
}