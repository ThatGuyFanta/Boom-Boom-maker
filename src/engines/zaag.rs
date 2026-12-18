//! ZAAG ENGINE — matched against real reference kicks.
//!
//! From analysis of user references:
//! - Extremely clipped / limited (often 15–25% of samples near ceiling)
//! - Sub fundamental ~45–55 Hz
//! - Attack has strong 1–3 kHz scream + highs
//! - Body becomes sub-dominant but scream stays audible in the tail
//! - Fast pitch snap, not a long gentle drop

use crate::dsp::envelopes::{exponential_decay, pitch_envelope_hd, punch_envelope};
use crate::dsp::oscillators::{generate_layer, transient_click, pink_noise, Waveform};
use crate::dsp::distortion::{
    soft_clip, soft_clip_buf, tube_saturation_buf, polynomial_waveshaper_buf,
    safe_normalize, apply_fade, parallel_sat, soft_limit_buf,
};
use crate::dsp::filters::{
    screaming_mid_distort, multi_band_distort, one_pole_hp, one_pole_lp, dc_block, Biquad,
};
use super::params::KickParams;

pub struct ZaagEngine;

impl ZaagEngine {
    pub fn defaults() -> KickParams {
        let mut p = KickParams::default();
        p.engine = super::params::EngineKind::Zaag;
        p.length_ms = 320.0;
        p.start_freq = 320.0;
        p.end_freq = 48.0;
        p.pitch_drop_ms = 55.0;
        p.pitch_curve = 4.2;
        p.sub_level = 1.25;
        p.body_level = 0.85;
        p.mid_level = 0.75;
        p.high_level = 0.45;
        p.tok_level = 0.55;
        p.noise_level = 0.18;
        p.drive = 6.5;
        p.mid_drive = 8.0;
        p.resonance_hz = 1450.0;
        p.resonance_q = 5.5;
        p.tail_length = 0.55;
        p.punch = 0.95;
        p.tok_brightness = 0.85;
        p.tok_decay_ms = 9.0;
        p.body_decay = 0.2;
        p.saturation = 0.9;
        p.clip_threshold = 0.92;
        p.fm_amount = 0.35;
        p
    }

    pub fn generate(params: &KickParams) -> Vec<f32> {
        let sr = params.sample_rate;
        let n = ((params.length_ms * sr as f32 / 1000.0) as usize).max(64);

        let freq = pitch_envelope_hd(
            n,
            params.start_freq as f64,
            params.end_freq as f64,
            params.pitch_drop_ms as f64,
            sr,
            0.95,
        );

        let sub_decay = 0.22 + params.tail_length * 0.4;
        let mut sub_amp = exponential_decay(n, sub_decay as f64, sr, 1.6);
        let punch = punch_envelope(n, sr, params.punch, 14.0);
        for i in 0..n {
            sub_amp[i] = (sub_amp[i] + punch[i] * 0.85).clamp(0.0, 1.5);
        }

        let body_decay = 0.06 + params.body_decay * 0.25;
        let body_amp = exponential_decay(n, body_decay as f64, sr, 2.4);

        let mut mid_amp = vec![0.0f32; n];
        for i in 0..n {
            let t = i as f32 / sr as f32;
            let attack = if t < 0.008 { t / 0.008 } else { 1.0 };
            let body = (-t / (0.07 + params.tail_length * 0.12)).exp();
            let tail = 0.12 * (-t / (0.15 + params.tail_length * 0.2)).exp();
            let move_ = 1.0 + 0.18 * (std::f32::consts::TAU * 9.0 * t).sin()
                + 0.08 * (std::f32::consts::TAU * 17.0 * t).sin();
            mid_amp[i] = (attack * body + tail) * move_;
        }

        let high_amp = exponential_decay(n, 0.04, sr, 3.0);

        let tok_len = (((params.tok_decay_ms + 6.0) * sr as f32 / 1000.0) as usize).min(n);
        let mut tok = transient_click(tok_len, sr, params.tok_brightness, params.tok_decay_ms / 1000.0);
        soft_clip_buf(&mut tok, 2.5);

        let sub_freq: Vec<f32> = freq.iter().map(|f| (f * 0.5).max(params.end_freq * 0.9)).collect();
        let mut sub = generate_layer(
            n, &sub_freq, &sub_amp, Waveform::Sine, sr, 0.0,
            0.08, 2.0,
        );
        parallel_sat(&mut sub, 1.2, 0.15);
        for s in sub.iter_mut() {
            *s = soft_clip(*s * 1.08, 1.1);
        }

        let body_freq: Vec<f32> = freq.iter().map(|f| f * 0.95).collect();
        let mut body = generate_layer(
            n, &body_freq, &body_amp, Waveform::Sine, sr, 0.0,
            0.5 + params.fm_amount, 1.8,
        );
        tube_saturation_buf(&mut body, 2.5 + params.saturation, 0.1);
        polynomial_waveshaper_buf(&mut body, 0.5);

        let mut mid_freq = freq.clone();
        for (i, f) in mid_freq.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *f *= 1.15 + 0.25 * (std::f32::consts::TAU * 4.5 * t).sin();
        }
        let mut mid = generate_layer(
            n, &mid_freq, &mid_amp, Waveform::Saw, sr, 0.0,
            1.2 + params.fm_amount, 2.3,
        );
        soft_clip_buf(&mut mid, 2.0);
        screaming_mid_distort(
            &mut mid,
            sr,
            params.resonance_hz,
            params.resonance_q,
            params.mid_drive,
        );
        polynomial_waveshaper_buf(&mut mid, 0.55);
        soft_clip_buf(&mut mid, 2.8);

        let mid_freq2: Vec<f32> = mid_freq.iter().map(|f| f * 1.22).collect();
        let mid2_amp: Vec<f32> = mid_amp.iter().map(|a| a * 0.55).collect();
        let mut mid2 = generate_layer(
            n, &mid_freq2, &mid2_amp, Waveform::Saw, sr, 0.5,
            0.9, 1.7,
        );
        screaming_mid_distort(&mut mid2, sr, params.resonance_hz * 1.25, params.resonance_q * 0.8, params.mid_drive * 0.7);
        soft_clip_buf(&mut mid2, 2.2);

        let high_freq: Vec<f32> = freq.iter().map(|f| f * 3.5).collect();
        let mut high = generate_layer(n, &high_freq, &high_amp, Waveform::Triangle, sr, 0.0, 0.4, 1.0);
        soft_clip_buf(&mut high, 3.0);
        for s in high.iter_mut() {
            *s *= 1.6;
        }

        let mut nse = pink_noise(n, 77);
        let nse_env = exponential_decay(n, 0.035, sr, 4.0);
        for i in (1..n).rev() {
            nse[i] = (nse[i] - nse[i - 1]) * 0.7 * nse_env[i];
        }
        nse[0] = 0.0;
        one_pole_hp(&mut nse, 900.0, sr);

        let mut mix = vec![0.0f32; n];
        for i in 0..n {
            mix[i] = sub[i] * params.sub_level
                + body[i] * params.body_level
                + mid[i] * params.mid_level
                + mid2[i] * params.mid_level * 0.45
                + high[i] * params.high_level
                + nse[i] * params.noise_level;
            if i < tok_len {
                mix[i] += tok[i] * params.tok_level;
            }
        }

        multi_band_distort(
            &mut mix,
            sr,
            1.4 + params.drive * 0.1,
            4.0 + params.drive * 0.45,
            2.8 + params.drive * 0.2,
            85.0,
            2400.0,
        );

        soft_clip_buf(&mut mix, 2.4);
        for s in mix.iter_mut() {
            let y = (*s).tanh();
            *s = y.clamp(-0.98, 0.98);
        }
        soft_limit_buf(&mut mix, 0.97);

        let mut presence = Biquad::peak(params.resonance_hz, 3.5, 5.0, sr);
        let dry = mix.clone();
        presence.process_buf(&mut mix);
        for i in 0..n {
            mix[i] = 0.65 * dry[i] + 0.35 * mix[i];
        }

        dc_block(&mut mix);
        one_pole_hp(&mut mix, params.low_cut.max(30.0), sr);
        if params.high_cut < 16000.0 {
            one_pole_lp(&mut mix, params.high_cut, sr);
        }

        // Crush into commercial loudness (match ref clip%)
        let peak = mix.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-9);
        for s in mix.iter_mut() {
            *s = *s / peak * 1.35; // push into clip
        }
        soft_clip_buf(&mut mix, 1.8);
        for s in mix.iter_mut() {
            let x = *s;
            // hard ceiling with soft knee
            *s = if x.abs() > 0.85 {
                x.signum() * (0.85 + (x.abs() - 0.85).tanh() * 0.14)
            } else {
                x
            };
            *s = s.clamp(-0.99, 0.99);
        }
        safe_normalize(&mut mix, 0.99);
        apply_fade(&mut mix, 1.2, sr);
        for s in mix.iter_mut() {
            *s *= params.volume;
        }
        mix
    }
}
