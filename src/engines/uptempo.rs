//! UPTEMPO ENGINE v1.10 — modern aggressive Uptempo / Raw Uptempo kicks.
//!
//! Design goals:
//! - Extreme punch in the first 5–20 ms
//! - Explosive distorted body
//! - Tight, controlled tail
//! - Loud clear tok
//! - Heavy but not muddy sub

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

pub struct UptempoEngine;

impl UptempoEngine {
    pub fn defaults() -> KickParams {
        let mut p = KickParams::default();
        p.engine = super::params::EngineKind::Uptempo;
        p.length_ms = 300.0;
        p.start_freq = 280.0;
        p.end_freq = 46.0;
        p.pitch_drop_ms = 48.0;
        p.pitch_curve = 4.0;
        p.sub_level = 1.0;
        p.body_level = 0.88;
        p.mid_level = 0.42;
        p.high_level = 0.18;
        p.tok_level = 0.78;
        p.noise_level = 0.1;
        p.drive = 5.0;
        p.mid_drive = 4.2;
        p.resonance_hz = 1150.0;
        p.resonance_q = 2.6;
        p.tail_length = 0.35;
        p.punch = 1.0;
        p.tightness = 0.85;
        p.tok_brightness = 0.9;
        p.tok_decay_ms = 8.0;
        p.body_decay = 0.18;
        p.saturation = 0.7;
        p.clip_threshold = 0.88;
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

        let sub_decay = 0.07 + params.tail_length * 0.25;
        let mut sub_amp = exponential_decay(n, sub_decay as f64, sr, 2.4);
        let punch = punch_envelope(n, sr, params.punch * 1.1, 12.0);
        for i in 0..n {
            sub_amp[i] = (sub_amp[i] + punch[i] * 0.9).clamp(0.0, 1.5);
        }

        let body_decay = 0.045 + params.body_decay * 0.22;
        let body_amp = exponential_decay(n, body_decay as f64, sr, 2.9);
        let mid_amp = exponential_decay(n, (0.04 + params.tail_length * 0.1) as f64, sr, 3.4);

        let tok_len = (((params.tok_decay_ms + 5.0) * sr as f32 / 1000.0) as usize).min(n);
        let mut tok = transient_click(tok_len, sr, params.tok_brightness, params.tok_decay_ms / 1000.0);
        soft_clip_buf(&mut tok, 2.2);
        for s in tok.iter_mut() {
            *s *= 1.15;
        }

        let sub_freq: Vec<f32> = freq.iter().map(|f| f * 0.48).collect();
        let mut sub = generate_layer(n, &sub_freq, &sub_amp, Waveform::Sine, sr, 0.0, 0.08, 1.0);
        parallel_sat(&mut sub, 1.5, 0.2);
        for s in sub.iter_mut() {
            *s = soft_clip(*s * 1.12, 1.1);
        }

        let body_freq: Vec<f32> = freq.iter().map(|f| f * 0.92).collect();
        let mut body = generate_layer(
            n, &body_freq, &body_amp, Waveform::Sine, sr, 0.0,
            0.55 + params.fm_amount, 1.7,
        );
        tube_saturation_buf(&mut body, 2.4 + params.saturation, 0.1);
        polynomial_waveshaper_buf(&mut body, 0.4);
        soft_clip_buf(&mut body, 1.9);

        let mid_freq: Vec<f32> = freq.iter().map(|f| f * 1.25).collect();
        let mut mid = generate_layer(n, &mid_freq, &mid_amp, Waveform::Triangle, sr, 0.0, 0.2, 1.0);
        soft_clip_buf(&mut mid, 2.0 + params.mid_drive * 0.25);
        for s in mid.iter_mut() {
            *s *= 1.3;
        }

        let mut nse = pink_noise(n, 99);
        let nse_env = exponential_decay(n, 0.02, sr, 5.5);
        for i in (1..n).rev() {
            nse[i] = (nse[i] - nse[i - 1]) * nse_env[i];
        }
        nse[0] = 0.0;
        one_pole_hp(&mut nse, 1200.0, sr);

        let mut mix = vec![0.0f32; n];
        for i in 0..n {
            mix[i] = sub[i] * params.sub_level
                + body[i] * params.body_level
                + mid[i] * params.mid_level
                + nse[i] * params.noise_level * 0.85;
            if i < tok_len {
                mix[i] += tok[i] * params.tok_level;
            }
        }

        multi_band_distort(
            &mut mix, sr,
            1.7 + params.drive * 0.22,
            3.2 + params.drive * 0.4,
            2.4,
            75.0, 3000.0,
        );

        soft_clip_buf(&mut mix, 1.7);
        soft_limit_buf(&mut mix, params.clip_threshold);

        if params.resonance_q > 1.2 {
            let dry = mix.clone();
            screaming_mid_distort(
                &mut mix, sr,
                params.resonance_hz,
                params.resonance_q * 0.65,
                2.2,
            );
            for i in 0..n {
                mix[i] = 0.78 * dry[i] + 0.22 * mix[i];
            }
        }

        let mut glue = Biquad::peak(180.0, 0.9, 2.5, sr);
        let dry = mix.clone();
        glue.process_buf(&mut mix);
        for i in 0..n {
            mix[i] = 0.85 * dry[i] + 0.15 * mix[i];
        }

        dc_block(&mut mix);
        if params.low_cut > 10.0 {
            one_pole_hp(&mut mix, params.low_cut, sr);
        }
        if params.high_cut < 18000.0 {
            one_pole_lp(&mut mix, params.high_cut, sr);
        }

        safe_normalize(&mut mix, 0.98);
        apply_fade(&mut mix, 1.5, sr);
        for s in mix.iter_mut() {
            *s *= params.volume;
        }
        mix
    }
}