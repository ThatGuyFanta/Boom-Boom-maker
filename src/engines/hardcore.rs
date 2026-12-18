//! HARDCORE ENGINE v1.10 — Industrial / dark / metallic kicks.

use crate::dsp::envelopes::{exponential_decay, pitch_envelope_hd, punch_envelope};
use crate::dsp::oscillators::{generate_layer, transient_click, pink_noise, Waveform};
use crate::dsp::distortion::{
    soft_clip, soft_clip_buf, tube_saturation_buf, polynomial_waveshaper_buf,
    foldback_buf, safe_normalize, apply_fade, parallel_sat, soft_limit_buf, bitcrush,
};
use crate::dsp::filters::{
    multi_band_distort, one_pole_hp, one_pole_lp, dc_block, Biquad,
};
use super::params::KickParams;

pub struct HardcoreEngine;

impl HardcoreEngine {
    pub fn defaults() -> KickParams {
        let mut p = KickParams::default();
        p.engine = super::params::EngineKind::Hardcore;
        p.length_ms = 420.0;
        p.start_freq = 170.0;
        p.end_freq = 36.0;
        p.pitch_drop_ms = 75.0;
        p.pitch_curve = 2.8;
        p.sub_level = 0.95;
        p.body_level = 0.9;
        p.mid_level = 0.55;
        p.high_level = 0.38;
        p.tok_level = 0.55;
        p.noise_level = 0.18;
        p.drive = 5.5;
        p.mid_drive = 4.5;
        p.resonance_hz = 850.0;
        p.resonance_q = 2.4;
        p.tail_length = 0.6;
        p.punch = 0.8;
        p.metallic = 0.55;
        p.industrial = 0.55;
        p.tok_brightness = 0.6;
        p.tok_decay_ms = 14.0;
        p.saturation = 0.75;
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
            0.7,
        );

        let sub_decay = 0.16 + params.tail_length * 0.42;
        let mut sub_amp = exponential_decay(n, sub_decay as f64, sr, 1.5);
        let punch = punch_envelope(n, sr, params.punch * 0.75, 20.0);
        for i in 0..n {
            sub_amp[i] = (sub_amp[i] + punch[i]).clamp(0.0, 1.35);
        }

        let body_amp = exponential_decay(n, (0.09 + params.body_decay * 0.28) as f64, sr, 2.0);
        let mid_amp = exponential_decay(n, (0.07 + params.tail_length * 0.16) as f64, sr, 2.3);
        let high_amp = exponential_decay(n, 0.048, sr, 2.8);

        let tok_len = (((params.tok_decay_ms + 10.0) * sr as f32 / 1000.0) as usize).min(n);
        let tok = transient_click(tok_len, sr, params.tok_brightness, params.tok_decay_ms / 1000.0);

        let sub_freq: Vec<f32> = freq.iter().map(|f| f * 0.5).collect();
        let mut sub = generate_layer(n, &sub_freq, &sub_amp, Waveform::Sine, sr, 0.0, 0.1, 1.0);
        parallel_sat(&mut sub, 1.4, 0.3);
        for s in sub.iter_mut() {
            *s = soft_clip(*s * 1.15, 1.25);
        }

        let body_freq: Vec<f32> = freq.iter().map(|f| f * 0.95).collect();
        let mut body = generate_layer(
            n, &body_freq, &body_amp, Waveform::Sine, sr, 0.0,
            0.75 + params.fm_amount + params.metallic * 0.4, 2.0,
        );
        tube_saturation_buf(&mut body, 2.8 + params.drive * 0.25, 0.14);
        polynomial_waveshaper_buf(&mut body, 0.45);

        let mid_freq: Vec<f32> = freq.iter().map(|f| f * (1.35 + params.metallic * 0.8)).collect();
        let mut mid = generate_layer(n, &mid_freq, &mid_amp, Waveform::Saw, sr, 0.0, 0.4, 1.5);
        if params.industrial > 0.2 {
            foldback_buf(&mut mid, 0.5 + (1.0 - params.industrial) * 0.2);
            for s in mid.iter_mut() {
                *s *= 1.0 + params.industrial * 0.5;
            }
        }
        soft_clip_buf(&mut mid, 2.2 + params.drive * 0.2);

        let high_freq: Vec<f32> = freq.iter().map(|f| f * (3.2 + params.metallic)).collect();
        let mut high = generate_layer(n, &high_freq, &high_amp, Waveform::Triangle, sr, 0.0, 0.2, 1.0);
        soft_clip_buf(&mut high, 2.8);
        for s in high.iter_mut() {
            *s *= 1.4;
        }

        let mut nse = pink_noise(n, 7);
        let nse_env = exponential_decay(n, 0.07, sr, 3.2);
        for i in 0..n {
            if params.industrial > 0.25 {
                nse[i] = bitcrush(nse[i], 5.5 + (1.0 - params.industrial) * 5.0);
            }
        }
        for i in (1..n).rev() {
            nse[i] = (nse[i] - nse[i - 1]) * 0.55 * nse_env[i];
        }
        nse[0] = 0.0;
        one_pole_hp(&mut nse, 400.0, sr);

        let mut mix = vec![0.0f32; n];
        for i in 0..n {
            mix[i] = sub[i] * params.sub_level
                + body[i] * params.body_level
                + mid[i] * params.mid_level
                + high[i] * params.high_level
                + nse[i] * (params.noise_level + params.industrial * 0.3);
            if i < tok_len {
                mix[i] += tok[i] * params.tok_level;
            }
        }

        multi_band_distort(
            &mut mix, sr,
            1.9 + params.drive * 0.28,
            3.5 + params.drive * 0.45,
            2.8 + params.industrial * 0.8,
            50.0, 3800.0,
        );
        polynomial_waveshaper_buf(&mut mix, 0.45 + params.metallic * 0.25);
        soft_limit_buf(&mut mix, params.clip_threshold * 0.95);
        soft_clip_buf(&mut mix, 1.55);

        let mut body_eq = Biquad::peak(120.0, 1.1, 3.0, sr);
        let dry = mix.clone();
        body_eq.process_buf(&mut mix);
        for i in 0..n {
            mix[i] = 0.75 * dry[i] + 0.25 * mix[i];
        }

        dc_block(&mut mix);
        if params.low_cut > 10.0 {
            one_pole_hp(&mut mix, params.low_cut, sr);
        }
        if params.high_cut < 18000.0 {
            one_pole_lp(&mut mix, params.high_cut, sr);
        }

        safe_normalize(&mut mix, 0.96);
        apply_fade(&mut mix, 2.0, sr);
        for s in mix.iter_mut() {
            *s *= params.volume;
        }
        mix
    }
}