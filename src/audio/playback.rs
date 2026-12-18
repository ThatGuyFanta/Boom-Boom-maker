//! Simple blocking playback via cpal (used for preview).

use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
use std::sync::Mutex;

/// Play mono f32 samples at given sample rate (blocking until finished or stopped).
pub fn play_blocking(samples: &[f32], sample_rate: u32) -> Result<()> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .context("no output device")?;

    let config = device.default_output_config().context("default config")?;
    let channels = config.channels() as usize;
    let out_sr = config.sample_rate().0;

    // Naive resample if needed (linear)
    let data: Vec<f32> = if out_sr != sample_rate {
        resample_linear(samples, sample_rate, out_sr)
    } else {
        samples.to_vec()
    };

    let pos = Arc::new(Mutex::new(0usize));
    let done = Arc::new(AtomicBool::new(false));
    let pos2 = pos.clone();
    let done2 = done.clone();
    let data = Arc::new(data);

    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => {
            let data = data.clone();
            device.build_output_stream(
                &config.into(),
                move |out: &mut [f32], _| {
                    let mut p = pos2.lock().unwrap();
                    for frame in out.chunks_mut(channels) {
                        let s = if *p < data.len() { data[*p] } else { 0.0 };
                        for ch in frame.iter_mut() {
                            *ch = s;
                        }
                        *p += 1;
                    }
                    if *p >= data.len() {
                        done2.store(true, Ordering::SeqCst);
                    }
                },
                |e| eprintln!("stream error: {}", e),
                None,
            )?
        }
        cpal::SampleFormat::I16 => {
            let data = data.clone();
            device.build_output_stream(
                &config.into(),
                move |out: &mut [i16], _| {
                    let mut p = pos2.lock().unwrap();
                    for frame in out.chunks_mut(channels) {
                        let s = if *p < data.len() {
                            (data[*p].clamp(-1.0, 1.0) * 32767.0) as i16
                        } else {
                            0
                        };
                        for ch in frame.iter_mut() {
                            *ch = s;
                        }
                        *p += 1;
                    }
                    if *p >= data.len() {
                        done2.store(true, Ordering::SeqCst);
                    }
                },
                |e| eprintln!("stream error: {}", e),
                None,
            )?
        }
        _ => anyhow::bail!("unsupported sample format"),
    };

    stream.play()?;
    while !done.load(Ordering::SeqCst) {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    // small drain
    std::thread::sleep(std::time::Duration::from_millis(50));
    Ok(())
}

fn resample_linear(input: &[f32], from_sr: u32, to_sr: u32) -> Vec<f32> {
    if from_sr == to_sr || input.is_empty() {
        return input.to_vec();
    }
    let ratio = to_sr as f64 / from_sr as f64;
    let out_len = (input.len() as f64 * ratio) as usize;
    let mut out = vec![0.0f32; out_len];
    for (i, o) in out.iter_mut().enumerate() {
        let src = i as f64 / ratio;
        let i0 = src.floor() as usize;
        let i1 = (i0 + 1).min(input.len() - 1);
        let t = (src - i0 as f64) as f32;
        *o = input[i0] * (1.0 - t) + input[i1] * t;
    }
    out
}