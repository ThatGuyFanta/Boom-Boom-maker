//! Minimal WAV writer (PCM 16/24-bit) — no external crates.

use std::fs::File;
use std::io::{Write, BufWriter};
use std::path::Path;

pub fn write_wav(path: &str, samples: &[f32], sample_rate: u32, bits: u16) -> Result<(), String> {
    if !matches!(bits, 16 | 24) {
        return Err(format!("unsupported bits {}", bits));
    }
    let path = Path::new(path);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let file = File::create(path).map_err(|e| e.to_string())?;
    let mut w = BufWriter::new(file);

    let channels: u16 = 1;
    let byte_rate = sample_rate * channels as u32 * (bits as u32 / 8);
    let block_align = channels * (bits / 8);
    let data_size = samples.len() as u32 * (bits as u32 / 8);
    let riff_size = 36 + data_size;

    // RIFF header
    w.write_all(b"RIFF").map_err(|e| e.to_string())?;
    w.write_all(&riff_size.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(b"WAVE").map_err(|e| e.to_string())?;

    // fmt chunk
    w.write_all(b"fmt ").map_err(|e| e.to_string())?;
    w.write_all(&16u32.to_le_bytes()).map_err(|e| e.to_string())?; // chunk size
    w.write_all(&1u16.to_le_bytes()).map_err(|e| e.to_string())?; // PCM
    w.write_all(&channels.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&sample_rate.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&byte_rate.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&block_align.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&bits.to_le_bytes()).map_err(|e| e.to_string())?;

    // data chunk
    w.write_all(b"data").map_err(|e| e.to_string())?;
    w.write_all(&data_size.to_le_bytes()).map_err(|e| e.to_string())?;

    match bits {
        16 => {
            for &s in samples {
                let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
                w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }
        24 => {
            for &s in samples {
                let v = (s.clamp(-1.0, 1.0) * 8_388_607.0) as i32;
                let bytes = v.to_le_bytes();
                w.write_all(&bytes[0..3]).map_err(|e| e.to_string())?;
            }
        }
        _ => unreachable!(),
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}