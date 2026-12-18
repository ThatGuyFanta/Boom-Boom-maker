//! BOOM BOOM MAKER v1.10 — Professional Hard Dance Kick Generator (Rust)

mod dsp;
mod engines;
mod audio;

use engines::{generate_kick, default_params, params::EngineKind};
use audio::wav::write_wav;
use std::env;
use std::path::Path;

fn main() {
    let args: Vec<String> = env::args().collect();
    println!("BOOM BOOM MAKER v1.10 (Rust)");
    println!("============================\n");

    let engine = if args.len() > 1 {
        match args[1].to_lowercase().as_str() {
            "uptempo" | "up" => EngineKind::Uptempo,
            "hardcore" | "hc" => EngineKind::Hardcore,
            _ => EngineKind::Zaag,
        }
    } else {
        EngineKind::Zaag
    };

    let params = default_params(engine);
    println!("Engine:    {}", params.engine.as_str());
    println!("Length:    {:.0} ms", params.length_ms);
    println!("Start/End: {:.0} → {:.0} Hz", params.start_freq, params.end_freq);
    println!("Generating…");

    let audio = generate_kick(&params);
    let peak = audio.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let has_nan = audio.iter().any(|v| !v.is_finite());
    println!(
        "Done. samples={}  peak={:.3}  nan={}  duration={:.0}ms",
        audio.len(),
        peak,
        has_nan,
        audio.len() as f32 / params.sample_rate as f32 * 1000.0
    );

    let out_dir = Path::new("output");
    let _ = std::fs::create_dir_all(out_dir);
    let path = out_dir.join(format!("{}_default.wav", params.engine.as_str()));
    match write_wav(path.to_str().unwrap(), &audio, params.sample_rate, 24) {
        Ok(()) => println!("Wrote {}", path.display()),
        Err(e) => eprintln!("WAV write error: {}", e),
    }

    if args.iter().any(|a| a == "--all") {
        for eng in EngineKind::all() {
            let p = default_params(*eng);
            let a = generate_kick(&p);
            let path = out_dir.join(format!("{}_default.wav", p.engine.as_str()));
            match write_wav(path.to_str().unwrap(), &a, p.sample_rate, 24) {
                Ok(()) => println!("Wrote {}", path.display()),
                Err(e) => eprintln!("error: {}", e),
            }
        }
    }

    println!("\nUsage: boom_boom_maker [zaag|uptempo|hardcore] [--all]");
}