//! Kick synthesis parameters (no serde for offline builds).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineKind {
    Zaag,
    Uptempo,
    Hardcore,
}

impl Default for EngineKind {
    fn default() -> Self {
        EngineKind::Zaag
    }
}

impl EngineKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            EngineKind::Zaag => "zaag",
            EngineKind::Uptempo => "uptempo",
            EngineKind::Hardcore => "hardcore",
        }
    }

    pub fn all() -> &'static [EngineKind] {
        &[EngineKind::Zaag, EngineKind::Uptempo, EngineKind::Hardcore]
    }
}

#[derive(Debug, Clone)]
pub struct KickParams {
    pub engine: EngineKind,
    pub length_ms: f32,
    pub sample_rate: u32,
    pub bpm: f32,
    pub volume: f32,

    pub start_freq: f32,
    pub end_freq: f32,
    pub pitch_drop_ms: f32,
    pub pitch_curve: f32,

    pub sub_level: f32,
    pub body_level: f32,
    pub mid_level: f32,
    pub high_level: f32,
    pub tok_level: f32,
    pub noise_level: f32,

    pub drive: f32,
    pub mid_drive: f32,
    pub clip_threshold: f32,
    pub saturation: f32,

    pub resonance_hz: f32,
    pub resonance_q: f32,
    pub low_cut: f32,
    pub high_cut: f32,

    pub tail_length: f32,
    pub body_decay: f32,
    pub punch: f32,
    pub tightness: f32,

    pub tok_brightness: f32,
    pub tok_decay_ms: f32,

    pub fm_amount: f32,
    pub metallic: f32,
    pub industrial: f32,
}

impl Default for KickParams {
    fn default() -> Self {
        Self {
            engine: EngineKind::Zaag,
            length_ms: 480.0,
            sample_rate: 44100,
            bpm: 150.0,
            volume: 0.9,
            start_freq: 210.0,
            end_freq: 42.0,
            pitch_drop_ms: 90.0,
            pitch_curve: 3.1,
            sub_level: 0.9,
            body_level: 0.75,
            mid_level: 0.65,
            high_level: 0.25,
            tok_level: 0.4,
            noise_level: 0.15,
            drive: 4.0,
            mid_drive: 5.2,
            clip_threshold: 0.85,
            saturation: 0.6,
            resonance_hz: 1700.0,
            resonance_q: 4.0,
            low_cut: 25.0,
            high_cut: 12000.0,
            tail_length: 0.72,
            body_decay: 0.35,
            punch: 0.8,
            tightness: 0.5,
            tok_brightness: 0.7,
            tok_decay_ms: 12.0,
            fm_amount: 0.0,
            metallic: 0.0,
            industrial: 0.0,
        }
    }
}