pub mod params;
pub mod zaag;
pub mod uptempo;
pub mod hardcore;

pub use params::KickParams;
pub use zaag::ZaagEngine;
pub use uptempo::UptempoEngine;
pub use hardcore::HardcoreEngine;

use params::EngineKind;

pub fn generate_kick(params: &KickParams) -> Vec<f32> {
    match params.engine {
        EngineKind::Zaag => ZaagEngine::generate(params),
        EngineKind::Uptempo => UptempoEngine::generate(params),
        EngineKind::Hardcore => HardcoreEngine::generate(params),
    }
}

pub fn default_params(engine: EngineKind) -> KickParams {
    match engine {
        EngineKind::Zaag => ZaagEngine::defaults(),
        EngineKind::Uptempo => UptempoEngine::defaults(),
        EngineKind::Hardcore => HardcoreEngine::defaults(),
    }
}