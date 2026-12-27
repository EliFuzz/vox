use crate::settings::ModelId;
use std::path::Path;

pub fn ready_check_files(id: ModelId) -> &'static [&'static str] {
    match id {
        ModelId::ParakeetML => &["encoder.mlmodelc"],
        ModelId::ParakeetEN => &["encoder.mlmodelc"],
        ModelId::Whistle => &["whistle.cact"],
        ModelId::Moonshine => &[
            "frontend.ort",
            "encoder.ort",
            "adapter.ort",
            "cross_kv.ort",
            "decoder_kv.ort",
            "tokenizer.bin",
            "streaming_config.json",
        ],
        ModelId::Phonon => &[
            "libphonon_coreml.dylib",
            "manifest.json",
            "decoder.bin",
            "Phonon-2.5-English.mlmodelc",
        ],
        ModelId::PhononNano => &[
            #[cfg(target_os = "macos")]
            "libphonon_nano-macos-arm64.dylib",
            #[cfg(not(target_os = "macos"))]
            "pn.wasm",
            "phonon_nano.fmn",
            "tokenizer.model",
            #[cfg(target_os = "macos")]
            "phonon_nano-macos-arm64.metallib",
        ],
    }
}

pub(super) const SAMPLE_RATE: usize = 16_000;
pub(super) const MAX_CHUNK_SAMPLES: usize = SAMPLE_RATE * 30;

pub trait AsrEngine: Send {
    fn max_chunk_samples(&self) -> usize;
    fn transcribe_chunk(&mut self, audio: &[f32]) -> String;
}

pub struct Asr {
    engine: Box<dyn AsrEngine>,
}

impl Asr {
    pub fn new(model_id: ModelId, model_dir: &Path) -> Self {
        let engine: Box<dyn AsrEngine> = match model_id {
            ModelId::ParakeetML | ModelId::ParakeetEN => {
                Box::new(super::parakeet::ParakeetAsr::new(model_id, model_dir))
            }
            ModelId::Moonshine => Box::new(super::moonshine::MoonshineAsr::new(model_dir)),
            ModelId::Whistle => Box::new(super::whistle::WhistleAsr::new(model_dir)),
            ModelId::Phonon => Box::new(super::phonon::PhononAsr::new(model_dir)),
            ModelId::PhononNano => Box::new(crate::asr::phononn::transcriber::load(model_dir)),
        };
        Self { engine }
    }

    pub fn transcribe(&mut self, audio: &[f32]) -> String {
        if audio.is_empty() {
            return String::new();
        }
        let max = self.engine.max_chunk_samples();
        if audio.len() <= max {
            return self.engine.transcribe_chunk(audio);
        }
        audio
            .chunks(max)
            .map(|c| self.engine.transcribe_chunk(c))
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }
}
