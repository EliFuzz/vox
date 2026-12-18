use crate::asr::engine::AsrEngine;
use crate::asr::phonon::platform::PhononRuntime;
use std::path::Path;

pub struct PhononAsr {
    runtime: PhononRuntime,
}

impl PhononAsr {
    pub fn new(model_dir: &Path) -> Self {
        Self {
            runtime: PhononRuntime::new(model_dir),
        }
    }
}

impl AsrEngine for PhononAsr {
    fn max_chunk_samples(&self) -> usize {
        usize::MAX
    }

    fn transcribe_chunk(&mut self, audio: &[f32]) -> String {
        self.runtime.transcribe(audio)
    }
}
