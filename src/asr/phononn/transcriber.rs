use crate::asr::engine::{ready_check_files, AsrEngine};
use crate::asr::phononn::platform::PhononNanoRuntime;
use crate::settings::ModelId;
use std::path::Path;

pub fn load(model_dir: &Path) -> impl AsrEngine {
    let model_dir = model_dir
        .canonicalize()
        .expect("resolve Phonon Nano model directory");
    let files = ready_check_files(ModelId::PhononNano);
    let paths = std::array::from_fn(|index| model_dir.join(files[index]));
    PhononNanoRuntime::load(paths).expect("load Phonon Nano")
}

impl AsrEngine for PhononNanoRuntime {
    fn max_chunk_samples(&self) -> usize {
        usize::MAX
    }

    fn transcribe_chunk(&mut self, audio: &[f32]) -> String {
        self.transcribe(audio, 5).unwrap_or_else(|error| {
            eprintln!("Phonon Nano transcription failed: {error}");
            String::new()
        })
    }
}
