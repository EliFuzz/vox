use std::path::Path;

pub struct PhononRuntime;

impl PhononRuntime {
    pub fn new(_: &Path) -> Self {
        panic!("Phonon requires macOS on Apple silicon")
    }

    pub fn transcribe(&mut self, _: &[f32]) -> String {
        unreachable!()
    }
}
