#[cfg(all(target_os = "macos"))]
mod macos;
#[cfg(not(all(target_os = "macos")))]
mod other;

#[cfg(all(target_os = "macos"))]
pub(in crate::asr::phononn) use macos::PhononNanoRuntime;

#[cfg(not(all(target_os = "macos")))]
pub(in crate::asr::phononn) use other::PhononNanoRuntime;
