#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod macos;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use macos::PhononRuntime;

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod other;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub use other::PhononRuntime;
