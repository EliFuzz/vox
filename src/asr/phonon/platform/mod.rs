#[cfg(all(target_os = "macos"))]
mod macos;
#[cfg(all(target_os = "macos"))]
pub use macos::PhononRuntime;

#[cfg(not(all(target_os = "macos")))]
mod other;
#[cfg(not(all(target_os = "macos")))]
pub use other::PhononRuntime;
