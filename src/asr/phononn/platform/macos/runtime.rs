use crate::asr::engine::SAMPLE_RATE;
use libloading::Library;
use std::borrow::Cow;
use std::error::Error;
use std::ffi::{c_char, c_int, c_long, c_void, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

type Load = unsafe extern "C" fn(
    weights: *const c_char,
    tokenizer: *const c_char,
    backend: c_int,
    metal_library: *const c_char,
    error: *mut c_char,
    error_capacity: c_int,
) -> *mut c_void;
type Transcribe = unsafe extern "C" fn(
    handle: *mut c_void,
    samples: *const f32,
    sample_count: c_long,
    beam_width: c_int,
    speech_gate: f32,
    threads: c_int,
    output: *mut c_char,
    output_capacity: c_long,
    windows: *mut c_int,
    error: *mut c_char,
    error_capacity: c_int,
) -> c_long;
type Free = unsafe extern "C" fn(handle: *mut c_void);

pub struct PhononNanoRuntime {
    _library: Library,
    handle: NonNull<c_void>,
    transcribe: Transcribe,
    free: Free,
    output: Vec<u8>,
}

unsafe impl Send for PhononNanoRuntime {}

impl PhononNanoRuntime {
    pub fn load(
        [library, weights, tokenizer, metal]: [PathBuf; 4],
    ) -> Result<Self, Box<dyn Error>> {
        let native_path = |path: &Path| CString::new(path.as_os_str().as_bytes());
        let weights = native_path(&weights)?;
        let tokenizer = native_path(&tokenizer)?;
        let metal = native_path(&metal)?;
        let library = unsafe { Library::new(library)? };
        let (load, transcribe, free) = unsafe {
            (
                *library.get::<Load>(b"pm_load\0")?,
                *library.get::<Transcribe>(b"pm_transcribe\0")?,
                *library.get::<Free>(b"pm_free\0")?,
            )
        };
        let mut error = [0u8; 512];
        let automatic_backend = 0;
        let handle = unsafe {
            load(
                weights.as_ptr(),
                tokenizer.as_ptr(),
                automatic_backend,
                metal.as_ptr(),
                error.as_mut_ptr().cast(),
                error.len() as c_int,
            )
        };
        let handle = NonNull::new(handle).ok_or_else(|| native_error(&error).into_owned())?;
        Ok(Self {
            _library: library,
            handle,
            transcribe,
            free,
            output: Vec::new(),
        })
    }

    pub fn transcribe(&mut self, audio: &[f32], beam_width: i32) -> Result<String, String> {
        let capacity = 4096 + audio.len() / (SAMPLE_RATE / 64);
        self.output.resize(self.output.len().max(capacity), 0);
        let mut error = [0u8; 256];
        let mut windows = 0;
        loop {
            let written = unsafe {
                (self.transcribe)(
                    self.handle.as_ptr(),
                    audio.as_ptr(),
                    audio.len() as c_long,
                    beam_width,
                    0.5,
                    4,
                    self.output.as_mut_ptr().cast(),
                    self.output.len() as c_long,
                    &mut windows,
                    error.as_mut_ptr().cast(),
                    error.len() as c_int,
                )
            };
            let Ok(written) = usize::try_from(written) else {
                return Err(native_error(&error).into_owned());
            };
            if written < self.output.len() {
                return Ok(String::from_utf8_lossy(&self.output[..written]).into_owned());
            }
            self.output.resize(written + 1, 0);
        }
    }
}

impl Drop for PhononNanoRuntime {
    fn drop(&mut self) {
        unsafe { (self.free)(self.handle.as_ptr()) }
    }
}

fn native_error(bytes: &[u8]) -> Cow<'_, str> {
    let length = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..length])
}
