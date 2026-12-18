use libloading::Library;
use serde_json::Value;
use std::ffi::{c_char, c_double, c_float, c_int, c_void, CStr, CString};
use std::path::Path;

type Open = unsafe extern "C" fn(*const c_char, c_int, c_int, *mut c_char, c_int) -> *mut c_void;
type Transcribe = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    *const c_float,
    i64,
    c_int,
    c_double,
    c_double,
    Option<unsafe extern "C" fn(c_int, c_int, *mut c_void)>,
    *mut c_void,
    *const c_int,
    *mut c_char,
    c_int,
) -> *mut c_char;
type Free = unsafe extern "C" fn(*mut c_char);
type Close = unsafe extern "C" fn(*mut c_void);

pub struct PhononRuntime {
    _library: Library,
    handle: *mut c_void,
    transcribe: Transcribe,
    free: Free,
    close: Close,
}

unsafe impl Send for PhononRuntime {}

impl PhononRuntime {
    pub fn new(model_dir: &Path) -> Self {
        let dylib = model_dir
            .join("libphonon_coreml.dylib")
            .canonicalize()
            .expect("resolve phonon dylib path");
        let bundle = CString::new(
            model_dir
                .canonicalize()
                .expect("resolve phonon model directory")
                .to_string_lossy()
                .as_bytes(),
        )
        .expect("invalid phonon model path");
        let library = unsafe { Library::new(dylib) }.expect("load phonon dylib");
        let (open, transcribe, free, close) = unsafe {
            (
                *library.get::<Open>(b"pcm_open\0").expect("load pcm_open"),
                *library
                    .get::<Transcribe>(b"pcm_transcribe_long\0")
                    .expect("load pcm_transcribe_long"),
                *library.get::<Free>(b"pcm_free\0").expect("load pcm_free"),
                *library
                    .get::<Close>(b"pcm_close\0")
                    .expect("load pcm_close"),
            )
        };
        let mut error = [0i8; 1024];
        let handle = unsafe {
            open(
                bundle.as_ptr(),
                4,
                0,
                error.as_mut_ptr(),
                error.len() as c_int,
            )
        };
        Self {
            _library: library,
            handle,
            transcribe,
            free,
            close,
        }
    }

    pub fn transcribe(&mut self, audio: &[f32]) -> String {
        let mut error = [0i8; 1024];
        let result = unsafe {
            (self.transcribe)(
                self.handle,
                std::ptr::null(),
                audio.as_ptr(),
                audio.len() as i64,
                1,
                0.0,
                0.0,
                None,
                std::ptr::null_mut(),
                std::ptr::null(),
                error.as_mut_ptr(),
                error.len() as c_int,
            )
        };
        if result.is_null() {
            eprintln!(
                "phonon transcribe failed: {}",
                unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy()
            );
            return String::new();
        }
        let text = unsafe { CStr::from_ptr(result) }.to_bytes();
        let parsed = serde_json::from_slice::<Value>(text)
            .ok()
            .and_then(|value| value["text"].as_str().map(str::to_owned))
            .unwrap_or_default();
        unsafe { (self.free)(result) };
        parsed
    }
}

impl Drop for PhononRuntime {
    fn drop(&mut self) {
        unsafe { (self.close)(self.handle) }
    }
}
