use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::str::from_utf8;
use wasmtime::{Engine, Error, Linker, Memory, Module, Result, Store, TypedFunc};

pub struct PhononNanoRuntime {
    store: Store<()>,
    memory: Memory,
    allocate_audio: TypedFunc<u32, u32>,
    prepare_windows: TypedFunc<(), i32>,
    decode_window: TypedFunc<(u32, i32), i32>,
    transcript_pointer: TypedFunc<(), u32>,
}

impl PhononNanoRuntime {
    pub fn load([runtime, weights, tokenizer]: [PathBuf; 3]) -> Result<Self> {
        let engine = Engine::default();
        let module = Module::from_file(&engine, runtime)?;
        let mut linker = Linker::new(&engine);
        linker.func_wrap("env", "emscripten_notify_memory_growth", |_: i32| ())?;
        let mut store = Store::new(&engine, ());
        let instance = linker.instantiate(&mut store, &module)?;
        instance
            .get_typed_func::<(), ()>(&mut store, "_initialize")?
            .call(&mut store, ())?;
        let memory = instance
            .get_memory(&mut store, "memory")
            .ok_or_else(|| Error::msg("missing Phonon Nano WASM memory"))?;
        let allocate = instance.get_typed_func::<u32, u32>(&mut store, "a")?;
        let mut upload = |path| -> Result<(u32, u32)> {
            let mut file = File::open(path)?;
            let length = u32::try_from(file.metadata()?.len())?;
            let pointer = allocate.call(&mut store, length)?;
            file.read_exact(buffer(
                memory.data_mut(&mut store),
                pointer,
                length as usize,
            )?)?;
            Ok((pointer, length))
        };
        let (weights, weights_length) = upload(weights)?;
        let (tokenizer, tokenizer_length) = upload(tokenizer)?;
        let load = instance.get_typed_func::<(u32, u32, u32, u32), i32>(&mut store, "c")?;
        if load.call(
            &mut store,
            (weights, weights_length, tokenizer, tokenizer_length),
        )? != 1
        {
            return Err(Error::msg(
                "Phonon Nano rejected model weights or tokenizer",
            ));
        }
        Ok(Self {
            memory,
            allocate_audio: instance.get_typed_func(&mut store, "d")?,
            prepare_windows: instance.get_typed_func(&mut store, "e")?,
            decode_window: instance.get_typed_func(&mut store, "f")?,
            transcript_pointer: instance.get_typed_func(&mut store, "g")?,
            store,
        })
    }

    pub fn transcribe(&mut self, audio: &[f32], beam_width: i32) -> Result<String> {
        let pointer = self
            .allocate_audio
            .call(&mut self.store, u32::try_from(audio.len())?)?;
        let destination = buffer(
            self.memory.data_mut(&mut self.store),
            pointer,
            size_of_val(audio),
        )?;
        for (bytes, sample) in destination.chunks_exact_mut(size_of::<f32>()).zip(audio) {
            bytes.copy_from_slice(&sample.to_le_bytes());
        }

        let windows = u32::try_from(self.prepare_windows.call(&mut self.store, ())?)?;
        let mut transcript = String::new();
        for window in 0..windows {
            let length = usize::try_from(
                self.decode_window
                    .call(&mut self.store, (window, beam_width))?,
            )?;
            if length == 0 {
                continue;
            }
            let pointer = self.transcript_pointer.call(&mut self.store, ())? as usize;
            let text = self
                .memory
                .data(&self.store)
                .get(pointer..pointer.saturating_add(length))
                .ok_or_else(|| Error::msg("invalid Phonon Nano WASM transcript"))?;
            if !transcript.is_empty() {
                transcript.push(' ');
            }
            transcript.push_str(from_utf8(text)?);
        }
        Ok(transcript)
    }
}

fn buffer(memory: &mut [u8], pointer: u32, length: usize) -> Result<&mut [u8]> {
    if pointer == 0 {
        return Err(Error::msg("Phonon Nano WASM allocation failed"));
    }
    let pointer = pointer as usize;
    memory
        .get_mut(pointer..pointer.saturating_add(length))
        .ok_or_else(|| Error::msg("invalid Phonon Nano WASM buffer"))
}
