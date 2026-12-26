# Vox

**Vox** is a small macOS menu bar app for local speech-to-text.
Hold a shortcut, talk, and it drops the text right where your cursor already is.

No giant window. No extra editor. No copy/paste dance.

> Speak. Release. Keep moving.

<video controls autoplay loop muted src="https://github.com/user-attachments/assets/33c9994b-2b58-421b-b949-b9faedea1ba8"></video>

## Features

- **local transcription** - your speech becomes text on-device
- **cursor-first output** - words land in the app you're already using
- **two recording styles** - push-to-talk or toggle-to-talk (Press `Fn + Left Control` to talk, release to paste. Or double-press to toggle)
- **pick your mic, pick your model** - without digging through settings files

## Quick start

1. Use GitHub Releases to grab the latest version of **Vox** for macOS. Just download, unzip, and move it to your Applications folder.
2. Open **Vox**
3. Allow **Accessibility** on macOS _(and **Input Monitoring** too, if macOS asks)_
4. Hold **Fn + Left Control** to talk
5. Release to paste text or wait a half-second for it to paste automatically while you keep talking
6. Double-press the shortcut for **toggle-to-talk**

## Under the hood

| area             | details                                                                  |
| ---------------- | ------------------------------------------------------------------------ |
| input            | selectable microphone device                                             |
| speech detection | VAD-gated recording                                                      |
| transcription    | local ASR pipeline                                                       |
| models           | Parakeet (ML/EN), moonshine, whistle, phonon                             |
| post-processing  | sentence normalization + punctuation cleanup                             |
| output           | paste at cursor + restore previous clipboard                             |
| settings         | `~/.vox/settings.json`                                                   |
| language         | optional 2-letter (e.g. `en`, `de`) for Parakeet ML; empty = auto-detect |
| model cache      | `~/.vox/models/`                                                         |
| model delivery   | downloads models when needed                                             |

## Models

| Model Name                           | Params | Precision                    | Size      | VRAM     | License                |
| ------------------------------------ | ------ | ---------------------------- | --------- | -------- | ---------------------- |
| `nvidia/parakeet-tdt-0.6b-v3` (ML)   | `0.6B` | `F16/BF16`                   | `1.4 GB`  | `1.4 GB` | `CC-BY-4.0`            |
| `nvidia/parakeet-tdt-0.6b-v2` (EN)   | `0.6B` | `F16/BF16`                   | `1.4 GB`  | `1.4 GB` | `CC-BY-4.0`            |
| `fermionresearch/phonon-2.5-english` | `0.6B` | `mixed low-bit quantization` | `158 MB`  | `1.3 GB` | `CC-BY-4.0/Apache-2.0` |
| `moonshine-ai/moonshine`             | `61M`  | `FP32`                       | `250 MB`  | `350 MB` | `MIT`                  |
| `cactus-compute/whistle`             | `55M`  | `2-to-4-bit`                 | `16.9 MB` | `50 MB`  | `Apache-2.0`           |
