<table>
  <thead>
    <tr>
      <th style="text-align:center"><a href="README_ja.md">日本語</a></th>
      <th style="text-align:center"><a href="README.md">English</a></th>
    </tr>
  </thead>
</table>

# xlanguage-dubbing

![Python](https://img.shields.io/badge/python-3.13%2B-blue)
![Platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-lightgrey)
![License](https://img.shields.io/badge/license-MIT-green)

`xlanguage-dubbing` is a local video dubbing pipeline for Apple Silicon Macs. It transcribes source speech, detects or uses the source language, translates the transcript, generates cloned speech in the target language, retimes the video around the generated speech, and muxes the dubbed voice with either the original audio or a Demucs-separated background stem.

The repository is aimed at local media workflows where model inference, translation, TTS, checkpointing, and final rendering all run on the user's machine.

## Demo

This demo shows the result of translating and dubbing a short English video into Japanese.

<a href="https://youtube.com/shorts/amYVIorgOQQ?si=FEm-2MLur4STlzdu">
  <img src="https://img.youtube.com/vi/amYVIorgOQQ/hqdefault.jpg" alt="English-to-Japanese dubbing demo" width="250">
</a>

## Contents

- [Demo](#demo)
- [Features](#features)
- [How It Works](#how-it-works)
- [Tech Stack](#tech-stack)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Engine Notes](#engine-notes)
- [Resume and Outputs](#resume-and-outputs)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [License](#license)

## Features

- Batch-processes videos found recursively under `VIDEO_FOLDER`.
- Prompts for a single video path when `VIDEO_FOLDER` has no supported videos.
- Supports `.mp4`, `.mkv`, `.mov`, `.webm`, and `.m4v` inputs.
- Uses VibeVoice-ASR by default for multilingual and code-switched transcription with built-in speaker information.
- Offers whisper.cpp ASR with Silero VAD and pyannote speaker diarization as an optional mode.
- Offers NeMo-Speech.cpp transcription with integrated diarization for up to eight speakers.
- Optionally separates vocals and background audio with Demucs `--two-stems vocals`.
- Preserves the raw-audio fallback path when Demucs separation is disabled.
- Normalizes ASR segments with merge rules, spaCy sentence splitting, and sentence-unit merging.
- Uses PLaMo 3 Translate 8B Q4_K_M for every language pair, limited to its 53 officially supported languages.
- Provides three TTS engines: OmniVoice, VoxCPM2, and Irodori-TTS-Server.
- Builds engine-specific speaker and per-segment reference audio for cloned speech synthesis.
- Retimes the source video to match generated TTS durations.
- Saves resumable checkpoints and intermediate artifacts per video.
- Includes a configuration-matrix runner for supported ASR, audio-source, and TTS combinations.

## How It Works

1. Probe the input video with `ffprobe`.
2. Prepare the ASR/reference audio:
   - `ENABLE_AUDIO_SEPARATION=true`: Demucs creates `vocals.wav` and `no_vocals.wav`.
   - `ENABLE_AUDIO_SEPARATION=false`: the original media audio is used directly.
3. Transcribe speech with `ASR_ENGINE`.
4. Assign or reuse speaker IDs, then merge and split segments.
5. Detect the source language when `INPUT_LANG=auto`.
6. Translate each segment into `OUTPUT_LANG`.
7. Generate cloned TTS audio per translated segment.
8. Retiming splits the source video and background audio into chunks that match TTS timing.
9. FFmpeg muxes the retimed video, dubbed track, and background/original track into the final MP4.

## Tech Stack

- Python 3.13 package managed by `uv` and built with Hatchling.
- FFmpeg and ffprobe for media probing, transcoding, retiming, and muxing.
- Demucs for optional vocal/background separation.
- spaCy for sentence-aware segment splitting.
- Official VibeVoice-ASR Q8 GGUF plus its Q8 audio projector through `llama-server` for the default ASR path.
- whisper.cpp, Silero VAD, and pyannote.audio for the optional whisper ASR path.
- Official `llama.cpp` / `llama-server` and Hugging Face Hub for local GGUF translation.
- OmniVoice, VoxCPM2, and Irodori-TTS-Server for voice-cloned TTS.
- PyTorch, torchaudio, TorchCodec, soundfile, and pydub for audio/model support.

## Requirements

- macOS on Apple Silicon.
- Python 3.13 or newer.
- Homebrew packages:

```bash
brew install ffmpeg uv llama.cpp
```

- A native `llama-server` supporting VibeVoice Q8 audio input and the PLaMo `plamo3` tokenizer; Homebrew 1.1.0 passed VibeVoice transcription and reference-clip inference. Upgrade an older Homebrew installation with `brew upgrade llama.cpp`.
- Internet access for first-time dependency and model downloads.
- A Hugging Face token in `HF_AUTH_TOKEN` when using whisper mode with pyannote diarization, and for any gated or authenticated model downloads.

Linux, Windows, and CUDA workflows are not supported by this repository configuration.

Dependency resolution targets macOS arm64. The project pins PyTorch `2.15.0`, TorchAudio `2.11.1`, TorchCodec `1.0.0`, and Demucs `4.1.0`; native decoding and synthetic media checks passed with FFmpeg `9.1`. Keep FFmpeg 9. MLX Audio, MLX, and MLX LM are no longer required. Irodori uses its separate pinned server environment described below.

## Installation

```bash
git clone https://github.com/Shuichi346/xlanguage-dubbing.git
cd xlanguage-dubbing
uv sync
uv run python -m spacy download en_core_web_sm
cp .env.example .env
```

Edit `.env` before running. At minimum, set `VIDEO_FOLDER`, `INPUT_LANG`, `OUTPUT_LANG`, `ASR_ENGINE`, `TTS_ENGINE`, and any model/token settings required by your selected engines.

For whisper.cpp ASR, install CMake and run the optional setup script:

```bash
brew install cmake
chmod +x scripts/setup_whisper.sh
./scripts/setup_whisper.sh
```

The script clones or updates `whisper.cpp`, builds `whisper-cli`, and downloads the configured Whisper and VAD models.

For Irodori TTS, run the setup helper from this repository root, for both new and existing server installations:

```bash
bash scripts/setup_irodori.sh
```

The helper clones [Shuichi346/Irodori-TTS-Server-nonWatermark](https://github.com/Shuichi346/Irodori-TTS-Server-nonWatermark), pinned to commit `6c487462a97577af9b079c2ff80405987a67b68a`. It installs the server's committed lockfile with `uv sync --python 3.13 --locked --extra cpu --inexact`; that lockfile pins the [Irodori-TTS-nonWatermark inference package](https://github.com/Shuichi346/Irodori-TTS-nonWatermark) to commit `968a3c705dbba68d7d16aa73826e3eea666aa716`. Both the server and inference package use the nonWatermark forks. SilentCipher initialization, watermark embedding, and their dependencies are removed. The server API and MeanFlow checkpoint remain unchanged; no speedup has been measured here.

The Irodori environment uses Python 3.13 with PyTorch `2.15.0`, TorchAudio `2.11.1` and TorchCodec `1.0.0`, selected by the committed server lock without dependency overrides. The helper preserves an incompatible `.venv` as `.venv-before-python313-<timestamp>-<pid>` before creating the new environment. The old `./Irodori-TTS-Server` checkout is preserved. The helper rejects an existing checkout from another repository rather than changing its origin. Use the new default directory or a separate clone of the server fork; clean fork checkouts are updated to the pinned server commit.

For a custom server location, pass the same path used by `IRODORI_TTS_DIR` as the helper's first argument, for example `bash scripts/setup_irodori.sh /absolute/path/Irodori-TTS-Server-nonWatermark`. The helper also accepts an exported `IRODORI_TTS_DIR`; it does not load `.env`. Updating the checkpoint name alone does not update the inference package. See the [Irodori migration settings](#irodori-meanflow) and [runtime details](NOTES.md#2026-12-03).

The default `IRODORI_TTS_DIR=./Irodori-TTS-Server-nonWatermark` expects that checkout inside this repository root. When `TTS_ENGINE=irodori`, the pipeline first uses that server environment in a short-lived process to build missing speaker-reference latent caches. With `IRODORI_TTS_AUTO_START=true`, it then starts the long-running server automatically.

## Usage

Put supported videos in `VIDEO_FOLDER` and run:

```bash
uv run xlanguage-dubbing
```

The CLI scans `VIDEO_FOLDER` recursively. If no supported video is found, it asks for a direct video file path.

To generate a helper server script:

```bash
uv run xlanguage-dubbing --generate-script
```

When `TTS_ENGINE=irodori`, the generated `start_servers.sh` starts Irodori-TTS-Server with the configured host and port. OmniVoice and VoxCPM2 run in-process. Translation starts and stops its own local `llama-server` automatically; no manual translation-server launch is needed.

Irodori binds to `127.0.0.1` by default. Pipeline-owned startup and generated launchers require `IRODORI_TTS_API_KEY` for a non-loopback bind; the same key is sent with API requests. The Irodori launcher has owner-only permissions (`0700`) and includes the configured key when set. Regenerate it with `uv run xlanguage-dubbing --generate-script` after changing configuration. Existing launchers and externally managed servers are not updated automatically.

## Configuration

All runtime settings are read from `.env`. See [.env.example](.env.example) for the full list.

### Core Settings

| Setting | Purpose |
|---|---|
| `VIDEO_FOLDER` | Folder scanned recursively for source videos. |
| `TEMP_ROOT` | Checkpoint and intermediate output root. |
| `OUTPUT_SUFFIX` | Suffix appended to generated videos. |
| `KEEP_TEMP` | Keep or delete each video's temporary working directory after muxing. |
| `INPUT_LANG` | PLaMo-supported source language code, or `auto`. |
| `OUTPUT_LANG` | PLaMo-supported target language code, also subject to TTS language restrictions. |
| `TTS_SAMPLE_RATE` | Project-standard TTS/output audio sample rate. |
| `TTS_CHANNELS` | Project-standard TTS/output audio channel count. |
| `ORIGINAL_VOLUME` | Raw original audio volume when audio separation is disabled. |
| `DUBBED_VOLUME` | Dubbed voice volume in the final mix. |
| `OUTPUT_SIZE` | Output video height used during retiming encode. |

When `ENABLE_AUDIO_SEPARATION=true`, the separated background stem is mixed at full volume. `ORIGINAL_VOLUME` only applies to raw original audio when `ENABLE_AUDIO_SEPARATION=false`.

### ASR and Audio Source

| Setting | Purpose |
|---|---|
| `ASR_ENGINE` | `vibevoice`, `whisper`, or `nemo-speech`. |
| `ENABLE_AUDIO_SEPARATION` | Use Demucs `vocals` / `no_vocals` stems when `true`; use original media audio when `false`. |
| `DEMUCS_MODEL` | Demucs model name, default `htdemucs`. Use `htdemucs_ft` for the fine-tuned model when quality is preferred over speed. |
| `DEMUCS_DEVICE` | Demucs inference device, default `mps` for Apple Silicon. Set `cpu` when MPS is unavailable or unstable. |
| `WHISPER_MODEL` | whisper.cpp model name used by `scripts/setup_whisper.sh` and whisper mode. |
| `WHISPER_LANG` | whisper.cpp language argument; normally follows `INPUT_LANG` or `auto`. |
| `VAD_MODEL` | whisper.cpp VAD model name. |
| `WHISPER_CPP_DIR` | Local whisper.cpp checkout path. |
| `VIBEVOICE_SERVER_BIN` | Compatible `llama-server` name or path. Blank resolves the installed PATH/Homebrew executable. |
| `VIBEVOICE_N_CTX` | Native context length, default `65536`. Must exceed `VIBEVOICE_MAX_TOKENS` plus input tokens. |
| `VIBEVOICE_N_GPU_LAYERS` | GPU layers, default `-1` for Metal. Set `0` for CPU, including the audio projector. |
| `VIBEVOICE_MAX_TOKENS` | Maximum VibeVoice generation tokens. |
| `VIBEVOICE_CONTEXT` | Optional context prompt for VibeVoice-ASR. |
| `NEMO_SPEECH_BIN` | Installed NeMo-Speech.cpp executable; defaults to `nemo-speech`, with a `~/.local/bin` fallback. |
| `NEMO_SPEECH_MODEL` | ASR model ID or local GGUF path; defaults to `nvidia/nemotron-3.5-asr-streaming-0.6b`. |
| `NEMO_SPEECH_DIAR_MODEL` | Diarization model ID or local GGUF path; defaults to `nvidia/Nemotron-3-Diarization`. Up to eight speakers. |
| `NEMO_SPEECH_DEVICE` | `metal` (default on Apple Silicon) or `cpu`. |
| `HF_AUTH_TOKEN` | Hugging Face token required by pyannote diarization in whisper mode. |
| `PYANNOTE_MODEL` | pyannote diarization pipeline model. |

### Segmentation and Translation

| Setting | Purpose |
|---|---|
| `MIN_SEGMENT_SEC` | Segments shorter than this are skipped for TTS. |
| `MERGE_MAX_SEC`, `MERGE_MAX_CHARS`, `MERGE_GAP_SEC` | Initial segment merge limits. |
| `SPACY_MODEL` | spaCy model used for sentence splitting. |
| `SPACY_CHUNK_MAX_SEC`, `SPACY_CHUNK_MAX_CHARS`, `SPACY_CHUNK_GAP_SEC` | Limits for building spaCy input chunks. |
| `SPACY_UNIT_MAX_SENTENCES`, `SPACY_UNIT_MERGE_MAX_CHARS`, `SPACY_UNIT_MERGE_MAX_GAP_SEC` | Sentence-unit merge limits after spaCy splitting. |
| `PLAMO_TRANSLATE_SERVER_BIN` | `llama-server` executable name or path; defaults to `llama-server`, with `/opt/homebrew/bin/llama-server` as a fallback. |
| `PLAMO_TRANSLATE_N_GPU_LAYERS` | GPU-offloaded layers, default `-1` for all layers. |
| `PLAMO_TRANSLATE_N_CTX` | Combined input/output context length, default `8192`. |
| `PLAMO_TRANSLATE_RETRIES` | Translation attempts, default `3`. |
| `PLAMO_TRANSLATE_RETRY_BACKOFF_SEC` | Base retry delay in seconds, default `1.5`. |
| `PLAMO_TRANSLATE_REPEAT_PENALTY` | Repetition penalty, default `1.0`. |

### TTS Engines

| Setting | Purpose |
|---|---|
| `TTS_ENGINE` | `omnivoice`, `voxcpm2`, or `irodori`. Aliases `irodori-tts` and `irodori_tts` are accepted. |
| `OMNIVOICE_*` | OmniVoice model, dtype, sampling, duration, reference, and retry settings. |
| `VOXCPM2_*` | VoxCPM2 model, controllable cloning, duration, reference, and retry settings. |
| `IRODORI_TTS_BASE_URL` | Irodori-TTS-Server base URL. |
| `IRODORI_TTS_SERVER_HOST` | Server bind address, default `127.0.0.1`; non-loopback startup requires an API key. |
| `IRODORI_TTS_SERVER_PORT` | Server port, default `8088`. |
| `IRODORI_TTS_DIR` | Local server-fork checkout, default `./Irodori-TTS-Server-nonWatermark`. |
| `IRODORI_TTS_AUTO_START` | Start Irodori-TTS-Server automatically when it is not already healthy. |
| `IRODORI_TTS_START_COMMAND` | Optional custom server start command. |
| `IRODORI_TTS_API_KEY` | API key sent to Irodori-TTS-Server; required for non-loopback pipeline-owned startup and generated launchers. |
| `IRODORI_HF_CHECKPOINT` | Hugging Face checkpoint used by Irodori-TTS-Server, default `Aratako/Irodori-TTS-v4.1-Small-MF`. |
| `IRODORI_CODEC_REPO` | DACVAE codec used for Irodori reference latent generation and server decoding, default `Aratako/Semantic-DACVAE-Japanese-32dim`. |
| `IRODORI_MODEL_DEVICE` | Device used by the Irodori model, default `cpu`. Due to a PyTorch bug, `mps` may cause increased memory usage — be cautious of processing load. |
| `IRODORI_CODEC_DEVICE` | Device used by the Irodori codec, default `cpu`. Due to a PyTorch bug, `mps` may cause increased memory usage — be cautious of processing load. |
| `IRODORI_TTS_RESPONSE_FORMAT` | Audio response format, default `wav`. |
| `IRODORI_TTS_SPEED` | Speed value sent to the Irodori speech API. |
| `IRODORI_TTS_NUM_STEPS` | Irodori sampling steps, default `4` for MeanFlow. |
| `IRODORI_TTS_T_SCHEDULE_MODE` | RF-only sampling schedule, default `linear`; omitted for the MeanFlow checkpoint. |
| `IRODORI_TTS_SWAY_COEFF` | RF-only Sway coefficient, default `-1.0`; omitted for the MeanFlow checkpoint. |
| `IRODORI_REFERENCE_MAX_SEC` | Maximum combined Irodori reference length per speaker. Capped at the model limit of 120 seconds. |

## Engine Notes

### ASR

| Engine | Use When | Notes |
|---|---|---|
| `vibevoice` | You want multilingual or code-switched ASR with integrated speaker information. | Default mode. Uses the official Q8 GGUF and Q8 projector on Apple Silicon; skips pyannote. |
| `whisper` | You want whisper.cpp ASR with VAD. | Requires `scripts/setup_whisper.sh`; speaker IDs are assigned with pyannote.audio and require `HF_AUTH_TOKEN`. |
| `nemo-speech` | You want native NeMo transcription and integrated speaker tags. | Uses the installed CLI and explicit Nemotron ASR/diarization models. Supports up to eight speakers and skips pyannote. |

VibeVoice downloads the fixed official [`VibeVoice-ASR-Q8_0.gguf` and `mmproj-VibeVoice-ASR-Q8_0.gguf`](https://huggingface.co/ggml-org/VibeVoice-ASR-GGUF/tree/main) (about 8.94 GB combined) to project-root `models/VibeVoice-ASR-GGUF/`. The projector is required. Both files use one pinned model revision; the former `VIBEVOICE_MODEL` environment setting and MLX-specific chunk/memory options are removed. Existing MLX job directories remain intact and are not reused by the new profile.

Homebrew `llama.cpp` 1.1.0 (build 12774, commit `171527522`) passed fresh Q8/projector transcription and reference-clip inference on Apple Silicon. Blank `VIBEVOICE_SERVER_BIN` uses the installed server; set an explicit path such as `/opt/homebrew/bin/llama-server` to select a specific executable. PLaMo's executable setting remains independent.

The installed server is resolved through PATH/Homebrew. No project-local source build or dedicated VibeVoice setup script is needed. Verify fresh full-input and reference transcription when changing runtimes.

The pipeline sends a whole audio input with its real duration to `/v1/chat/completions`; native encoding handles resampling to 24 kHz and audio chunks without resetting speaker IDs. Structured timestamps and speaker IDs are validated, and truncated output fails instead of becoming a completed transcript. The private authenticated loopback server is stopped after main ASR, after reference extraction, and on failures, before translation/TTS begins.

To select NeMo, set `ASR_ENGINE=nemo-speech` in `.env`. The pipeline invokes `nemo-speech transcribe <audio.wav> --diarize --diar-model <model> --model <model> --device metal --json`, converts word times and speaker tags into dubbing segments, and uses NeMo without diarization for reference-clip text. `INPUT_LANG=auto` omits the language argument; a single language reported by the CLI is used before falling back to text-based language detection.

If NeMo is already installed, no installation is needed. Otherwise, follow the [official installation guide](https://github.com/NVIDIA/NeMo-Speech.cpp#installation). The CLI manages its model downloads/cache. Set `NEMO_SPEECH_BIN` to an absolute executable path if needed, or `NEMO_SPEECH_DEVICE=cpu` for CPU inference. The default [Nemotron diarizer](https://huggingface.co/nvidia/Nemotron-3-Diarization) has eight speaker slots; audio containing more speakers may reuse those slots.

### TTS

| Engine | Use When | Notes |
|---|---|---|
| `omnivoice` | You want the default process-internal cloned TTS path. | Uses speaker and per-segment reference audio plus reference text where available. |
| `voxcpm2` | You want VoxCPM2 Controllable Cloning behavior. | Passes per-segment `reference_wav_path` only; prompt audio/text is not sent to VoxCPM2. |
| `irodori` | You want Japanese cloned TTS through Irodori-TTS-Server. | Recommended here for English-to-Japanese jobs, only allowed with `OUTPUT_LANG=ja`, and reuses one cached reference latent per speaker for every utterance. |

### Irodori MeanFlow

Irodori uses [Aratako/Irodori-TTS-v4.1-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF) with four MeanFlow steps for both original-voice cloning and initial voice design. To migrate an existing installation, update the server inference library as described in [Installation](#installation), then edit these entries in your existing `.env`:

```dotenv
TTS_ENGINE=irodori
IRODORI_TTS_DIR=./Irodori-TTS-Server-nonWatermark
OUTPUT_LANG=ja
IRODORI_HF_CHECKPOINT=Aratako/Irodori-TTS-v4.1-Small-MF
IRODORI_TTS_NUM_STEPS=4
```

Existing `.env` values override the new defaults; keeping `IRODORI_TTS_NUM_STEPS=8` still requests eight steps. MeanFlow requests omit `IRODORI_TTS_T_SCHEDULE_MODE`, `IRODORI_TTS_SWAY_COEFF`, and CFG overrides. The Sway settings remain available for explicitly selected RF checkpoints. See the [official MeanFlow guide](https://github.com/Aratako/Irodori-TTS/blob/main/docs/meanflow.md) for the sampler's supported controls.

From the project root, regenerate the helper script after changing `.env`:

```bash
uv run --no-sync xlanguage-dubbing --generate-script
```

Stop any manually managed old server before the next pipeline run. With the default `IRODORI_TTS_AUTO_START=true`, the pipeline starts the configured server when needed. To start it manually, run `./start_servers.sh` from the project root in another terminal. The pipeline rejects a server reporting another checkpoint; it does not stop externally managed servers. Generated launch scripts set the model and step default and clear the server-local `IRODORI_CHECKPOINT` override.

Before cloning, a short-lived process in the server environment loads only the DACVAE codec. It encodes each selected short utterance separately as 48 kHz mono FP32 with deterministic encoding and `normalize_db=-16.0`, concatenates the latents in chronological order, and caps the combined reference at 120 seconds. One validated `.pt` tensor per speaker is atomically cached under `speaker_refs/`. Source audio, selected ranges, codec settings, checkpoint, and server dependency-lock changes invalidate these caches.

Every cloned utterance sends the speaker's same cached path as `irodori.ref_latent`, without `ref_wav`, Caption, Style Prompt, or fixed `seconds`; the server predicts duration. Optional voice design uses Caption only for its initial reference generation. Generated voices and render caches are isolated by effective model/sampling settings; inactive MeanFlow Sway settings do not trigger regeneration. See [Resume and Outputs](#resume-and-outputs) for the new paths.

### Voice design before cloning

Set `ENABLE_VOICE_DESIGN=true` in `.env` to generate a voice in the target language for each detected speaker, then reuse that speaker's voice for every translated line. Four speakers produce four separate reference samples. This mode aims to reduce source-language accents in cross-language cloning; pronunciation quality still depends on the TTS model. The default remains original-voice cloning.

```dotenv
ENABLE_VOICE_DESIGN=true
OUTPUT_LANG=ja
TTS_ENGINE=voxcpm2
VOICE_DESIGN_SEED=42
AGE_GENDER_MODEL_DIR=./models/age-gender
```

Age/gender estimation downloads the [official audEERING 24-layer model](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender) directly from Hugging Face into the project-root `models/age-gender/hf24/` directory (about 1.27 GB, configurable via `AGE_GENDER_MODEL_DIR`). All of `models/` is excluded from Git. Relative model paths resolve against the project root, even when the working directory is temporary. Generated voice-clone references and latents stay in `temp/`. It uses the project's existing Torch/Transformers packages, a pinned model revision, safetensors weights, and CPU inference. No Zenodo download or third-party mirror is used. The estimator chooses male/female and young adult/middle-aged. Unknown, low-confidence, child, unavailable-model, and invalid-audio results use an adult male voice. For a manually supplied compatible `model.onnx` directory, install audonnx with `uv sync --extra voice-design --inexact`; existing local six-layer caches are also supported. The audEERING model is licensed **CC BY-NC-SA 4.0**; commercial use requires the provider's commercial license.

VoxCPM2 uses a voice-description prefix, and Irodori uses Caption only to generate the initial reference. OmniVoice selects supported gender/age attributes with moderate pitch. Japanese and English are supported with VoxCPM2/OmniVoice; Irodori v4.1 Small MF remains Japanese-only. Each sample reads the fixed weather/station/blue-roof passage in the target language. Subsequent cloning uses only the generated reference audio or its cached Irodori latent; model weights are not fine-tuned.

Designed voices are saved under the translation namespace's `input_<20-character-hash>/voice_design/<engine>_<language>_<settings>/speaker_refs/` directory. Source text recognition and translation are isolated there too. Outputs include a `_voice_design_...` marker, so completed original-voice outputs do not prevent this mode from running. Valid voices persist across restarts, including fallback male voices after estimator installation; change `VOICE_DESIGN_SEED` to create a new voice set. Corrupt references are rebuilt individually, and rendering uses reference fingerprints to avoid mixing previous voices. For Irodori, only a server started by this pipeline is stopped before the short-lived codec worker; externally managed servers remain under their owner's control.

### Translation

Every language pair uses `plamo-3-translate-8b-Q4_K_M.gguf` from the [official GGUF repository](https://huggingface.co/pfnet/plamo-3-translate-8b-GGUF). The repository and filename are fixed. On first use, the 5.28 GB model downloads into the project-root `models/plamo-3-translate-8b-GGUF/` directory. Translation lazily starts a pipeline-owned `llama-server` on a random localhost port and sends PFML3 prompts to `/v1/completions` through Python's standard library. The pipeline stops that process before TTS and when processing fails.

Source and target languages must belong to the following 53 supported codes. `INPUT_LANG=auto` is accepted, but an unsupported detected language raises an error. TTS engine and voice-design language restrictions also apply.

```text
ja en zh-hans zh-hant ko ar az be bg bn ca ceb de es et eu fa fr gu he
hi hr hu hy id it jv ka kk km lt lv ml mr ms my ne nl pa pl ru si sk sl
sr sw ta te th tl ur uz vi
```

Chinese distinguishes Simplified `zh-hans` from Traditional `zh-hant`. `zh` and `zh-cn` map to Simplified; `zh-tw`, `zh-hk`, and `zh-mo` map to Traditional. Other regional codes normalize to their base language.

## Resume and Outputs

Final videos are written next to the source. The default `OUTPUT_SUFFIX` is `_xlDub.mp4`. Every mode includes the translation namespace `plamo3_<target-language>_<12-character-hash>` and a 16-character identity for the source, active analysis, synthesis, and effective mix/output settings.

| Mode | Final filename |
|---|---|
| OmniVoice/VoxCPM2 original voice | `<source-stem>_<translation-namespace>_<16-character-identity><OUTPUT_SUFFIX>` |
| Irodori original voice | `<source-stem>_<translation-namespace>_<16-character-identity>_irodori_<settings-hash><OUTPUT_SUFFIX>` |
| Voice design | `<source-stem>_<translation-namespace>_<16-character-identity>_voice_design_<engine>_<language>_<settings-hash><OUTPUT_SUFFIX>` |

Temporary directory bases remain separated by audio source:

- `temp/<video>` with Demucs enabled.
- `temp/<video>_rawaudio` with Demucs disabled.

NeMo adds `nemo-speech/` under that base. Every ASR mode then adds `<translation-namespace>/input_<20-character-hash>/`; voice design adds another `voice_design/<engine>_<language>_<settings-hash>/` beneath it. The input hash binds the resolved source path, content, file metadata, and active ASR/segmentation/separation settings, keeping changed or same-named inputs separate. Previous work directories and outputs remain intact.

The resulting work directory holds `progress.json`, `segments_src.json`, `segments_translated.json`, `subtitles_src.srt`, and `speaker_refs/`. NeMo also saves its validated CLI output as `nemo_speech.json` there. Translation saves atomic, source-bound per-segment checkpoints in `segments_translated.records/` and writes the aggregate JSON on completion.

Every TTS engine, in both original-voice and voice-design modes, stores `seg_audio/`, per-utterance `tts_records/`, and aggregate `tts_meta.json` under `render/<fingerprint>/`. Render fingerprints include translated lines and timing, effective synthesis settings, and selected reference audio/latent contents or reference text as applicable. Irodori settings also include the server's `uv.lock` hash. Retimed tracks live under that render directory's `retime/<parts-cadence-and-height-fingerprint>/`, so changed individual speech durations or output height select a new render even when the total duration is unchanged.

The translation namespace includes the model, prompt protocol, configured source language, target language, context length, and repetition penalty. Earlier translation-model checkpoints and final videos are not reused; the new work directory starts from ASR. Changing these translation settings selects another directory and output name. Translation resume also compares source text, timing, speakers, and languages.

Resume validates source and cache identities instead of trusting file existence alone. Demucs validates both cached stems and regenerates invalid stems when resuming separation. A completed MP4 is skipped only with a matching completion manifest: `example.mp4` uses `example.complete.json`. The manifest checks the input, effective settings, output signature, and retained references; intentional `KEEP_TEMP=false` cleanup still allows completed-output skips. Folder scans exclude generated outputs from future dubbing inputs.

When source audio outlasts the video stream, retiming holds the final valid video frame through the remaining timeline. Media is staged and validated before atomic publication. Missing, failed, or corrupt required TTS prevents completed-video publication; valid sibling utterances remain reusable on retry. To force a full rerun for one configuration while preserving earlier results, move its work directory, final video, and completion manifest outside the input and work trees before rerunning. Moving only the final video and manifest rebuilds the mux while retaining validated speech and retimed caches.

### Cache and failure behavior

Translation validation rejects output longer than `max(300, source characters * 4)` after trimming leading/trailing whitespace; output exactly at the limit is accepted. Natural word/phrase repetitions are allowed in both input and output. Empty results, legacy error placeholders, and generations stopped at the token limit remain unresolved.

Translation failures are stored separately from cached target text. Unresolved segments speak `翻訳未完了` (translation incomplete), and the video is completed. The CLI reports `翻訳未完了あり` with segment numbers and exits successfully if media generation succeeds. Rerunning retries unresolved lines while retaining successful translations; completion manifests record unresolved numbers so these videos are not skipped. Their temporary data is retained even with `KEEP_TEMP=false` to support retry. Required TTS failures still prevent publication. Original-voice Irodori references use separately encoded clips of at most ten seconds, concatenated in order within the 120-second total limit.

Changing final gains reuses generated speech and retimed tracks. Changing `OUTPUT_SIZE` reuses speech and selects a new video render; final filenames continue to distinguish effective synthesis, resolution and gains. The corrected merge/translation completion contracts use new analysis/completion identities, so the first run after this update does not reuse old analysis or completed-output claims. Existing files remain intact.

The project requires Hugging Face Hub >=2.5.0 and ty >=1.0.0,<2 for development. Transformers remains pinned at 5.23.0 until CPU/MPS model inference compatibility with newer releases is verified.

## Troubleshooting

### `demucs` is missing

Run:

```bash
uv sync
```

If the environment was created before Demucs was added to the project dependencies, resyncing refreshes it.

### spaCy cannot find `en_core_web_sm`

The pipeline initializes spaCy before preflight checks. Install the configured model:

```bash
uv run python -m spacy download en_core_web_sm
```

If you change `SPACY_MODEL` in `.env`, install that model instead.

### whisper.cpp files are missing

Run:

```bash
./scripts/setup_whisper.sh
```

Then confirm `WHISPER_CPP_DIR=./whisper.cpp` in `.env`.

### pyannote reports that `HF_AUTH_TOKEN` is unset

Set `HF_AUTH_TOKEN` in `.env` before using `ASR_ENGINE=whisper`. VibeVoice and NeMo modes do not use the pyannote diarization pass.

### Irodori-TTS-Server exits during startup

From the project root, install the pinned server fork and its locked CPU environment:

```bash
bash scripts/setup_irodori.sh
```

Pass your custom server path as the first argument if `IRODORI_TTS_DIR` differs from the default (see [Installation](#installation)). Then use the [generated startup script](#irodori-meanflow) so the server receives the pipeline's checkpoint, step count, and device settings. Running the server module directly without these exports uses the server's own defaults.

If startup still fails, inspect:

```text
/private/tmp/xlanguage_dubbing_irodori_tts.log
```

### Output already exists

An existing target is skipped only when its completion manifest matches; see [Resume and Outputs](#resume-and-outputs). To regenerate the final mux while preserving the old result, move the exact final video and its `.complete.json` manifest outside `VIDEO_FOLDER`, then rerun. Validated speech and retimed tracks are still reused. A missing or mismatched manifest triggers validation and rebuilding as needed.

## Development

Install the project development tools (Ruff and ty), preserving the existing runtime environment, then run quick lint and type checks:

```bash
uv sync --only-group dev --inexact
uv run --no-sync ruff check src tests scripts
uv run --no-sync ty check
```

Run a syntax check for the package:

```bash
uv run python -m compileall src
```

Run the repository unit tests:

```bash
uv run python -m unittest discover -s tests -v
```

For end-to-end functional verification, run `uv run xlanguage-dubbing` on a short video sample after changing pipeline, ASR, translation, TTS, or FFmpeg behavior.

To verify the supported ASR, audio-source, and TTS configuration matrix against the fixed sample video at `input_videos/test.mp4`, run:

```bash
./scripts/run_config_matrix.py --clean
```

The matrix runner fixes `INPUT_LANG=en` and `OUTPUT_LANG=ja`, runs all 18 combinations of `ASR_ENGINE`, `ENABLE_AUDIO_SEPARATION`, and `TTS_ENGINE`, and writes per-case logs plus `summary.json` under `temp/config_matrix/`. To inspect the planned combinations without launching the full media pipeline, run:

```bash
./scripts/run_config_matrix.py --dry-run
```

## License

MIT License. See [LICENSE](LICENSE).

External models, model weights, and third-party tools keep their own licenses and usage terms.
