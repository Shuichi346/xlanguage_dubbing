# Changelog

## 2026-12-03

### Fixed

- Accepted natural translated emphasis such as repeated `何年も` and `やめて` instead of classifying it as a translation loop.
- Restored native Irodori audio decoding and saving with FFmpeg 9.1 by migrating its old Python 3.10 / PyTorch 2.10 / TorchCodec 0.10 environment to the updated fork's supported stack.
- Unset an unconfigured Irodori API key in automatic and generated manual launchers instead of passing an empty key that caused HTTP 401 responses.

### Changed

- Replaced repetition-based translation validation with a character-count limit: rejected outputs strictly longer than `max(300, source characters * 4)`, while retaining token-limit failures and retryable spoken notices.
- Completed videos with unresolved translations by speaking `翻訳未完了` for those segments and reporting `翻訳未完了あり` with segment numbers at exit, instead of failing the job. Kept failed translations retryable, marked completion manifests with unresolved numbers, and retained their temporary data even with `KEEP_TEMP=false`.
- Updated the Irodori server pin to `6c487462a97577af9b079c2ff80405987a67b68a`, whose committed lock selects inference `968a3c705dbba68d7d16aa73826e3eea666aa716`, Python 3.13, PyTorch 2.15.0, TorchAudio 2.11.1 and TorchCodec 1.0.0 on macOS without dependency overrides.
- Updated main TorchCodec to 1.0.0 while retaining PyTorch 2.15.0, TorchAudio 2.11.1 and FFmpeg 9.1.
- Preserved incompatible Irodori virtual environments before creating the Python 3.13 environment, and retained existing model files, job caches and the previous official-server checkout.

### Removed

- Removed input/output consecutive-word and phrase repetition detectors and the unused `INPUT_REPEAT_THRESHOLD` / `OUTPUT_REPEAT_THRESHOLD` settings from project configuration and environment templates.

## 2026-12-02

### Fixed

- Stored translation failures separately from speech text, preserved successful translations on retry, and blocked TTS/completed publication while any required translation remained unresolved.
- Detected unspaced Japanese phrase loops while retaining ordinary short reduplication.
- Preserved the maximum endpoint in all three segment merge paths and used the complete merged duration for eligibility checks.
- Held the final decoded video frame when source audio outlasted its video stream, retaining FFmpeg 9 and cumulative frame budgets.
- Routed Demucs resumption through validated stem reuse and regeneration.

### Changed

- Separated synthesis cache identities from output resolution and final gains; resolution changes selected a new video render and gain changes reused synthesis and retimed tracks while final names remained isolated.
- Split original-voice Irodori references into clips of at most ten seconds, encoded each separately and concatenated ordered latents within the 120-second cap, without changing the pinned server/inference runtime.
- Updated Hugging Face Hub to 2.5.0 and ty to 1.0.0, refreshed the local lock, and pinned Transformers at 5.23.0 pending CPU/MPS model compatibility checks.
- Switched the active VibeVoice runtime to Homebrew llama-server 1.1.0 after fresh Q8/projector ASR and reference transcription succeeded; preserved existing models/caches.
- Versioned analysis and completion identities to avoid trusting earlier shortened segment timelines or outputs published with unresolved translations.

### Removed

- Removed the unused project-local VibeVoice llama.cpp source/build (about 382 MB), its setup script, and legacy runtime selection; blank settings now use the installed PATH/Homebrew server.

## 2026-11-21

### Fixed

- Preserved contained, partially overlapping, and simultaneous utterances during retiming, sequencing speech without replaying overlapping source footage.
- Corrected cumulative video-frame and background-audio sample drift, and validated joined track lengths before final muxing.
- Prevented changed or same-named inputs, ASR settings, TTS engines, and synthesis settings from reusing unrelated extraction, reference, rendering, or completed-output caches.
- Kept failed TTS utterances retryable and prevented incomplete dubbed videos from being published as completed outputs.
- Published extracted audio, separated stems, generated speech, retimed media, and final videos atomically after validation; repaired corrupt caches on resume.
- Matched clipped OmniVoice reference audio with its actual transcript and applied VoxCPM2-specific reference duration settings.
- Required authentication for non-loopback Irodori startup, forwarded the API key consistently to generated launchers, and released pipeline-owned servers after synthesis or failures.

### Added

- Added source/content identities, completed-video manifests, input-bound translation records, and the implementation/verification checklist in `PLANS.md`.
- Added a temporary, pinned official llama.cpp build helper for VibeVoice and an explicit runtime override for future migration to a compatible Homebrew release.

### Changed

- Unified every supported translation pair on the official `pfnet/plamo-3-translate-8b-GGUF` / `plamo-3-translate-8b-Q4_K_M.gguf` model with PFML3 prompts and greedy local inference through an automatically managed `llama-server`.
- Stored the translation model under project-root `models/plamo-3-translate-8b-GGUF/` and added `PLAMO_TRANSLATE_SERVER_BIN` for the native executable.
- Restricted source and target languages to PLaMo's 53 supported languages, preserving Simplified and Traditional Chinese separately and rejecting unsupported detected segment languages.
- Isolated job checkpoints and final output names by translation settings, and validated source segment contents before resuming translations.
- Kept FFmpeg 9 and installed compatible native PyTorch 2.15.0, TorchAudio 2.11.1, TorchCodec 0.17.0, and Demucs 4.1.0; updated NumPy, pyannote.audio, Accelerate, and Ruff. Pinned MLX Audio to 0.6.5 because newer releases conflict with VoxCPM2's `datasets`/`fsspec` requirements.
- Replaced repeated full translation/TTS checkpoint rewrites with per-utterance records and final snapshots, and indexed speaker intervals instead of scanning every interval for every ASR segment.
- Defaulted Irodori to localhost and restricted credential-bearing generated launchers to owner-only access. Folder scans excluded generated outputs from subsequent dubbing jobs.
- Replaced MLX VibeVoice-ASR with the official `VibeVoice-ASR-Q8_0.gguf` and matching Q8 audio projector, using an owned native localhost server for full-input and reference transcription. Validated native timestamps/speaker keys and rejected incomplete generations before publishing transcripts.

### Removed

- Removed CAT-Translate and TranslateGemma implementations, language-pair routing, and environment settings without compatibility aliases.
- Removed the `llama-cpp-python` dependency in favor of the official native `llama.cpp` runtime with PLaMo tokenizer support.
- Removed unused reference transcription from VoxCPM2's reference-only cloning path.
- Removed MLX Audio, MLX, MLX LM, their unused audio dependencies, and MLX-only encoder chunking, memory controls, and preprocessing code.

## 2026-10-23

### Fixed

- Prevented original-voice Irodori jobs from reusing older model audio, retimed tracks, or final videos by separating render caches and output filenames with synthesis-setting fingerprints.
- Rejected an already running Irodori server reporting a different checkpoint and prevented server-local checkpoint overrides during pipeline-managed startup.

### Added

- Added `scripts/setup_irodori.sh` to install the pinned nonWatermark server fork and its locked inference dependency, while preserving existing official-server checkouts and local edits.

### Changed

- Switched both the server and inference library to the user's nonWatermark forks, removing SilentCipher loading and embedding from newly generated speech while preserving MF and latent-based cloning. Pinned the server to `ee9fd035cb65223927eb4058d89cb76708756732` and consumed its locked inference commit `0e984c21294ab699476c4b78e2f117b07a485163`.
- Changed the active and default `IRODORI_TTS_DIR` to `./Irodori-TTS-Server-nonWatermark`, created its separate environment, and regenerated the startup script for that checkout.
- Migrated the default Irodori checkpoint to `Aratako/Irodori-TTS-v4.1-Small-MF` with four MeanFlow steps for both voice design and latent-based cloning, and omitted RF-only Sway/CFG request controls for that checkpoint.
- Updated the local server's inference library for MeanFlow support, regenerated the launch script, and documented the dependency upgrade for existing installations. Explicit RF checkpoints retained their configurable sampling controls.

## 2026-10-21

### Added

- Added opt-in `ENABLE_VOICE_DESIGN` for Japanese/English target-language speaker voices with VoxCPM2 and OmniVoice, and Japanese voice design with Irodori-TTS-v4-Small. Each speaker read the fixed reference passage once, and subsequent lines reused the generated voice.
- Added audEERING age/gender estimation, bounded CPU inference, an adult-male uncertainty fallback, and configurable `VOICE_DESIGN_SEED` / `AGE_GENDER_MODEL_DIR` settings.
- Added atomically published speaker references, per-speaker cache validation and recovery, reusable OmniVoice clone prompts, and generated Irodori latent caches through the codec-only worker.
- Added separate voice-design output names and engine/language/settings/render namespaces so original voices and prior generated voices did not mix on resume.

### Fixed

- Replaced the unavailable Zenodo model-download path with the official pinned Hugging Face 24-layer safetensors checkpoint, preserving both prediction heads and compatible local ONNX exports.

### Changed

- Kept persistent age/gender models under the project-root `models/` directory, independently of the working directory, and excluded the entire directory from Git. Generated voice-clone references remained under `temp/`.

## DATE UNKNOWN

### Fixed

- Corrected the TorchCodec audio loader to use `get_all_samples()` instead of the nonexistent `decode()` method, preserving existing fallback loaders.
- Rejected malformed Irodori worker manifests with a pipeline error before subprocess launch.
- Fixed final audio concatenation failing on mixed silence/TTS FLAC block sizes by decoding each chunk independently with bounded memory. Incomplete joined tracks are rebuilt on resume, and replacements are published atomically.
- Fixed CAT-Translate-7b GGUF inference adding a duplicate BOS token, which could reduce translation quality and cause wrong-language or prompt-contaminated output.
- Stored VoxCPM2 reference metadata and segment clips under `voxcpm2_*` names instead of `omnivoice_*` names.

### Added

- Added `ASR_ENGINE=nemo-speech` for joint NeMo-Speech.cpp transcription and speaker diarization with Nemotron 3.5 ASR and Nemotron 3 Diarization, supporting up to eight speakers.
- Added configurable NeMo CLI/model/device settings, NeMo reference-clip transcription, isolated NeMo checkpoints within each audio mode, and six NeMo cases in the 18-case configuration matrix.
- Added Ruff and ty as project development dependencies with documented quick lint/type checks.
- Added optional Demucs voice/background separation before ASR and TTS reference extraction.
- Added `ENABLE_AUDIO_SEPARATION`, `DEMUCS_MODEL`, and `DEMUCS_DEVICE` environment settings; disabled mode keeps the previous raw-audio workflow.
- Added `TTS_ENGINE=irodori` for Japanese Irodori-TTS-v4-Small voice cloning through Irodori-TTS-Server.
- Added `IRODORI_MODEL_DEVICE` and `IRODORI_CODEC_DEVICE` settings, both defaulting to `cpu`.
- Added `IRODORI_CODEC_REPO` so reference precomputation and server decoding use the same DACVAE codec.
- Added Irodori Sway Sampling settings: `IRODORI_TTS_NUM_STEPS`, `IRODORI_TTS_T_SCHEDULE_MODE`, and `IRODORI_TTS_SWAY_COEFF`.
- Added `IRODORI_REFERENCE_MAX_SEC` for Irodori long-reference construction.
- Added `scripts/run_config_matrix.py` for developer verification across all supported `ASR_ENGINE`, `ENABLE_AUDIO_SEPARATION`, and `TTS_ENGINE` combinations on `input_videos/test.mp4`.

### Changed

- Updated the default Irodori checkpoint to `Aratako/Irodori-TTS-v4-Small` and preserved the `8`-step Sway Sampling profile.
- Changed Irodori cloning to encode each selected short utterance in a short-lived server-environment process, concatenate up to 120 seconds of latents, and atomically cache one validated `.pt` tensor per speaker.
- Changed the default Demucs model from `htdemucs_ft` to faster `htdemucs`.
- Changed `TTS_ENGINE=voxcpm2` synthesis from Ultimate Cloning to Controllable Cloning by using per-segment `reference_wav_path` without prompt audio/text.
- Separated background audio is now mixed at full volume; `ORIGINAL_VOLUME` only attenuates raw original audio when separation is disabled.
- Replaced supported `TTS_ENGINE=kokoro-fastapi` selection with `TTS_ENGINE=irodori`.
- Irodori mode now reuses the speaker-level cache via `irodori.ref_latent`, eliminating repeated DACVAE encoding in each API request. It never combines `ref_latent` with `ref_wav`; Sway Sampling remains enabled while caption/style prompt and fixed `seconds` stay omitted.

## [9.0.2] - 2026-04-16

### Fixed

- Fixed all OmniVoice TTS segments failing with `'numpy.ndarray' object has no attribute 'detach'`.
  - `model.generate()` returned `list[np.ndarray]`, while the old code assumed `torch.Tensor` and called `.detach().cpu().float().numpy()`.
  - Added a type-safe `_to_numpy()` helper for `torch.Tensor`, `np.ndarray`, and other inputs.
  - Replaced `torch.cat` with `np.concatenate` when joining waveforms.
  - Read the sample rate dynamically from the model's `sampling_rate` attribute.

## [9.0.1] - 2026-04-14

### Fixed

- Fixed all VoxCPM2 TTS segments failing.
  - VoxCPM v2.0.0's constructor did not accept `device`, causing `VoxCPM.__init__() got an unexpected keyword argument 'device'`.
  - Raised the minimum version to `voxcpm>=2.0.2`, which added `device` support.
  - Added a fallback for compatibility with older versions.
- Read the sample rate dynamically from the model object.
- Standardized the Python requirement on `>=3.13`.
  - `audioop-lts>=0.2.1` required Python 3.13 or later; Python 3.12 still included the standard-library `audioop`.
  - Added the required `audioop-lts` dependency for pydub's internal `audioop` use on Python 3.13.

### Changed

- Updated the version from 9.0.0 to 9.0.1.

## [9.0.0] - 2026-04-14

### Added

- Added the VoxCPM2 TTS engine with a 2B model, 30-language support, and native 48 kHz output.
  - Used Ultimate Cloning with reference audio and text.
  - Supported MPS and CPU on Apple Silicon Macs.
- Added `TTS_ENGINE` to select `omnivoice` or `voxcpm2`.
- Added `src/xlanguage_dubbing/voxcpm2_tts.py`.
- Added VoxCPM2 settings to `.env.example` and `config.py`.

### Changed

- Extended `pipeline.py` to switch TTS engines.
- Added TTS engine display to `cli.py`.
- Added `voxcpm` to the dependencies in `pyproject.toml`.
- Updated the version from 8.0.0 to 9.0.0.

## [8.0.0] - 2026-04-09

### Added

- Added multilingual audio dubbing.
  - Added `INPUT_LANG`, defaulting to `auto`, for ASR language detection.
  - Added `OUTPUT_LANG` to select the output language explicitly.
  - Added the `detected_lang` field to each segment.
- Added the TranslateGemma-12b-it GGUF translation engine with 55-language support.
  - Selected it automatically for language pairs other than Japanese-English or English-Japanese.
  - Retained CAT-Translate for Japanese-English and English-Japanese translation.
- Added `src/xlanguage_dubbing/lang_utils.py` for language detection and language-code conversion.
- Added `src/xlanguage_dubbing/translation/translategemma.py`.

### Changed

- Renamed the project from `ja-dubbing` to `xlanguage-dubbing`.
  - Renamed the package from `ja_dubbing` to `xlanguage_dubbing`.
  - Renamed the CLI command from `ja-dubbing` to `xlanguage-dubbing`.
  - Changed the output suffix from `_jaDub.mp4` to `_xlDub.mp4`.
- Changed the default ASR engine from `whisper` to `vibevoice` for code-switching and multilingual audio.
- Generalized volume settings: `ENGLISH_VOLUME` became `ORIGINAL_VOLUME`, and `JAPANESE_VOLUME` became `DUBBED_VOLUME`.
- Linked whisper.cpp's language setting to `INPUT_LANG`, including `auto` support.
- Added `detected_lang` to segment JSON.
- Updated the version from 7.0.0 to 8.0.0.

## [7.0.0] - 2026-04-09

### Changed

- Consolidated TTS on OmniVoice.
- Updated the version from 6.0.0 to 7.0.0.

### Removed

- Removed Kokoro TTS support completely.

## DATE UNKNOWN

Version: 6.0.0.

### Added

- Added dual OmniVoice and Kokoro TTS engines.
- Added local translation with CAT-Translate-7b.
- Added VibeVoice-ASR support.
