# Review fixes — 2026-12-02

Current: Complete
Next: None

- [x] Translation failures: persist failure state separately, retry unresolved segments, block TTS/completion.
- [x] Segment merging: preserve maximum end in all three merge paths.
- [x] Short video streams: hold the final valid frame through longer audio timelines.
- [x] Demucs resume: validate and regenerate corrupt stems through the shared separation function.
- [x] Repetition detection: detect unspaced consecutive phrases with false-positive guards.
- [x] Cache efficiency: separate synthesis, video rendering and final mix identities; preserve final-name isolation.
- [x] Original-voice Irodori: encode bounded short clips separately, concatenate latents in order, preserve pins.
- [x] Hugging Face Hub: update to 2.5.0 and verify model retrieval/cache reuse.
- [x] ty: update to 1.0.0 and pass project type checking.
- [x] Transformers: preserve 5.23.0 pending CPU/MPS inference compatibility validation.
- [x] VibeVoice: inspect Homebrew 1.1.0 and run fresh Q8/projector and reference smoke checks before switching.
- [x] Verification: complete regression suite, Ruff, ty and documentation review.
- [x] Documentation: update CHANGELOG.md, NOTES.md and durable AGENTS.md guidance from verified results.

## Verification boundaries

Run targeted regressions during implementation, then `python -m unittest discover -s tests`,
`uv run --no-sync ruff check src tests scripts`, and `uv run --no-sync ty check`.
Use a writable UV cache when the default cache is sandbox restricted. Bound automated
checks to 10 minutes (native VibeVoice inference: 15 minutes per fresh input).
Stop after sufficient checks pass; investigate new failures before rerunning.
Keep prior outputs, model files, pinned Irodori runtime and FFmpeg 9 intact.
No commits, pushes or merges. The user subsequently authorized retirement of the unused temporary VibeVoice build/helper.

## Verified dependency/runtime evidence

- Hub 2.5.0 retrieved the official pinned VibeVoice Q8/projector and reused both offline.
- Installed ty is 1.0.0; Transformers remains 5.23.0 and is pinned while inference compatibility is unverified.
- Homebrew llama-server is 1.1.0/build 12774/commit 171527522 (Darwin arm64).
  Fresh 12-second ASR and 6-second reference inference passed on Metal; the owned
  servers exited. `.env` now explicitly selects `/opt/homebrew/bin/llama-server`.
  The temporary build/helper were subsequently removed as authorized; all model/job files remain available.
- Official release references: [Hub](https://github.com/huggingface/huggingface_hub/releases/tag/v2.5.0),
  [ty](https://github.com/astral-sh/ty/releases/tag/1.0.0),
  [Transformers](https://github.com/huggingface/transformers/releases/tag/v5.25.0),
  [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0).

## Final verification

- 157 regression tests passed (`all_tests_final.log`), including real FFmpeg media,
  translation retry/publication guards, corrupt Demucs recovery and presentation cache reuse.
- Project-wide Ruff and ty 1.0.0 passed; `uv pip check` found no incompatibilities.
- Documentation diff/whitespace and changed local references were reviewed.
- No Transformers 5.25.0 or all-engine full-model inference compatibility claim is made.
- The analysis/completion schema change intentionally starts fresh analysis on first use;
  all earlier job directories and outputs remain intact.

## Temporary runtime retirement

- [x] Deleted the unused 382 MB project-local llama.cpp source/build and its setup helper.
- [x] Removed legacy runtime selection and updated error remedies, configuration comments and both READMEs.
- [x] Verified 22 VibeVoice tests, project-wide Ruff/ty, actual installed-server selection/execution and preservation of both Q8 model files.
- [x] Updated CHANGELOG.md, NOTES.md and AGENTS.md; reviewed deletion scope and whitespace.
- [x] Inspected `git clean -ndX`; retained required models, environment, lockfile and job caches instead of purging every ignored file.
