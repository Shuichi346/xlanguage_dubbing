#!/usr/bin/env python3
"""
話者別リファレンス音声の抽出・キャッシュ管理。
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import TypedDict

from xlanguage_dubbing.audio.ffmpeg import extract_audio_segment
from xlanguage_dubbing.config import (
    IRODORI_CODEC_DEVICE,
    IRODORI_CODEC_REPO,
    IRODORI_HF_CHECKPOINT,
    IRODORI_REFERENCE_MAX_SEC,
    IRODORI_TTS_DIR,
    MIN_SEGMENT_SEC,
    OMNIVOICE_REFERENCE_MAX_SEC,
    OMNIVOICE_REFERENCE_MIN_SEC,
    OMNIVOICE_REFERENCE_TARGET_SEC,
    TTS_ENGINE,
    VOXCPM2_REFERENCE_MAX_SEC,
    VOXCPM2_REFERENCE_MIN_SEC,
    VOXCPM2_REFERENCE_TARGET_SEC,
)
from xlanguage_dubbing.core.models import DiarizationSegment, Segment
from xlanguage_dubbing.lang_utils import speech_lang_code
from xlanguage_dubbing.utils import (
    PipelineError,
    atomic_write_json,
    ensure_dir,
    load_json_if_exists,
    normalize_spaces,
    print_step,
    resolve_executable,
)

_IRODORI_CACHE_SCHEMA_VERSION = 2
_IRODORI_SAMPLE_RATE = 48000
_IRODORI_CHANNELS = 1
_IRODORI_PRECISION = "fp32"
_IRODORI_LATENT_DIM = 32
_IRODORI_NORMALIZE_DB = -16.0
_IRODORI_DETERMINISTIC_ENCODE = True
_REFERENCE_SCHEMA_VERSION = 2


class _PendingIrodoriReference(TypedDict):
    speaker_id: str
    cache_key: str
    ranges: list[tuple[float, float]]
    latent_path: Path
    duration_sec: float
    fingerprint: str
    fingerprint_payload: dict[str, object]


class SpeakerReferenceCache:
    """話者ごとのリファレンス音声をキャッシュ管理する。"""

    def __init__(self, cache_dir: Path, tts_engine: str | None = None) -> None:
        self._cache_dir = cache_dir
        self._tts_engine = _normalize_reference_engine(tts_engine or TTS_ENGINE)
        self._omnivoice_refs: dict[str, Path] = {}
        self._omnivoice_prompt_texts: dict[str, str] = {}
        self._omnivoice_segment_refs: dict[int, Path] = {}
        self._omnivoice_segment_prompt_texts: dict[int, str] = {}
        self._irodori_speaker_ref_latents: dict[str, Path] = {}
        self._irodori_speaker_ref_durations: dict[str, float] = {}
        self._uses_designed_voices = False
        ensure_dir(cache_dir)

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    @property
    def segment_reference_dir(self) -> Path:
        return self._cache_dir / f"{self._tts_engine}_segment_refs"

    @property
    def uses_designed_voices(self) -> bool:
        return self._uses_designed_voices

    def get_omnivoice_reference_path(self, speaker_id: str) -> Path | None:
        path = self._omnivoice_refs.get(speaker_id)
        if path and path.exists():
            return path.resolve()
        return None

    def get_omnivoice_prompt_text(self, speaker_id: str) -> str:
        return self._omnivoice_prompt_texts.get(speaker_id, "")

    def get_omnivoice_segment_reference_path(self, segno: int) -> Path | None:
        path = self._omnivoice_segment_refs.get(segno)
        if path and path.exists():
            return path.resolve()
        return None

    def get_omnivoice_segment_prompt_text(self, segno: int) -> str:
        return self._omnivoice_segment_prompt_texts.get(segno, "")

    def get_irodori_speaker_reference_latent_path(
        self,
        speaker_id: str,
    ) -> Path | None:
        path = self._irodori_speaker_ref_latents.get(speaker_id)
        if path and path.exists():
            return path.resolve()
        return None

    def get_irodori_speaker_reference_duration(self, speaker_id: str) -> float:
        return self._irodori_speaker_ref_durations.get(speaker_id, 0.0)

    def use_designed_references(
        self,
        references: dict[str, Path],
        text: str,
        latents: dict[str, Path],
        durations: dict[str, float],
    ) -> None:
        """Use only the designed speaker voice for every subsequent utterance."""
        self.clear()
        self._uses_designed_voices = True
        self._omnivoice_refs.update(references)
        self._omnivoice_prompt_texts.update(dict.fromkeys(references, text))
        self._irodori_speaker_ref_latents.update(latents)
        self._irodori_speaker_ref_durations.update(durations)

    def reload_speaker_references(self, speaker_ids: set[str]) -> None:
        self._load_omnivoice_prompt_meta()
        self._omnivoice_refs = {
            speaker: path for speaker, path in self._omnivoice_refs.items()
            if speaker in speaker_ids
        }
        self._load_omnivoice_segment_meta()

    def _reference_limits(self) -> tuple[float, float, float]:
        if self._tts_engine == "voxcpm2":
            limits = (VOXCPM2_REFERENCE_MIN_SEC, VOXCPM2_REFERENCE_MAX_SEC,
                      VOXCPM2_REFERENCE_TARGET_SEC)
        else:
            limits = (OMNIVOICE_REFERENCE_MIN_SEC, OMNIVOICE_REFERENCE_MAX_SEC,
                      OMNIVOICE_REFERENCE_TARGET_SEC)
        minimum, maximum, target = limits
        if not all(math.isfinite(value) for value in limits) or not 0 < minimum <= target <= maximum:
            raise PipelineError("参照音声の長さは 0 < MIN <= TARGET <= MAX で指定してください。")
        return limits

    def _reference_name(self, key: str, *, segment: bool = False) -> str:
        if self._tts_engine == "voxcpm2":
            prefix = "voxcpm2_seg_ref" if segment else "voxcpm2_ref"
        else:
            prefix = "ovseg_ref" if segment else "ovref"
        return f"{prefix}_{key}.wav"

    def _reference_fingerprint(self, source: dict, start: float, end: float, text: str) -> str:
        return _json_sha256({
            "schema": _REFERENCE_SCHEMA_VERSION, "engine": self._tts_engine,
            "limits": self._reference_limits(), "source": source,
            "start": start, "end": end, "text": text,
        })

    def build_irodori_speaker_references(
        self,
        media_path: Path,
        segments: list[Segment],
    ) -> None:
        """Build one reusable latent from ordered short utterances per speaker."""
        self._irodori_speaker_ref_latents.clear()
        self._irodori_speaker_ref_durations.clear()

        speakers: dict[str, list[Segment]] = {}
        for segment in segments:
            if segment.speaker_id:
                speakers.setdefault(segment.speaker_id, []).append(segment)

        codec_settings = _irodori_codec_cache_settings()
        source_identity = _source_audio_identity(media_path)
        meta_path = self._cache_dir / "irodori_ref_latent_meta.json"
        previous_meta = load_json_if_exists(meta_path)
        if not isinstance(previous_meta, dict):
            previous_meta = {}

        reference_meta: dict[str, dict[str, object]] = {}
        pending: list[_PendingIrodoriReference] = []
        for speaker_id, speaker_segments in speakers.items():
            ranges = _select_irodori_reference_ranges(
                speaker_segments,
                max_sec=IRODORI_REFERENCE_MAX_SEC,
            )
            if not ranges:
                print_step(f"  警告: Irodori リファレンスなし: {speaker_id}")
                continue

            cache_key = _speaker_cache_key(speaker_id)
            latent_path = (
                self._cache_dir / f"irodori_ref_latent_{cache_key}.pt"
            )
            duration = sum(end - start for start, end in ranges)
            fingerprint_payload: dict[str, object] = {
                "schema_version": _IRODORI_CACHE_SCHEMA_VERSION,
                "speaker_id": speaker_id,
                "source_audio": source_identity,
                "ranges": [
                    {"start": start, "end": end} for start, end in ranges
                ],
                "codec": codec_settings,
            }
            fingerprint = _json_sha256(fingerprint_payload)
            cached_info = previous_meta.get(speaker_id)

            if isinstance(cached_info, dict) and _is_valid_irodori_latent_cache(
                latent_path,
                cached_info,
                fingerprint=fingerprint,
            ):
                self._irodori_speaker_ref_latents[speaker_id] = latent_path
                self._irodori_speaker_ref_durations[speaker_id] = duration
                reference_meta[speaker_id] = dict(cached_info)
                print_step(
                    f"  Irodori 話者別参照潜在キャッシュ再利用: "
                    f"{speaker_id} ({duration:.1f}s, {len(ranges)} clips)"
                )
                continue

            pending.append(
                {
                    "speaker_id": speaker_id,
                    "cache_key": cache_key,
                    "ranges": ranges,
                    "latent_path": latent_path,
                    "duration_sec": duration,
                    "fingerprint": fingerprint,
                    "fingerprint_payload": fingerprint_payload,
                }
            )

        if pending:
            _build_pending_irodori_latents(
                media_path=media_path,
                cache_dir=self._cache_dir,
                codec_settings=codec_settings,
                pending=pending,
            )

        for item in pending:
            speaker_id = str(item["speaker_id"])
            ranges = item["ranges"]
            latent_path = Path(item["latent_path"])
            duration = float(item["duration_sec"])
            latent_info = _load_irodori_latent_info(latent_path)
            if latent_info is None:
                raise PipelineError(
                    "Irodori 参照潜在キャッシュの生成結果が不正です: "
                    f"{latent_path}"
                )

            info: dict[str, object] = {
                "reference_latent": latent_path.name,
                "duration_sec": duration,
                "ranges": [
                    {"start": start, "end": end} for start, end in ranges
                ],
                "fingerprint": item["fingerprint"],
                "fingerprint_payload": item["fingerprint_payload"],
                "latent_sha256": _file_sha256(latent_path),
                "latent_shape": latent_info["shape"],
                "latent_dtype": latent_info["dtype"],
            }
            self._irodori_speaker_ref_latents[speaker_id] = latent_path
            self._irodori_speaker_ref_durations[speaker_id] = duration
            reference_meta[speaker_id] = info
            print_step(
                f"  Irodori 話者別参照潜在キャッシュ生成: {speaker_id} "
                f"({duration:.1f}s, {len(ranges)} clips)"
            )

        atomic_write_json(meta_path, reference_meta)

    def build_omnivoice_references(
        self,
        video_path: Path,
        diarization: list[DiarizationSegment],
        segments: list[Segment],
    ) -> None:
        from xlanguage_dubbing.asr import transcribe_reference_audio

        speakers: dict[str, list[DiarizationSegment]] = {}
        for dia in diarization:
            speakers.setdefault(dia.speaker, []).append(dia)
        minimum, maximum, target = self._reference_limits()
        source = _source_audio_identity(video_path) if speakers else {}
        previous = load_json_if_exists(self._prompt_meta_path())
        previous = previous if isinstance(previous, dict) else {}
        prompt_meta: dict[str, dict] = {}
        self._omnivoice_refs.clear()
        self._omnivoice_prompt_texts.clear()

        for speaker_id, dia_segments in speakers.items():
            best_seg = _select_best_reference_segment(
                dia_segments, min_sec=minimum, max_sec=maximum, target_sec=target,
            )
            if best_seg is None:
                print_step(f"  警告: リファレンスなし: {speaker_id}")
                continue
            out_wav = self._cache_dir / self._reference_name(_speaker_cache_key(speaker_id))
            language = next((s.detected_lang for s in segments
                             if s.speaker_id == speaker_id and s.detected_lang), "")
            fingerprint = self._reference_fingerprint(
                source, best_seg.start, best_seg.end,
                _collect_reference_prompt_text(best_seg, segments) + "\n" + language,
            )
            info = previous.get(speaker_id)
            if isinstance(info, dict) and _valid_reference_cache(out_wav, info, fingerprint=fingerprint):
                prompt_meta[speaker_id] = info
                self._omnivoice_refs[speaker_id] = out_wav
                self._omnivoice_prompt_texts[speaker_id] = str(info.get("prompt_text", ""))
                continue

            _extract_reference_audio(video_path, out_wav, best_seg.start, best_seg.end)
            if self._tts_engine == "voxcpm2":
                prompt_text = ""
            else:
                prompt_text = normalize_spaces(transcribe_reference_audio(
                    out_wav, language=speech_lang_code(language),
                ))
                if not prompt_text:
                    raise PipelineError(f"参照音声の文字起こしが空です: {speaker_id}")
            self._omnivoice_refs[speaker_id] = out_wav
            self._omnivoice_prompt_texts[speaker_id] = prompt_text
            prompt_meta[speaker_id] = _reference_metadata(
                out_wav, fingerprint, prompt_text, best_seg.start, best_seg.end,
            )
            print_step(
                f"  {_reference_engine_label(self._tts_engine)} リファレンス生成: "
                f"{speaker_id} ({best_seg.end - best_seg.start:.1f}s)"
            )
        self._save_omnivoice_prompt_meta(prompt_meta)

    def build_omnivoice_segment_references(
        self,
        video_path: Path,
        segments: list[Segment],
    ) -> None:
        from xlanguage_dubbing.asr import transcribe_reference_audio

        seg_ref_dir = self.segment_reference_dir
        ensure_dir(seg_ref_dir)
        _, maximum, _ = self._reference_limits()
        source = _source_audio_identity(video_path) if segments else {}
        previous = load_json_if_exists(self._segment_meta_path())
        previous = previous if isinstance(previous, dict) else {}
        segment_meta: dict[str, dict] = {}
        self._omnivoice_segment_refs.clear()
        self._omnivoice_segment_prompt_texts.clear()

        for segno, seg in enumerate(segments, start=1):
            dur = seg.end - seg.start
            if dur < 0.3:
                continue
            effective_end = seg.start + min(dur, maximum)
            out_wav = seg_ref_dir / self._reference_name(f"{segno:05d}", segment=True)
            fingerprint = self._reference_fingerprint(
                source, seg.start, effective_end,
                normalize_spaces(seg.text_src) + "\n" + seg.detected_lang,
            )
            info = previous.get(str(segno))
            if isinstance(info, dict) and _valid_reference_cache(out_wav, info, fingerprint=fingerprint):
                segment_meta[str(segno)] = info
                self._omnivoice_segment_refs[segno] = out_wav
                self._omnivoice_segment_prompt_texts[segno] = str(info.get("prompt_text", ""))
                continue

            _extract_reference_audio(video_path, out_wav, seg.start, effective_end)
            if self._tts_engine == "voxcpm2":
                prompt_text = ""
            elif effective_end < seg.end - 1e-6:
                prompt_text = normalize_spaces(transcribe_reference_audio(
                    out_wav, language=speech_lang_code(seg.detected_lang),
                ))
                if not prompt_text:
                    raise PipelineError(f"切り出した参照音声の文字起こしが空です: segment {segno}")
            else:
                prompt_text = normalize_spaces(seg.text_src)
            self._omnivoice_segment_refs[segno] = out_wav
            self._omnivoice_segment_prompt_texts[segno] = prompt_text
            segment_meta[str(segno)] = _reference_metadata(
                out_wav, fingerprint, prompt_text, seg.start, effective_end,
            )

        self._save_omnivoice_segment_meta(segment_meta)
        print_step(
            f"  {_reference_engine_label(self._tts_engine)} "
            f"セグメント単位リファレンス生成: {len(self._omnivoice_segment_refs)}/{len(segments)} 件"
        )

    def reload_omnivoice_segment_references(self, total_segments: int) -> None:
        self._load_omnivoice_segment_meta()
        self._omnivoice_segment_refs = {
            number: path for number, path in self._omnivoice_segment_refs.items()
            if 1 <= number <= total_segments
        }

    def _save_omnivoice_prompt_meta(self, meta):
        atomic_write_json(self._prompt_meta_path(), meta)

    def _load_omnivoice_prompt_meta(self):
        self._omnivoice_refs.clear()
        self._omnivoice_prompt_texts.clear()
        obj = load_json_if_exists(self._prompt_meta_path())
        if not isinstance(obj, dict):
            return
        for speaker_id, info in obj.items():
            path = self._cache_dir / self._reference_name(_speaker_cache_key(speaker_id))
            if _valid_reference_cache(path, info):
                self._omnivoice_refs[speaker_id] = path
                self._omnivoice_prompt_texts[speaker_id] = str(info.get("prompt_text", ""))

    def _prompt_meta_path(self) -> Path:
        return self._cache_dir / f"{self._tts_engine}_prompt_meta.json"

    def _save_omnivoice_segment_meta(self, meta):
        atomic_write_json(self._segment_meta_path(), meta)

    def _load_omnivoice_segment_meta(self):
        self._omnivoice_segment_refs.clear()
        self._omnivoice_segment_prompt_texts.clear()
        obj = load_json_if_exists(self._segment_meta_path())
        if not isinstance(obj, dict):
            return
        for segno_str, info in obj.items():
            try:
                segno = int(segno_str)
            except (ValueError, TypeError):
                continue
            path = self.segment_reference_dir / self._reference_name(f"{segno:05d}", segment=True)
            if _valid_reference_cache(path, info):
                self._omnivoice_segment_refs[segno] = path
                self._omnivoice_segment_prompt_texts[segno] = str(info.get("prompt_text", ""))

    def _segment_meta_path(self) -> Path:
        return self._cache_dir / f"{self._tts_engine}_segment_meta.json"

    def clear(self):
        self._uses_designed_voices = False
        self._omnivoice_refs.clear()
        self._omnivoice_prompt_texts.clear()
        self._omnivoice_segment_refs.clear()
        self._omnivoice_segment_prompt_texts.clear()
        self._irodori_speaker_ref_latents.clear()
        self._irodori_speaker_ref_durations.clear()
        gc.collect()


def _reference_metadata(path: Path, fingerprint: str, text: str, start: float, end: float) -> dict:
    return {
        "schema": _REFERENCE_SCHEMA_VERSION, "fingerprint": fingerprint,
        "audio_sha256": _file_sha256(path), "reference_wav": path.name,
        "prompt_text": text, "ref_start": start, "ref_end": end,
    }


def _valid_reference_cache(path: Path, info: object, *, fingerprint: str | None = None) -> bool:
    if not isinstance(info, dict) or info.get("schema") != _REFERENCE_SCHEMA_VERSION:
        return False
    if fingerprint is not None and info.get("fingerprint") != fingerprint:
        return False
    try:
        import soundfile as sf

        if info.get("audio_sha256") != _file_sha256(path):
            return False
        with sf.SoundFile(path) as source:
            frames = sum(len(block) for block in source.blocks(blocksize=65536))
            return frames == source.frames and frames > 0
    except (OSError, RuntimeError, ValueError):
        return False


def _extract_reference_audio(media: Path, output: Path, start: float, end: float) -> None:
    import soundfile as sf

    with tempfile.TemporaryDirectory(prefix=".reference-", dir=output.parent) as temporary:
        staged = Path(temporary) / "reference.wav"
        extract_audio_segment(media, staged, start=start, end=end, sample_rate=44100, channels=1)
        if not staged.is_file() or staged.stat().st_size <= 100:
            raise PipelineError(f"参照音声の抽出に失敗しました: {output}")
        try:
            with sf.SoundFile(staged) as source:
                decoded = sum(len(block) for block in source.blocks(blocksize=65536))
                if (source.samplerate != 44100 or source.channels != 1
                        or decoded != source.frames or decoded <= 0):
                    raise ValueError("Invalid reference audio format or sample count")
        except (OSError, RuntimeError, ValueError) as exc:
            raise PipelineError(f"参照音声のデコード検証に失敗しました: {output}") from exc
        staged.replace(output)


def _select_best_reference_segment(dia_segments, min_sec, max_sec, target_sec):
    candidates = []
    for seg in dia_segments:
        dur = seg.end - seg.start
        if dur < min_sec:
            continue
        candidates.append(seg)

    if not candidates:
        if dia_segments:
            longest = max(dia_segments, key=lambda s: s.end - s.start)
            if longest.end - longest.start >= 1.0:
                return DiarizationSegment(longest.start, min(longest.end, longest.start + max_sec),
                                          longest.speaker)
        return None

    def score(seg):
        dur = seg.end - seg.start
        if dur > max_sec:
            dur = max_sec
        return abs(dur - target_sec)

    best = min(candidates, key=score)

    dur = best.end - best.start
    if dur > max_sec:
        return DiarizationSegment(
            start=best.start,
            end=best.start + max_sec,
            speaker=best.speaker,
        )
    return best


def _collect_reference_prompt_text(reference_seg, segments):
    overlapped = []
    for seg in segments:
        overlap = min(reference_seg.end, seg.end) - max(
            reference_seg.start, seg.start
        )
        if overlap > 0:
            overlapped.append((overlap, seg))

    if overlapped:
        overlapped.sort(key=lambda item: item[1].start)
        texts = [normalize_spaces(seg.text_src) for _, seg in overlapped]
        return normalize_spaces(" ".join(t for t in texts if t))

    if not segments:
        return ""

    ref_center = (reference_seg.start + reference_seg.end) / 2.0
    nearest = min(
        segments,
        key=lambda seg: abs(((seg.start + seg.end) / 2.0) - ref_center),
    )
    return normalize_spaces(nearest.text_src)


def _source_audio_identity(media_path: Path) -> dict[str, object]:
    resolved = media_path.expanduser().resolve()
    try:
        stat = resolved.stat()
    except OSError as exc:
        raise PipelineError(f"参照元音声が見つかりません: {resolved}") from exc
    return {
        "path": str(resolved),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "inode": int(stat.st_ino),
        "sha256": _file_sha256(resolved),
    }


def _irodori_codec_cache_settings() -> dict[str, object]:
    server_lock = IRODORI_TTS_DIR.expanduser() / "uv.lock"
    return {
        "repo_id": IRODORI_CODEC_REPO,
        "device": IRODORI_CODEC_DEVICE,
        "precision": _IRODORI_PRECISION,
        "deterministic_encode": _IRODORI_DETERMINISTIC_ENCODE,
        "normalize_db": _IRODORI_NORMALIZE_DB,
        "sample_rate": _IRODORI_SAMPLE_RATE,
        "channels": _IRODORI_CHANNELS,
        "latent_dim": _IRODORI_LATENT_DIM,
        "max_seconds": IRODORI_REFERENCE_MAX_SEC,
        "tts_checkpoint": IRODORI_HF_CHECKPOINT,
        "server_lock_sha256": (
            _file_sha256(server_lock) if server_lock.is_file() else None
        ),
    }


def _build_pending_irodori_latents(
    *,
    media_path: Path,
    cache_dir: Path,
    codec_settings: dict[str, object],
    pending: list[_PendingIrodoriReference],
) -> None:
    server_dir = IRODORI_TTS_DIR.expanduser().resolve()
    if not server_dir.is_dir():
        raise PipelineError(
            "Irodori 参照潜在を作成するサーバー環境が見つかりません。\n"
            f"  IRODORI_TTS_DIR={server_dir}\n"
            "  Irodori-TTS-Server を clone して uv sync --extra cpu を実行してください。"
        )

    with tempfile.TemporaryDirectory(
        prefix=".irodori_ref_latent_work_",
        dir=cache_dir,
    ) as temporary_dir_value:
        temporary_dir = Path(temporary_dir_value)
        speakers_manifest: list[dict[str, object]] = []

        for item in pending:
            speaker_id = str(item["speaker_id"])
            ranges = item["ranges"]
            speaker_dir = temporary_dir / str(item["cache_key"])
            ensure_dir(speaker_dir)
            clip_paths: list[str] = []
            for clip_index, (start, end) in enumerate(item["ranges"], start=1):
                clip_path = speaker_dir / f"clip_{clip_index:04d}.wav"
                extract_audio_segment(
                    media_path,
                    clip_path,
                    start=float(start),
                    end=float(end),
                    sample_rate=_IRODORI_SAMPLE_RATE,
                    channels=_IRODORI_CHANNELS,
                )
                if not clip_path.is_file() or clip_path.stat().st_size <= 100:
                    raise PipelineError(
                        f"Irodori 参照音声の抽出に失敗しました: {speaker_id} "
                        f"{start:.3f}-{end:.3f}"
                    )
                clip_paths.append(str(clip_path.resolve()))

            speakers_manifest.append(
                {
                    "speaker_id": speaker_id,
                    "clips": clip_paths,
                    "output_path": str(Path(item["latent_path"]).resolve()),
                    "metadata": {
                        "reference_latent": Path(item["latent_path"]).name,
                        "duration_sec": item["duration_sec"],
                        "ranges": [
                            {"start": start, "end": end}
                            for start, end in ranges
                        ],
                        "fingerprint": item["fingerprint"],
                        "fingerprint_payload": item["fingerprint_payload"],
                    },
                }
            )

        manifest_path = temporary_dir / "manifest.json"
        atomic_write_json(
            manifest_path,
            {
                "schema_version": _IRODORI_CACHE_SCHEMA_VERSION,
                "codec": codec_settings,
                "metadata_path": str(
                    (cache_dir / "irodori_ref_latent_meta.json").resolve()
                ),
                "speakers": speakers_manifest,
            },
        )
        _run_irodori_reference_worker(manifest_path, server_dir=server_dir)


def _run_irodori_reference_worker(
    manifest_path: Path,
    *,
    server_dir: Path,
) -> None:
    worker_path = Path(__file__).with_name("irodori_reference_worker.py").resolve()
    command = [
        resolve_executable("uv"),
        "run",
        "--no-sync",
        "python",
        str(worker_path),
        "--manifest",
        str(manifest_path.resolve()),
    ]
    environment = os.environ.copy()
    environment.pop("VIRTUAL_ENV", None)
    environment.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    environment["IRODORI_CODEC_DEVICE"] = IRODORI_CODEC_DEVICE
    environment["IRODORI_CODEC_REPO"] = IRODORI_CODEC_REPO
    environment["IRODORI_CODEC_PRECISION"] = _IRODORI_PRECISION
    environment["IRODORI_CODEC_DETERMINISTIC_ENCODE"] = "true"

    manifest = load_json_if_exists(manifest_path)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("speakers"), list):
        raise PipelineError(f"Irodori 参照潜在のマニフェストが不正です: {manifest_path}")
    print_step(
        "  Irodori 参照潜在を短命プロセスで事前生成: "
        f"{len(manifest['speakers'])} 話者"
    )
    process = subprocess.run(
        command,
        cwd=server_dir,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if process.stdout.strip():
        for line in process.stdout.strip().splitlines():
            print_step(f"  {line}")
    if process.returncode != 0:
        raise PipelineError(
            "Irodori 参照潜在の事前生成に失敗しました。\n"
            f"  command: {' '.join(command)}\n"
            f"  stdout:\n{process.stdout}\n"
            f"  stderr:\n{process.stderr}"
        )


def _load_irodori_latent_info(path: Path) -> dict[str, object] | None:
    if not path.is_file() or path.stat().st_size <= 0:
        return None
    try:
        import torch

        latent = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return None
    if not isinstance(latent, torch.Tensor) or latent.dtype != torch.float32:
        return None
    valid_shape = (
        latent.ndim == 2
        and latent.shape[0] > 0
        and latent.shape[1] == _IRODORI_LATENT_DIM
    ) or (
        latent.ndim == 3
        and latent.shape[0] == 1
        and latent.shape[1] > 0
        and latent.shape[2] == _IRODORI_LATENT_DIM
    )
    if not valid_shape or not torch.isfinite(latent).all():
        return None
    return {
        "shape": [int(value) for value in latent.shape],
        "dtype": str(latent.dtype),
    }


def _is_valid_irodori_latent_cache(
    path: Path,
    cached_info: object,
    *,
    fingerprint: str,
) -> bool:
    if not isinstance(cached_info, dict):
        return False
    if cached_info.get("reference_latent") != path.name:
        return False
    if cached_info.get("fingerprint") != fingerprint:
        return False
    expected_sha256 = cached_info.get("latent_sha256")
    if not isinstance(expected_sha256, str):
        return False
    if not path.is_file() or _file_sha256(path) != expected_sha256:
        return False
    latent_info = _load_irodori_latent_info(path)
    if latent_info is None:
        return False
    return (
        cached_info.get("latent_shape") == latent_info["shape"]
        and cached_info.get("latent_dtype") == latent_info["dtype"]
    )


def _json_sha256(value: object) -> str:
    serialized = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select_irodori_reference_ranges(
    segments: list[Segment],
    *,
    max_sec: float,
) -> list[tuple[float, float]]:
    """Select non-overlapping utterances up to Irodori's 120-second limit."""
    limit = min(120.0, max(0.0, float(max_sec)))
    if limit < MIN_SEGMENT_SEC:
        return []

    candidates = sorted(
        segments,
        key=lambda segment: (-(segment.end - segment.start), segment.start),
    )
    selected: list[tuple[float, float]] = []
    total = 0.0

    for segment in candidates:
        start = max(0.0, float(segment.start))
        end = max(start, float(segment.end))
        if end - start < MIN_SEGMENT_SEC:
            continue
        if any(
            start < selected_end and end > selected_start
            for selected_start, selected_end in selected
        ):
            continue

        remaining = limit - total
        if remaining < MIN_SEGMENT_SEC:
            break
        end = min(end, start + remaining)
        if end - start < MIN_SEGMENT_SEC:
            continue

        selected.append((start, end))
        total += end - start
        if total >= limit - 1e-6:
            break

    clips: list[tuple[float, float]] = []
    for start, end in sorted(selected):
        # Keep codec activation memory bounded even for a long uninterrupted turn.
        while start < end - 1e-6:
            clip_end = min(start + 10.0, end)
            clips.append((start, clip_end))
            start = clip_end
    return clips


def _speaker_cache_key(speaker_id: str) -> str:
    readable = "".join(
        character if character.isascii() and character.isalnum() else "_"
        for character in speaker_id
    ).strip("_")
    readable = readable[:40] or "speaker"
    digest = hashlib.sha256(speaker_id.encode("utf-8")).hexdigest()[:10]
    return f"{readable}_{digest}"


def _normalize_reference_engine(tts_engine: str) -> str:
    normalized = tts_engine.strip().lower()
    if normalized == "voxcpm2":
        return "voxcpm2"
    if normalized in {"irodori", "irodori-tts", "irodori_tts"}:
        return "irodori"
    return "omnivoice"


def _reference_engine_label(tts_engine: str) -> str:
    if tts_engine == "voxcpm2":
        return "VoxCPM2"
    if tts_engine == "irodori":
        return "Irodori"
    return "OmniVoice"
