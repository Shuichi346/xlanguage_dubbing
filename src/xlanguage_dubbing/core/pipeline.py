#!/usr/bin/env python3
"""
メイン処理フロー。
1つの動画を多言語吹き替え動画に変換する。
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf

from xlanguage_dubbing.asr import get_asr_engine
from xlanguage_dubbing.asr.whisper import extract_wav_for_whisper
from xlanguage_dubbing.audio.demucs import separate_voice_and_background
from xlanguage_dubbing.audio.ffmpeg import (
    concat_audio_to_flac,
    concat_ts_files,
    create_silence_flac,
    encode_original_audio_chunk_flac,
    encode_video_chunk_ts,
    ffprobe_duration_sec,
    ffprobe_has_audio,
    ffprobe_video_end_sec,
    ffprobe_video_frame_rate,
    mux_retimed_video_with_tracks,
    remux_ts_to_mp4,
    validate_audio_file,
    validate_media_file,
)
from xlanguage_dubbing.audio.segment_io import (
    load_segments_json,
    save_segments_json_atomic,
    save_srt_atomic,
)
from xlanguage_dubbing.config import (
    ENABLE_AUDIO_SEPARATION,
    ENABLE_VOICE_DESIGN,
    INPUT_LANG,
    KEEP_TEMP,
    MIN_SEGMENT_SEC,
    ORIGINAL_VOLUME,
    OUTPUT_LANG,
    SPACY_CHUNK_GAP_SEC,
    SPACY_CHUNK_MAX_CHARS,
    SPACY_CHUNK_MAX_SEC,
    SPACY_UNIT_MAX_SENTENCES,
    SPACY_UNIT_MERGE_MAX_CHARS,
    SPACY_UNIT_MERGE_MAX_GAP_SEC,
    TTS_ENGINE,
    TTS_SAMPLE_RATE,
)
from xlanguage_dubbing.core.cache import (
    completed_output_is_valid,
    fingerprint,
    input_namespace,
    publish_completion,
    synthesis_settings,
    video_settings,
)
from xlanguage_dubbing.core.models import TtsMeta
from xlanguage_dubbing.core.progress import ProgressStore, video_signature
from xlanguage_dubbing.core.retime import build_retime_parts
from xlanguage_dubbing.lang_utils import (
    detect_segments_language,
    get_lang_name,
    normalize_lang_code,
    validate_translation_language,
    validate_translation_languages,
)
from xlanguage_dubbing.omnivoice_tts import (
    load_tts_meta,
    save_tts_meta_atomic,
)
from xlanguage_dubbing.segments.merge import merge_segments
from xlanguage_dubbing.segments.sentence import merge_sentence_units
from xlanguage_dubbing.segments.spacy_split import (
    chunk_segments_for_spacy,
    split_segments_by_spacy_sentences,
)
from xlanguage_dubbing.translation.plamo import (
    PlamoTranslateClient,
    prepare_translated_segments_for_tts,
    release_translation_model,
    translate_segments_resumable,
)
from xlanguage_dubbing.tts.reference import SpeakerReferenceCache
from xlanguage_dubbing.utils import (
    PipelineError,
    atomic_write_json,
    ensure_dir,
    force_memory_cleanup,
    print_step,
    sanitize_text_for_tts,
)


def _get_tts_engine_name() -> str:
    """TTS エンジン名を返す。"""
    return TTS_ENGINE


def _is_irodori_tts() -> bool:
    """Irodori-TTS が選択されているかを返す。"""
    return TTS_ENGINE in {"irodori", "irodori-tts", "irodori_tts"}


def _get_tts_engine_display_name() -> str:
    """TTS エンジンの表示名を返す。"""
    if TTS_ENGINE == "voxcpm2":
        return "VoxCPM2"
    if _is_irodori_tts():
        return "Irodori-TTS"
    return "OmniVoice"


def _validate_tts_language_pair(detected_lang: str) -> None:
    """Restrict Irodori synthesis to Japanese output."""
    if not _is_irodori_tts():
        return

    if OUTPUT_LANG != "ja":
        raise PipelineError(
            "Irodori-TTS-v4.1-Small-MF は日本語 TTS です。"
            f" OUTPUT_LANG={OUTPUT_LANG} では使用できません。"
        )


def _fill_detected_lang(segments: list, lang: str) -> list:
    """detected_lang が空のセグメントに検出言語を埋める。"""
    if not lang:
        return segments
    result = []
    for seg in segments:
        if not seg.detected_lang:
            seg = replace(seg, detected_lang=lang)
        result.append(seg)
    return result


def process_one_video(
    video_path: Path,
    client: PlamoTranslateClient,
    ref_cache: SpeakerReferenceCache,
) -> list[int]:
    """Process a video and return any unresolved translation segment numbers."""
    validate_translation_language(OUTPUT_LANG)
    if normalize_lang_code(INPUT_LANG) != "auto":
        validate_translation_language(INPUT_LANG)
    print_step(f"=== 開始: {video_path} ===")
    print_step(f"  入力言語: {INPUT_LANG} → 出力言語: {OUTPUT_LANG}")

    from xlanguage_dubbing.tts.voice_design import output_path_for_video, validate_voice_design
    if ENABLE_VOICE_DESIGN:
        validate_voice_design(TTS_ENGINE, OUTPUT_LANG)
    out_path = output_path_for_video(video_path)
    if completed_output_is_valid(
        out_path, video_path, ref_cache.cache_dir, require_complete_translation=True,
    ):
        print_step(f"スキップ（出力済み）: {out_path}")
        return []

    work_dir = ref_cache.cache_dir.parent
    ensure_dir(work_dir)

    progress = ProgressStore(work_dir / "progress.json", video_path)
    resumed = progress.load()
    if not resumed and (
        progress.path.exists() or any(work_dir.glob("audio_*.wav"))
        or (work_dir / "demucs").exists() or (work_dir / "segments_src.json").exists()
    ):
        # Preserve legacy/mismatched artifacts, but never use them for a new input.
        work_dir /= input_namespace(video_path)
        ensure_dir(work_dir)
        ref_cache = SpeakerReferenceCache(work_dir / "speaker_refs")
        progress = ProgressStore(work_dir / "progress.json", video_path)
        progress.load()
    progress.save()

    wav_whisper = work_dir / (
        "audio_voice_16k.wav"
        if ENABLE_AUDIO_SEPARATION
        else "audio_original_16k.wav"
    )

    seg_json_src = work_dir / "segments_src.json"
    seg_json_translated = work_dir / "segments_translated.json"
    srt_src_path = work_dir / "subtitles_src.srt"

    seg_audio_dir = work_dir / "seg_audio"
    ensure_dir(seg_audio_dir)

    asr_engine = get_asr_engine()
    tts_display = _get_tts_engine_display_name()
    print_step(f"ASR エンジン: {asr_engine}")
    print_step(f"TTS エンジン: {tts_display}")

    # ===== 0. 動画尺 =====
    print_step("0. 動画尺を取得(ffprobe)")
    if (
        progress.step("probe_done")
        and isinstance(
            progress.data.get("artifacts", {}).get("video_duration_sec"),
            int | float,
        )
    ):
        video_dur = float(progress.data["artifacts"]["video_duration_sec"])
        print_step(f"   動画尺(再開): {video_dur:.3f} sec")
    else:
        video_dur = ffprobe_duration_sec(video_path)
        progress.set_artifact("video_duration_sec", video_dur)
        progress.set_step("probe_done", True)
        progress.save()
        print_step(f"   動画尺: {video_dur:.3f} sec")

    has_audio = ffprobe_has_audio(video_path)
    if not has_audio:
        raise PipelineError("入力動画に音声トラックがありません。")

    # ===== 1. 音声入力準備 =====
    if ENABLE_AUDIO_SEPARATION:
        # The separator validates cached input and both stems before reuse.
        voice_audio_path, background_audio_path = separate_voice_and_background(
            video_path, work_dir
        )

        progress.set_artifact("voice_audio_wav", str(voice_audio_path))
        progress.set_artifact("background_audio_wav", str(background_audio_path))
        progress.set_step("demucs_done", True)
        progress.save()
    else:
        print_step("1. Demucs音声分離: 無効（元音声を使用）")
        voice_audio_path = video_path
        background_audio_path = video_path
        progress.set_artifact("voice_audio_wav", str(voice_audio_path))
        progress.set_artifact("background_audio_wav", str(background_audio_path))
        progress.set_step("demucs_done", False)
        progress.save()

    # ===== 1.5. 音声抽出 =====
    if not validate_audio_file(wav_whisper, sample_rate=16000, channels=1):
        source_label = "分離済み音声" if ENABLE_AUDIO_SEPARATION else "元音声"
        print_step(f"1.5. {source_label}からASR用wavを作成（16kHz mono）")
        with TemporaryDirectory(prefix=".asr-audio-", dir=work_dir) as directory:
            staged = Path(directory) / wav_whisper.name
            extract_wav_for_whisper(voice_audio_path, staged)
            if not validate_audio_file(staged, sample_rate=16000, channels=1):
                raise PipelineError("ASR用の抽出音声をデコードできません。")
            staged.replace(wav_whisper)
    else:
        print_step("1.5. 既存のASR用wavを利用")

    # ===== 2-5. 文字起こし〜セグメント加工 =====
    detected_lang = ""

    if progress.step("asr_done") and seg_json_src.exists():
        print_step("2-5. ASR+セグメント加工: 既に完了（再開）")
        segments_src = load_segments_json(seg_json_src)

        # 検出言語を再取得する
        detected_lang = progress.data.get("artifacts", {}).get(
            "detected_lang", ""
        )
        if not detected_lang:
            detected_lang = detect_segments_language(segments_src, INPUT_LANG)
            progress.set_artifact("detected_lang", detected_lang)
            progress.save()

        # 再開時もセグメントの detected_lang を埋める
        segments_src = _fill_detected_lang(segments_src, detected_lang)

        if not srt_src_path.exists():
            save_srt_atomic(segments_src, srt_src_path)

        diarization = None
    else:
        if asr_engine in {"vibevoice", "nemo-speech"}:
            if asr_engine == "nemo-speech":
                from xlanguage_dubbing.asr.nemo_speech import nemo_speech_transcribe

                print_step("2. NeMo-Speech で文字起こし・話者分離（最大8人）")
                segments_raw, diarization = nemo_speech_transcribe(wav_whisper)
                integrated_asr_name = "NeMo-Speech"
            else:
                from xlanguage_dubbing.asr.vibevoice import (
                    vibevoice_transcribe,
                )

                print_step("2. VibeVoice-ASR で文字起こし（コードスイッチング対応）")
                segments_raw, diarization = vibevoice_transcribe(wav_whisper)
                integrated_asr_name = "VibeVoice-ASR"
            if not segments_raw:
                raise PipelineError(f"{integrated_asr_name} セグメントが空です。")
            print_step(f"   セグメント数: {len(segments_raw)}")
            force_memory_cleanup()

            asr_lang = segments_raw[0].detected_lang
            detected_lang = detect_segments_language(
                segments_raw, INPUT_LANG if INPUT_LANG not in {"", "auto"} else asr_lang or INPUT_LANG
            )
            progress.set_artifact("detected_lang", detected_lang)

            # 各セグメントの detected_lang フィールドを埋める
            segments_raw = _fill_detected_lang(segments_raw, detected_lang)

            save_srt_atomic(segments_raw, srt_src_path)
            progress.set_artifact("asr_srt", str(srt_src_path))
            progress.save()

            print_step(f"3. 話者分離: {integrated_asr_name} の結果を使用")
            print_step(f"4. 話者ID割り当て: {integrated_asr_name} の結果を使用")
            segments_with_speaker = segments_raw
            progress.set_step("diarization_done", True)
            progress.save()
        else:
            from xlanguage_dubbing.asr.whisper import (
                release_whisper_model,
                whisper_transcribe,
            )

            print_step("2. whisper.cpp CLIで文字起こし")
            segments_raw, whisper_detected_lang = whisper_transcribe(wav_whisper)
            if not segments_raw:
                raise PipelineError("Whisper セグメントが空です。")
            print_step(f"   Whisper rawセグメント数: {len(segments_raw)}")

            if whisper_detected_lang:
                detected_lang = whisper_detected_lang
            else:
                detected_lang = detect_segments_language(
                    segments_raw, INPUT_LANG
                )
            progress.set_artifact("detected_lang", detected_lang)

            # Whisper セグメントの detected_lang も埋める
            segments_raw = _fill_detected_lang(segments_raw, detected_lang)

            release_whisper_model()

            save_srt_atomic(segments_raw, srt_src_path)
            progress.set_artifact("asr_srt", str(srt_src_path))
            progress.save()

            from xlanguage_dubbing.diarization.alignment import assign_speakers
            from xlanguage_dubbing.diarization.speaker import (
                release_pipeline,
                run_diarization,
            )

            print_step("3. pyannote.audio で話者分離")
            diarization = run_diarization(wav_whisper)

            progress.set_step("diarization_done", True)
            progress.save()

            print_step("4. Whisperセグメントに話者ID割り当て")
            segments_with_speaker = assign_speakers(segments_raw, diarization)
            speaker_ids = {s.speaker_id for s in segments_with_speaker}
            print_step(
                f"   話者数: {len(speaker_ids)}, ID: {sorted(speaker_ids)}"
            )

            release_pipeline()
            force_memory_cleanup()

        # 5. セグメント加工
        print_step(
            f"5. セグメント加工: {len(segments_with_speaker)} -> 結合中..."
        )
        segments_merged = merge_segments(segments_with_speaker)
        print_step(f"   結合後セグメント数: {len(segments_merged)}")

        print_step("   spaCy用にチャンク化 → 文単位に再分割 → 2文結合")
        chunks = chunk_segments_for_spacy(
            segments_merged,
            max_sec=SPACY_CHUNK_MAX_SEC,
            max_chars=SPACY_CHUNK_MAX_CHARS,
            max_gap_sec=SPACY_CHUNK_GAP_SEC,
        )
        print_step(f"   チャンク数: {len(chunks)}")

        segments_sent = split_segments_by_spacy_sentences(chunks)
        print_step(f"   spaCy文分割後セグメント数: {len(segments_sent)}")

        segments_src = merge_sentence_units(
            segments_sent,
            max_sentences=SPACY_UNIT_MAX_SENTENCES,
            merge_max_chars=SPACY_UNIT_MERGE_MAX_CHARS,
            max_gap_sec=SPACY_UNIT_MERGE_MAX_GAP_SEC,
        )
        print_step(f"   2文結合後セグメント数: {len(segments_src)}")

        save_segments_json_atomic(segments_src, seg_json_src)
        progress.set_artifact("segments_src_json", str(seg_json_src))
        progress.set_step("asr_done", True)
        progress.save()

    if not segments_src:
        raise PipelineError("segments_src が空です。")

    # Speech recognizers report generic Chinese; retain an explicitly selected script.
    configured_source = normalize_lang_code(INPUT_LANG)
    if configured_source in {"zh-hans", "zh-hant"}:
        detected_lang = configured_source
        segments_src = [
            replace(segment, detected_lang=configured_source)
            if normalize_lang_code(segment.detected_lang) in {"zh-hans", "zh-hant", ""}
            else segment
            for segment in segments_src
        ]

    print_step(
        f"  検出言語: {detected_lang} ({get_lang_name(detected_lang)})"
    )
    _validate_tts_language_pair(detected_lang)
    validate_translation_languages(detected_lang, OUTPUT_LANG)
    for segment in segments_src:
        validate_translation_languages(segment.detected_lang or detected_lang, OUTPUT_LANG)
    print_step(f"  翻訳エンジン: PLaMo 3 Translate 8B ({detected_lang} → {OUTPUT_LANG})")

    try:
        # ===== 6. 話者リファレンス音声生成 =====
        if ENABLE_VOICE_DESIGN:
            print_step("6. 話者別ボイスデザインは翻訳モデル解放後に生成します")
        elif _is_irodori_tts():
            print_step(
                "6. Irodori-TTS 用の話者別参照潜在キャッシュを生成"
            )
            ref_cache.build_irodori_speaker_references(
                voice_audio_path,
                segments_src,
            )
        else:
            if diarization is not None:
                print_step(f"6. {tts_display} 用の話者代表リファレンス音声を抽出")
                ref_cache.build_omnivoice_references(
                    voice_audio_path, diarization, segments_src
                )
            else:
                _reload_cached_references(ref_cache, segments_src)

            print_step(f"6.5. {tts_display} セグメント単位リファレンス音声を切り出し")
            ref_cache.build_omnivoice_segment_references(
                voice_audio_path,
                segments_src,
            )

    finally:
        from xlanguage_dubbing.asr.vibevoice import release_vibevoice_model

        release_vibevoice_model()

    # ===== 7. 翻訳 =====
    print_step("7. 翻訳（再開対応）")
    try:
        segments_translated = translate_segments_resumable(
            client, segments_src, seg_json_translated, progress, detected_lang=detected_lang,
        )
    finally:
        print_step("7.5. 翻訳モデルを解放（TTS 用メモリ確保）")
        release_translation_model()
        force_memory_cleanup()

    segments_translated, translation_failures = prepare_translated_segments_for_tts(
        segments_translated,
    )
    if translation_failures:
        numbers = ", ".join(map(str, translation_failures))
        print_step(f"翻訳未完了あり: 区間 {numbers}。「翻訳未完了」と読み上げて続行します。")

    tts_work_dir = work_dir
    if ENABLE_VOICE_DESIGN:
        from xlanguage_dubbing.tts.reference import _json_sha256
        from xlanguage_dubbing.tts.voice_design import build_designed_references
        voice_fingerprint = build_designed_references(voice_audio_path, segments_src, ref_cache)
        render_fingerprint = _json_sha256({
            "voices": voice_fingerprint,
            "synthesis": synthesis_settings(),
            "segments": [(s.speaker_id, s.start, s.end, s.text_tgt) for s in segments_translated],
        })
        tts_work_dir = work_dir / "render" / render_fingerprint[:20]
    else:
        from xlanguage_dubbing.tts.voice_design import render_fingerprint
        tts_work_dir = work_dir / "render" / render_fingerprint(
            segments_translated, ref_cache
        )[:20]

    if tts_work_dir != work_dir:
        seg_audio_dir = tts_work_dir / "seg_audio"
        ensure_dir(seg_audio_dir)

    # ===== 8. TTS =====
    if _get_tts_engine_name() == "voxcpm2":
        _run_tts_voxcpm2(
            segments_translated, seg_audio_dir, tts_work_dir, progress, ref_cache
        )
    elif _is_irodori_tts():
        _run_tts_irodori(
            segments_translated, seg_audio_dir, tts_work_dir, progress, ref_cache
        )
    else:
        _run_tts_omnivoice(
            segments_translated, seg_audio_dir, tts_work_dir, progress, ref_cache
        )

    force_memory_cleanup()

    tts_meta_path = tts_work_dir / "tts_meta.json"
    tts_meta = load_tts_meta(tts_meta_path)

    # ===== 9. リタイム =====
    print_step("9. TTSに合わせて元動画の速度を区間ごとに変更")

    parts, new_total_dur = build_retime_parts(
        segments_translated, tts_meta, video_dur
    )
    frame_rate = ffprobe_video_frame_rate(video_path)
    frame_counts: list[int] = []
    sample_counts: list[int] = []
    elapsed = 0.0
    frames_used = 0
    samples_used = 0
    for part in parts:
        elapsed += part.out_duration
        frame_count = max(1, round(elapsed * frame_rate) - frames_used)
        sample_count = max(1, round(elapsed * TTS_SAMPLE_RATE) - samples_used)
        frame_counts.append(frame_count)
        sample_counts.append(sample_count)
        frames_used += frame_count
        samples_used += sample_count
    progress.set_artifact("retimed_total_duration_sec", new_total_dur)
    progress.save()

    print_step(
        f"   リタイム後の総尺: {new_total_dur:.3f} sec（元: {video_dur:.3f} sec）"
    )
    print_step(f"   パート数: {len(parts)}")

    retime_dir = tts_work_dir / "retime" / fingerprint({
        "parts": [asdict(part) for part in parts], "frame_rate": frame_rate,
        "video": video_settings(),
    })[:20]
    video_chunk_dir = retime_dir / "video_chunks"
    dubbed_chunk_dir = retime_dir / "dubbed_chunks"
    orig_chunk_dir = retime_dir / "orig_chunks"
    ensure_dir(video_chunk_dir)
    ensure_dir(dubbed_chunk_dir)
    ensure_dir(orig_chunk_dir)

    video_end = ffprobe_video_end_sec(video_path)
    print_step("   9-1. 映像チャンクを生成")
    video_chunks: list[Path] = []
    for i, part in enumerate(parts, start=1):
        out_ts = video_chunk_dir / f"v_{i:05d}.ts"
        video_chunks.append(out_ts)
        if validate_media_file(
            out_ts, require_video=True, expected_duration=frame_counts[i - 1] / frame_rate,
            duration_tolerance=1 / frame_rate + 1e-5,
        ):
            continue
        encode_video_chunk_ts(
            video_path, out_ts,
            start=part.orig_start, end=part.orig_end, speed=part.speed,
            target_frames=frame_counts[i - 1], frame_rate=frame_rate, video_end_sec=video_end,
        )

    video_ts = retime_dir / "video_retimed.ts"
    video_list = retime_dir / "video_concat.txt"
    if not validate_media_file(video_ts, require_video=True, expected_duration=frames_used / frame_rate,
                               duration_tolerance=1 / frame_rate + 1e-5):
        print_step("   9-2. 映像チャンクを結合")
        concat_ts_files(video_chunks, video_ts, video_list)

    video_retimed_mp4 = retime_dir / "video_retimed.mp4"
    if not validate_media_file(video_retimed_mp4, require_video=True,
                               expected_duration=frames_used / frame_rate,
                               duration_tolerance=1 / frame_rate + 1e-5):
        print_step("   9-3. 映像TSをMP4へリマックス")
        remux_ts_to_mp4(video_ts, video_retimed_mp4)

    progress.set_artifact("retimed_video_mp4", str(video_retimed_mp4))
    progress.save()

    original_retimed_flac: Path | None = None
    if has_audio:
        print_step("   9-4. 背景音声を同じ倍率でリタイムして結合")
        orig_chunks: list[Path] = []
        for i, part in enumerate(parts, start=1):
            out_flac = orig_chunk_dir / f"orig_{i:05d}.flac"
            orig_chunks.append(out_flac)
            if validate_audio_file(out_flac, expected_samples=sample_counts[i - 1]):
                continue
            encode_original_audio_chunk_flac(
                background_audio_path, out_flac,
                start=part.orig_start, end=part.orig_end, speed=part.speed,
                target_samples=sample_counts[i - 1],
            )

        original_retimed_flac = retime_dir / "original_retimed.flac"
        orig_list = retime_dir / "original_concat.txt"
        concat_audio_to_flac(orig_chunks, original_retimed_flac, orig_list)

        progress.set_artifact(
            "background_retimed_flac", str(original_retimed_flac)
        )
        progress.save()
    else:
        print_step("   9-4. 元動画に音声が無いため、元音声トラックは作りません。")

    print_step("   9-5. 吹き替えトラックを生成（無音 + TTS を順に結合）")
    dubbed_items: list[Path] = []
    for i, part in enumerate(parts, start=1):
        if part.kind in ("gap", "tail"):
            sil = dubbed_chunk_dir / f"dub_{i:05d}_sil.flac"
            dubbed_items.append(sil)
            if not validate_audio_file(sil, expected_samples=sample_counts[i - 1]):
                create_silence_flac(sil, part.out_duration, target_samples=sample_counts[i - 1])
            continue

        meta = tts_meta.get(part.segno)
        if meta and Path(meta.flac_path).exists():
            dubbed_items.append(Path(meta.flac_path))
        else:
            sil = dubbed_chunk_dir / f"dub_{i:05d}_missing.flac"
            dubbed_items.append(sil)
            if not validate_audio_file(sil, expected_samples=sample_counts[i - 1]):
                create_silence_flac(sil, part.out_duration, target_samples=sample_counts[i - 1])

    dubbed_full_flac = retime_dir / "dubbed_full.flac"
    dubbed_list = retime_dir / "dubbed_concat.txt"
    concat_audio_to_flac(dubbed_items, dubbed_full_flac, dubbed_list)
    if not validate_audio_file(dubbed_full_flac, expected_samples=samples_used):
        raise PipelineError("吹き替え音声の総サンプル数がタイムラインと一致しません。")
    if original_retimed_flac and not validate_audio_file(
        original_retimed_flac, expected_samples=samples_used,
    ):
        raise PipelineError("背景音声の総サンプル数がタイムラインと一致しません。")
    if abs(frames_used / frame_rate - samples_used / TTS_SAMPLE_RATE) > 1 / frame_rate + 1e-5:
        raise PipelineError("映像と音声の総尺が1フレームを超えてずれています。")

    progress.set_artifact("dubbed_full_flac", str(dubbed_full_flac))
    progress.set_step("retime_done", True)
    progress.save()

    # ===== 10. mux =====
    if completed_output_is_valid(
        out_path, video_path, ref_cache.cache_dir, require_complete_translation=True,
    ):
        print_step(f"=== 完了（mux済み）: {out_path} ===")
    else:
        if video_signature(video_path) != progress.data["video"]:
            raise PipelineError("処理中に入力動画が変更されました。再実行してください。")
        background_mix_volume = 1.0 if ENABLE_AUDIO_SEPARATION else ORIGINAL_VOLUME
        mix_label = "背景音声" if ENABLE_AUDIO_SEPARATION else "元音声薄く"
        print_step(f"10. リタイム済み映像 + 吹き替え音声（+{mix_label}）を合成")
        print_step(f"    背景/元音声ミックス音量: {background_mix_volume:.2f}")
        mux_retimed_video_with_tracks(
            video_retimed_mp4,
            dubbed_full_flac,
            out_path,
            original_flac=original_retimed_flac,
            original_volume=background_mix_volume,
        )
        publish_completion(
            out_path, video_path, ref_cache.cache_dir, translation_failures=translation_failures,
        )
        progress.set_step("mux_done", True)
        progress.save()
        print_step(f"=== 完了: {out_path} ===")

    if translation_failures:
        numbers = ", ".join(map(str, translation_failures))
        print_step(f"動画完成（翻訳未完了あり）: 区間 {numbers}。再実行すると再翻訳します。")
        if not KEEP_TEMP:
            print_step("未翻訳区間の再試行用に一時フォルダを保持します。")
    elif not KEEP_TEMP:
        print_step(f"一時フォルダ削除: {work_dir}")
        shutil.rmtree(work_dir, ignore_errors=True)

    force_memory_cleanup()
    print_step("メモリクリーンアップ実行済み")
    return translation_failures


def _should_skip_tts_segment(seg) -> bool:
    """TTS対象外のセグメントかどうかを返す。"""
    if seg.duration < MIN_SEGMENT_SEC:
        return True
    return not sanitize_text_for_tts(seg.text_tgt)


def _save_tts_meta_entry(tts_meta, tts_meta_path, segno, flac_path, duration_sec):
    tts_meta[segno] = TtsMeta(
        segno=segno, flac_path=flac_path, duration_sec=float(duration_sec),
    )
    atomic_write_json(tts_meta_path.parent / "tts_records" / f"{segno:05d}.json", {
        "segno": segno, "flac_path": flac_path, "duration_sec": float(duration_sec),
    })


def _update_tts_progress(progress, done_count, total, tts_meta_path, save_artifact=False):
    progress.set_step("tts", {"done_count": done_count, "total": total})
    if save_artifact:
        progress.set_artifact("tts_meta_json", str(tts_meta_path))
    progress.save()


def _reuse_existing_tts_output(segno, out_flac, tts_meta, tts_meta_path):
    if validate_audio_file(out_flac):
        info = sf.info(out_flac)
        _save_tts_meta_entry(tts_meta, tts_meta_path, segno, str(out_flac), info.frames / info.samplerate)
        return "flac"
    tts_meta.pop(segno, None)
    return None


def _run_tts_loop(
    segments_translated, seg_audio_dir, work_dir, progress,
    segment_label_builder, generator,
):
    tts_meta_path = work_dir / "tts_meta.json"
    tts_meta = load_tts_meta(tts_meta_path)

    total = len(segments_translated)
    tts_done = 0
    failed: list[int] = []
    # The final snapshot is written once; individual outputs/records survive interruption.
    tts_meta = {number: item for number, item in tts_meta.items() if 1 <= number <= total}
    ensure_dir(seg_audio_dir)
    try:
        for segno, seg in enumerate(segments_translated, start=1):
            if _should_skip_tts_segment(seg):
                tts_meta.pop(segno, None)
                tts_done += 1
                continue
            out_flac = seg_audio_dir / f"seg_{segno:05d}.flac"
            if _reuse_existing_tts_output(segno, out_flac, tts_meta, tts_meta_path):
                tts_done += 1
                continue
            print_step(segment_label_builder(segno, total, seg))
            try:
                with TemporaryDirectory(prefix=".tts-", dir=seg_audio_dir) as directory:
                    stub = Path(directory) / f"seg_{segno:05d}"
                    meta0 = generator(seg, stub, segno)
                    if meta0 is None or not validate_audio_file(Path(meta0.flac_path)):
                        raise PipelineError("TTS が有効な音声を生成しませんでした。")
                    Path(meta0.flac_path).replace(out_flac)
                    info = sf.info(out_flac)
                    _save_tts_meta_entry(tts_meta, tts_meta_path, segno, str(out_flac),
                                         info.frames / info.samplerate)
                tts_done += 1
                _update_tts_progress(progress, tts_done, total, tts_meta_path, save_artifact=True)
            except Exception as exc:
                failed.append(segno)
                print_step(f"  TTS失敗（再開時に再試行）: seg {segno}/{total}: {exc}")
    finally:
        save_tts_meta_atomic(tts_meta_path, tts_meta)
        progress.set_step("tts", {"done_count": tts_done, "total": total, "failed": failed})
        progress.set_artifact("tts_meta_json", str(tts_meta_path))
        progress.save()
    if failed:
        raise PipelineError(f"TTS未完了: {len(failed)}/{total} 区間。再実行で失敗区間を再試行します。")


def _run_tts_omnivoice(
    segments_translated, seg_audio_dir, work_dir, progress, ref_cache,
):
    from xlanguage_dubbing.omnivoice_tts import (
        generate_segment_tts_omnivoice,
        release_omnivoice_model,
    )

    print_step("8. OmniVoice でボイスクローン音声生成")

    try:
        def _build_segment_label(segno, total, seg):
            has_seg_ref = (
                ref_cache.get_omnivoice_segment_reference_path(segno) is not None
            )
            ref_type = "セグメント単位" if has_seg_ref else "話者代表"
            return (
                f"  TTS seg {segno}/{total}: {seg.start:.3f}-{seg.end:.3f} "
                f"speaker={seg.speaker_id} ref={ref_type} (OmniVoice)"
            )

        def _generate(seg, out_audio_stub, segno):
            return generate_segment_tts_omnivoice(
                seg, out_audio_stub, ref_cache, segno=segno
            )

        _run_tts_loop(
            segments_translated=segments_translated,
            seg_audio_dir=seg_audio_dir,
            work_dir=work_dir,
            progress=progress,
            segment_label_builder=_build_segment_label,
            generator=_generate,
        )
    finally:
        release_omnivoice_model()
        force_memory_cleanup()


def _run_tts_voxcpm2(
    segments_translated, seg_audio_dir, work_dir, progress, ref_cache,
):
    """VoxCPM2 で TTS を実行する。"""
    from xlanguage_dubbing.voxcpm2_tts import (
        generate_segment_tts_voxcpm2,
        release_voxcpm2_model,
    )

    print_step("8. VoxCPM2 でボイスクローン音声生成（Controllable Cloning）")

    try:
        def _build_segment_label(segno, total, seg):
            has_seg_ref = (
                ref_cache.get_omnivoice_segment_reference_path(segno) is not None
            )
            ref_type = "セグメント単位" if has_seg_ref else "話者代表"
            return (
                f"  TTS seg {segno}/{total}: {seg.start:.3f}-{seg.end:.3f} "
                f"speaker={seg.speaker_id} ref={ref_type} (VoxCPM2)"
            )

        def _generate(seg, out_audio_stub, segno):
            return generate_segment_tts_voxcpm2(
                seg, out_audio_stub, ref_cache, segno=segno
            )

        _run_tts_loop(
            segments_translated=segments_translated,
            seg_audio_dir=seg_audio_dir,
            work_dir=work_dir,
            progress=progress,
            segment_label_builder=_build_segment_label,
            generator=_generate,
        )
    finally:
        release_voxcpm2_model()
        force_memory_cleanup()


def _run_tts_irodori(
    segments_translated, seg_audio_dir, work_dir, progress, ref_cache,
):
    """Irodori-TTS で TTS を実行する。"""
    from xlanguage_dubbing.irodori_tts import (
        ensure_irodori_tts_server,
        generate_segment_tts_irodori,
        release_irodori_tts_server,
    )

    print_step("8. Irodori-TTS で日本語ボイスクローン音声生成")

    def _build_segment_label(segno, total, seg):
        ref_duration = ref_cache.get_irodori_speaker_reference_duration(
            seg.speaker_id
        )
        return (
            f"  TTS seg {segno}/{total}: {seg.start:.3f}-{seg.end:.3f} "
            f"speaker={seg.speaker_id} ref=話者別潜在{ref_duration:.1f}s "
            "(Irodori-TTS)"
        )

    def _generate(seg, out_audio_stub, segno):
        return generate_segment_tts_irodori(
            seg, out_audio_stub, ref_cache, segno=segno
        )

    try:
        ensure_irodori_tts_server()
        _run_tts_loop(
            segments_translated=segments_translated,
            seg_audio_dir=seg_audio_dir,
            work_dir=work_dir,
            progress=progress,
            segment_label_builder=_build_segment_label,
            generator=_generate,
        )
    finally:
        release_irodori_tts_server()


def _reload_cached_references(ref_cache, segments):
    speaker_ids = {s.speaker_id for s in segments if s.speaker_id}
    ref_cache.reload_speaker_references(speaker_ids)
    ref_cache.reload_omnivoice_segment_references(len(segments))
