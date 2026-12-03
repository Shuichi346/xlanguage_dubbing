#!/usr/bin/env python3
"""
CLIエントリーポイント。
"""

from __future__ import annotations

import multiprocessing
import sys
from importlib.util import find_spec
from pathlib import Path

from xlanguage_dubbing.asr import get_asr_engine
from xlanguage_dubbing.config import (
    DEMUCS_DEVICE,
    DEMUCS_MODEL,
    ENABLE_AUDIO_SEPARATION,
    ENABLE_VOICE_DESIGN,
    INPUT_LANG,
    IRODORI_TTS_BASE_URL,
    IRODORI_TTS_DIR,
    OUTPUT_LANG,
    OUTPUT_SUFFIX,
    TEMP_ROOT,
    TTS_ENGINE,
    VIDEO_EXTS,
    VIDEO_FOLDER,
)
from xlanguage_dubbing.core.cache import completion_path, input_namespace
from xlanguage_dubbing.core.pipeline import process_one_video
from xlanguage_dubbing.lang_utils import normalize_lang_code, validate_translation_language
from xlanguage_dubbing.segments.spacy_split import initialize_spacy
from xlanguage_dubbing.servers.health import generate_start_script
from xlanguage_dubbing.translation.plamo import (
    PlamoTranslateClient,
    resolve_llama_server,
    translation_namespace,
)
from xlanguage_dubbing.tts.reference import SpeakerReferenceCache
from xlanguage_dubbing.utils import (
    PipelineError,
    ensure_dir,
    force_memory_cleanup,
    print_step,
    which_or_raise,
)


def _is_irodori_tts() -> bool:
    """Irodori-TTS が選択されているかを返す。"""
    return TTS_ENGINE in {"irodori", "irodori-tts", "irodori_tts"}


def _tts_display_name() -> str:
    if TTS_ENGINE == "voxcpm2":
        return "VoxCPM2"
    if _is_irodori_tts():
        return "Irodori-TTS"
    return "OmniVoice"


def _normalize_user_path(raw: str) -> Path:
    """ユーザー入力のパス文字列を正規化する。"""
    s = raw.strip()
    s = s.strip("'\"")
    s = s.replace("\\ ", " ")
    return Path(s).expanduser().resolve()


def _prompt_video_path() -> Path:
    """ターミナルから動画パスを入力させる。"""
    print_step("VIDEO_FOLDER に処理対象の動画がありません。")
    print_step("処理したい動画ファイルのパスを直接入力してください。")

    while True:
        try:
            raw_input = input("\n動画のパスを入力: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(0)

        if not raw_input:
            print("パスが空です。もう一度入力してください。")
            continue

        video_path = _normalize_user_path(raw_input)

        if not video_path.exists():
            print(f"ファイルが見つかりません: {video_path}")
            continue

        if not video_path.is_file():
            print(f"ファイルではありません: {video_path}")
            continue

        if video_path.suffix.lower() not in VIDEO_EXTS:
            supported = ", ".join(sorted(VIDEO_EXTS))
            print(f"対応していない拡張子です: {video_path.suffix}")
            print(f"対応形式: {supported}")
            continue

        return video_path


def preflight_checks() -> None:
    """事前チェック。"""
    validate_translation_language(OUTPUT_LANG)
    if normalize_lang_code(INPUT_LANG) != "auto":
        validate_translation_language(INPUT_LANG)
    resolve_llama_server()
    which_or_raise("ffmpeg")
    which_or_raise("ffprobe")
    ensure_dir(TEMP_ROOT)
    if ENABLE_VOICE_DESIGN:
        from xlanguage_dubbing.tts.voice_design import validate_voice_design
        validate_voice_design(TTS_ENGINE, OUTPUT_LANG)
        print_step("  ボイスデザイン: 有効（話者別の生成声を再利用）")

    asr_engine = get_asr_engine()
    print_step(f"  ASR エンジン: {asr_engine}")
    if asr_engine == "nemo-speech":
        from xlanguage_dubbing.asr.nemo_speech import resolve_nemo_speech_cli
        print_step(f"  NeMo-Speech CLI: {resolve_nemo_speech_cli()}")
        print_step("  話者分離: 最大8人")

    if ENABLE_AUDIO_SEPARATION and find_spec("demucs") is None:
        raise PipelineError(
            "demucs がインストールされていません。\n"
            "  uv pip install demucs を実行してください。"
        )

    print_step(f"  入力言語: {INPUT_LANG}")
    print_step(f"  出力言語: {OUTPUT_LANG}")

    if TTS_ENGINE not in {
        "omnivoice",
        "voxcpm2",
        "irodori",
        "irodori-tts",
        "irodori_tts",
    }:
        raise PipelineError(
            "未知の TTS_ENGINE です: "
            f"{TTS_ENGINE}（omnivoice / voxcpm2 / irodori を指定）"
        )

    if _is_irodori_tts():
        if OUTPUT_LANG != "ja":
            raise PipelineError(
                "Irodori-TTS-v4.1-Small-MF は日本語 TTS です。"
                f" OUTPUT_LANG={OUTPUT_LANG} では使用できません。"
            )

    tts_name = _tts_display_name()
    print_step(f"  TTS エンジン: {tts_name}")
    if _is_irodori_tts():
        print_step(f"  Irodori-TTS URL: {IRODORI_TTS_BASE_URL}")
        print_step(f"  Irodori-TTS DIR: {IRODORI_TTS_DIR}")
    print_step(
        "  音声分離: "
        f"{'Demucs 有効' if ENABLE_AUDIO_SEPARATION else '無効（元音声を使用）'}"
    )
    if ENABLE_AUDIO_SEPARATION:
        print_step(f"  Demucs model: {DEMUCS_MODEL}")
        print_step(f"  Demucs device: {DEMUCS_DEVICE}")

    try:
        import torch

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print_step("  推論デバイス: mps")
        else:
            print_step("  推論デバイス: cpu")
    except ImportError as exc:
        raise PipelineError(
            "torch がインストールされていません。\n"
            "  uv sync を実行してください。"
        ) from exc


def list_videos(folder: Path) -> list[Path]:
    """対象動画ファイルのリストを取得する。"""
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        and not (OUTPUT_SUFFIX and p.name.endswith(OUTPUT_SUFFIX))
        and not completion_path(p).exists()
    )


def _process_single_video(video_path: Path) -> int:
    """動画1本を処理する。"""
    print_step(f"単体モード: {video_path.name}")
    client = PlamoTranslateClient()
    work_dir = _work_dir_for_video(video_path)
    ensure_dir(work_dir)
    ref_cache = SpeakerReferenceCache(work_dir / "speaker_refs")
    try:
        translation_failures = process_one_video(video_path, client, ref_cache)
    except Exception as exc:
        print_step(f"エラー: {video_path}\n  {exc}")
        return 2
    finally:
        del ref_cache
        force_memory_cleanup()
        print_step("メモリクリーンアップ完了")

    if translation_failures:
        numbers = ", ".join(map(str, translation_failures))
        print_step(f"\n動画完成（翻訳未完了あり）: 区間 {numbers}")
    else:
        print_step("\n処理完了しました。")
    return 0


def _process_folder_videos(videos: list[Path]) -> int:
    """フォルダ内の動画を順次処理する。"""
    print_step(f"処理対象動画数: {len(videos)}")
    client = PlamoTranslateClient()

    failed: list[Path] = []
    incomplete: list[tuple[Path, list[int]]] = []
    for idx, v in enumerate(videos, start=1):
        print_step(f"\n[{idx}/{len(videos)}] 処理開始: {v.name}")
        work_dir = _work_dir_for_video(v)
        ensure_dir(work_dir)
        ref_cache = SpeakerReferenceCache(work_dir / "speaker_refs")
        try:
            translation_failures = process_one_video(v, client, ref_cache)
            if translation_failures:
                incomplete.append((v, translation_failures))
        except Exception as exc:
            print_step(f"エラー: {v}\n  {exc}")
            failed.append(v)
        finally:
            del ref_cache
            force_memory_cleanup()
            print_step(f"[{idx}/{len(videos)}] メモリクリーンアップ完了")

    if incomplete:
        print_step(f"\n動画完成（翻訳未完了あり）: {len(incomplete)}/{len(videos)}")
        for video, numbers in incomplete:
            print_step(f"  - {video}: 区間 {', '.join(map(str, numbers))}")

    if failed:
        print_step(f"\n失敗: {len(failed)}/{len(videos)}")
        for f in failed:
            print_step(f"  - {f}")
        return 2

    if not incomplete:
        print_step("\n全て完了しました。")
    return 0


def _work_dir_for_video(video_path: Path) -> Path:
    """Keep NeMo checkpoints isolated within each audio source mode."""
    if ENABLE_AUDIO_SEPARATION:
        work_dir = TEMP_ROOT / video_path.stem
    else:
        work_dir = TEMP_ROOT / f"{video_path.stem}_rawaudio"
    if get_asr_engine() == "nemo-speech":
        work_dir /= "nemo-speech"
    work_dir /= translation_namespace()
    work_dir /= input_namespace(video_path)
    if ENABLE_VOICE_DESIGN:
        from xlanguage_dubbing.tts.voice_design import design_namespace
        work_dir = work_dir / "voice_design" / design_namespace()
    return work_dir


def main() -> int:
    """メインエントリーポイント。"""
    try:
        multiprocessing.set_start_method("spawn", force=False)
    except RuntimeError:
        pass

    if "--generate-script" in sys.argv:
        script_path = Path("start_servers.sh")
        generate_start_script(script_path)
        print_step(f"起動スクリプトを生成しました: {script_path}")
        return 0

    initialize_spacy()

    try:
        preflight_checks()

        videos = list_videos(VIDEO_FOLDER)

        if videos:
            return _process_folder_videos(videos)
        else:
            video_path = _prompt_video_path()
            return _process_single_video(video_path)

    except Exception as exc:
        print_step(f"致命的エラー: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
