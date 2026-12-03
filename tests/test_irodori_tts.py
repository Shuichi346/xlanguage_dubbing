from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from xlanguage_dubbing import config, irodori_tts
from xlanguage_dubbing.core import pipeline
from xlanguage_dubbing.core.models import Segment, TtsMeta
from xlanguage_dubbing.servers import health
from xlanguage_dubbing.tts.reference import SpeakerReferenceCache
from xlanguage_dubbing.utils import PipelineError


class _AudioResponse:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        return b"RIFF" + (b"\0" * 256)


class _Progress:
    def __init__(self) -> None:
        self.steps = []
        self.artifacts = []

    def set_step(self, *args) -> None:
        self.steps.append(args)

    def set_artifact(self, *args) -> None:
        self.artifacts.append(args)

    def save(self) -> None:
        pass


class _ReferenceCache(SpeakerReferenceCache):
    def __init__(self, root: Path) -> None:
        super().__init__(root, "irodori")
        self.paths = {}
        for speaker in "ABC":
            path = root / f"{speaker}.pt"
            path.write_bytes(b"latent")
            self.paths[speaker] = path.resolve()

    def get_irodori_speaker_reference_latent_path(self, speaker_id: str):
        return self.paths.get(speaker_id)

    def get_irodori_speaker_reference_duration(self, speaker_id: str) -> float:
        return 120.0


def _segments(speakers: str) -> list[Segment]:
    return [
        Segment(
            idx=index,
            start=float(index - 1),
            end=float(index),
            text_src=f"source {index}",
            text_tgt=f"セリフ {index}",
            speaker_id=speaker,
        )
        for index, speaker in enumerate(speakers, start=1)
    ]


class IrodoriTtsTests(unittest.TestCase):
    def test_segment_generation_passes_the_cached_speaker_latent(self) -> None:
        synthesize_calls = []

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reference_cache = _ReferenceCache(root)

            def fake_synthesize(**kwargs):
                synthesize_calls.append(kwargs)
                kwargs["out_audio"].write_bytes(b"RIFF" + (b"\0" * 256))

            def fake_convert(_input_path, output_path):
                output_path.write_bytes(b"flac")

            with (
                mock.patch.object(
                    irodori_tts,
                    "irodori_tts_synthesize",
                    side_effect=fake_synthesize,
                ),
                mock.patch.object(
                    irodori_tts,
                    "_convert_to_flac",
                    side_effect=fake_convert,
                ),
                mock.patch.object(
                    irodori_tts,
                    "ffprobe_duration_sec",
                    return_value=1.0,
                ),
            ):
                for segno, speaker in enumerate("AAB", start=1):
                    irodori_tts.generate_segment_tts_irodori(
                        Segment(
                            idx=segno,
                            start=float(segno - 1),
                            end=float(segno),
                            text_src="source",
                            text_tgt="セリフ",
                            speaker_id=speaker,
                        ),
                        root / f"seg_{segno:05d}",
                        reference_cache,
                        segno=segno,
                    )

        self.assertEqual(
            [call["ref_latent_path"] for call in synthesize_calls],
            [
                reference_cache.paths["A"],
                reference_cache.paths["A"],
                reference_cache.paths["B"],
            ],
        )

    def test_generated_server_script_uses_the_same_fp32_codec_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "start_servers.sh"
            with (
                mock.patch.object(health, "_is_irodori_tts", return_value=True),
                mock.patch.multiple(health, IRODORI_TTS_NUM_STEPS=4,
                                    IRODORI_TTS_SERVER_HOST="127.0.0.1", IRODORI_TTS_API_KEY=""),
                mock.patch.object(
                    health,
                    "IRODORI_CODEC_REPO",
                    "Aratako/Semantic-DACVAE-Japanese-32dim",
                ),
            ):
                health.generate_start_script(output_path)

            script = output_path.read_text(encoding="utf-8")

        self.assertIn(
            "export IRODORI_CODEC_REPO=Aratako/Semantic-DACVAE-Japanese-32dim",
            script,
        )
        self.assertIn("export IRODORI_CODEC_PRECISION=fp32", script)
        self.assertIn("export IRODORI_CODEC_DETERMINISTIC_ENCODE=true", script)
        self.assertIn(f"export IRODORI_HF_CHECKPOINT={health.IRODORI_HF_CHECKPOINT}", script)
        self.assertIn("export IRODORI_DEFAULT_NUM_STEPS=4", script)
        self.assertIn("export IRODORI_CHECKPOINT=''", script)

    def test_speech_payload_uses_ref_latent_exclusively(self) -> None:
        captured_requests = []

        def fake_urlopen(request, *, timeout):
            captured_requests.append((request, timeout))
            return _AudioResponse()

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_path = root / "output.wav"
            latent_path = root / "speaker.pt"
            latent_path.write_bytes(b"latent")

            with (
                mock.patch.object(irodori_tts, "ensure_irodori_tts_server"),
                mock.patch.object(
                    irodori_tts.urllib.request,
                    "urlopen",
                    side_effect=fake_urlopen,
                ),
                mock.patch.multiple(
                    config, IRODORI_HF_CHECKPOINT="Aratako/Irodori-TTS-v4.1-Small-MF",
                    IRODORI_TTS_NUM_STEPS=4, IRODORI_TTS_T_SCHEDULE_MODE="sway",
                ),
            ):
                irodori_tts.irodori_tts_synthesize(
                    text="テストです。",
                    out_audio=output_path,
                    ref_latent_path=latent_path,
                )

        self.assertEqual(len(captured_requests), 1)
        payload = json.loads(captured_requests[0][0].data.decode("utf-8"))
        options = payload["irodori"]
        self.assertEqual(options["ref_latent"], str(latent_path))
        for forbidden_key in (
            "ref_wav",
            "ref_wavs",
            "ref_latents",
            "caption",
            "style_prompt",
            "seconds",
            "t_schedule_mode",
            "sway_coeff",
            "cfg_scale_text",
            "cfg_scale_speaker",
        ):
            self.assertNotIn(forbidden_key, options)
            self.assertNotIn(forbidden_key, payload)
        self.assertEqual(options["num_steps"], 4)

    def test_explicit_rf_checkpoint_keeps_legacy_sampling_controls(self) -> None:
        with mock.patch.multiple(
            config, IRODORI_HF_CHECKPOINT="Aratako/Irodori-TTS-v4-Small",
            IRODORI_TTS_NUM_STEPS=8, IRODORI_TTS_T_SCHEDULE_MODE="sway",
            IRODORI_TTS_SWAY_COEFF=-1.0,
        ):
            self.assertEqual(config.irodori_sampling_options(), {
                "num_steps": 8, "t_schedule_mode": "sway", "sway_coeff": -1.0,
            })

    def test_running_old_server_is_rejected_without_starting_another(self) -> None:
        with (
            mock.patch.object(irodori_tts, "_SERVER_READY", False),
            mock.patch.object(irodori_tts, "IRODORI_HF_CHECKPOINT",
                              "Aratako/Irodori-TTS-v4.1-Small-MF"),
            mock.patch.object(irodori_tts, "_request_json", return_value={
                "model": {"hf_checkpoint": "Aratako/Irodori-TTS-v4-Small"},
            }),
            mock.patch.object(irodori_tts.subprocess, "Popen") as start,
            self.assertRaisesRegex(PipelineError, "モデル設定が一致"),
        ):
            irodori_tts.ensure_irodori_tts_server()
        start.assert_not_called()

    def test_non_loopback_bind_requires_an_explicit_nonempty_key(self) -> None:
        for host in ("127.0.0.1", "127.1.2.3", "::1", "[::1]", "localhost"):
            health.validate_irodori_bind(host, "")
        for host in ("0.0.0.0", "::", "192.168.1.10", "server.local", ""):
            with self.subTest(host=host):
                for key in ("", " "):
                    with self.assertRaisesRegex(PipelineError, "API_KEY"):
                        health.validate_irodori_bind(host, key)
                health.validate_irodori_bind(host, "explicit-test-key")

    def test_generated_script_round_trips_shell_characters_and_authentication(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            server = root / "server's $(touch directory-injected)"
            server.mkdir()
            binary = root / "bin"
            binary.mkdir()
            uv = binary / "uv"
            uv.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "print(json.dumps({'key': os.environ['IRODORI_API_KEY'], "
                "'cwd': os.getcwd(), 'args': sys.argv[1:]}))\n",
                encoding="utf-8",
            )
            uv.chmod(0o700)
            key = "test' key $(touch key-injected) \"$HOME\""
            script = root / "start_servers.sh"
            script.write_text("old launcher")
            script.chmod(0o755)
            with (
                mock.patch.object(health, "_is_irodori_tts", return_value=True),
                mock.patch.multiple(
                    health, IRODORI_TTS_DIR=server, IRODORI_TTS_SERVER_HOST="0.0.0.0",
                    IRODORI_TTS_SERVER_PORT=8088, IRODORI_TTS_API_KEY=key,
                ),
            ):
                health.generate_start_script(script)
            self.assertEqual(script.stat().st_mode & 0o777, 0o700)
            self.assertIn("export IRODORI_API_KEY=" + shlex.quote(key), script.read_text())
            result = subprocess.run(
                ["bash", str(script)], cwd=root,
                env={**os.environ, "PATH": str(binary) + os.pathsep + os.environ.get("PATH", "")},
                capture_output=True, text=True, check=True, timeout=10,
            )
            observed = json.loads(result.stdout)
            self.assertEqual(observed["key"], key)
            self.assertEqual(observed["cwd"], str(server.resolve()))
            self.assertEqual(observed["args"][-4:], ["--host", "0.0.0.0", "--port", "8088"])
            self.assertFalse((server / "key-injected").exists())
            self.assertFalse((root / "directory-injected").exists())

    def test_manual_loopback_start_unsets_unconfigured_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            binary = root / "bin"
            binary.mkdir()
            uv = binary / "uv"
            uv.write_text('#!/bin/sh\n[ "${IRODORI_API_KEY+x}" != x ]\n')
            uv.chmod(0o700)
            script = root / "start.sh"
            with (
                mock.patch.object(health, "_is_irodori_tts", return_value=True),
                mock.patch.multiple(health, IRODORI_TTS_DIR=root,
                                    IRODORI_TTS_SERVER_HOST="127.0.0.1", IRODORI_TTS_API_KEY=""),
            ):
                health.generate_start_script(script)
            result = subprocess.run(
                [str(script)], env={**os.environ, "PATH": f"{binary}:/usr/bin:/bin",
                                    "IRODORI_API_KEY": "unrelated-old-key"},
                capture_output=True, text=True, check=False, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_manual_start_rejects_unprotected_external_bind_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            script = Path(temporary_directory) / "start.sh"
            with (
                mock.patch.object(health, "_is_irodori_tts", return_value=True),
                mock.patch.multiple(health, IRODORI_TTS_SERVER_HOST="0.0.0.0", IRODORI_TTS_API_KEY=""),
                self.assertRaisesRegex(PipelineError, "API_KEY"),
            ):
                health.generate_start_script(script)
            self.assertFalse(script.exists())

    def test_auto_start_env_and_client_use_the_same_selected_key(self) -> None:
        with (
            mock.patch.dict(os.environ, {"IRODORI_API_KEY": "unrelated-old-key", "VIRTUAL_ENV": "old"}),
            mock.patch.object(irodori_tts, "IRODORI_TTS_API_KEY", "selected-test-key"),
        ):
            self.assertEqual(irodori_tts._server_env()["IRODORI_API_KEY"], "selected-test-key")
            self.assertNotIn("VIRTUAL_ENV", irodori_tts._server_env())
            self.assertEqual(irodori_tts._auth_headers(), {"Authorization": "Bearer selected-test-key"})
        with (
            mock.patch.dict(os.environ, {"IRODORI_API_KEY": "unrelated-old-key"}),
            mock.patch.object(irodori_tts, "IRODORI_TTS_API_KEY", ""),
        ):
            self.assertNotIn("IRODORI_API_KEY", irodori_tts._server_env())
            self.assertEqual(irodori_tts._auth_headers(), {})

    def test_auto_start_rejects_unprotected_custom_host_arguments(self) -> None:
        for arguments in (["--host", "0.0.0.0"], ["--host=::"]):
            with tempfile.TemporaryDirectory() as temporary_directory:
                with (
                    mock.patch.multiple(
                        irodori_tts, _SERVER_READY=False, IRODORI_TTS_AUTO_START=True,
                        IRODORI_TTS_SERVER_HOST="127.0.0.1", IRODORI_TTS_API_KEY="",
                        IRODORI_TTS_DIR=Path(temporary_directory),
                    ),
                    mock.patch.object(irodori_tts, "_request_json", side_effect=OSError("not running")),
                    mock.patch.object(irodori_tts, "_select_start_command", return_value=["python", *arguments]),
                    mock.patch.object(irodori_tts.subprocess, "Popen") as start,
                    self.assertRaisesRegex(PipelineError, "API_KEY"),
                ):
                    irodori_tts.ensure_irodori_tts_server()
                start.assert_not_called()

    def test_externally_managed_server_is_used_without_starting_or_stopping_it(self) -> None:
        with (
            mock.patch.object(irodori_tts, "_SERVER_READY", False),
            mock.patch.object(irodori_tts, "_request_json", return_value={
                "model": {"hf_checkpoint": irodori_tts.IRODORI_HF_CHECKPOINT},
            }),
            mock.patch.object(irodori_tts.subprocess, "Popen") as start,
            mock.patch.object(irodori_tts, "_stop_spawned_server") as stop,
        ):
            irodori_tts.ensure_irodori_tts_server()
        start.assert_not_called()
        stop.assert_not_called()

    def test_pipeline_releases_owned_server_on_startup_and_generation_failure(self) -> None:
        for startup_failure in (True, False):
            with (
                mock.patch.object(
                    irodori_tts, "ensure_irodori_tts_server",
                    side_effect=PipelineError("startup") if startup_failure else None,
                ),
                mock.patch.object(pipeline, "_run_tts_loop", side_effect=PipelineError("generation")),
                mock.patch.object(irodori_tts, "release_irodori_tts_server") as release,
                self.assertRaises(PipelineError),
            ):
                pipeline._run_tts_irodori([], Path("unused-audio"), Path("unused-work"),
                                          _Progress(), mock.Mock())
            release.assert_called_once()

    def test_ababcabc_generation_order_and_speaker_latent_reuse(self) -> None:
        calls = []

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            segment_audio_dir = root / "seg_audio"
            segment_audio_dir.mkdir()
            work_dir = root / "work"
            work_dir.mkdir()
            reference_cache = _ReferenceCache(root)

            def fake_generate(seg, output_stub, cache, *, segno):
                calls.append(
                    (
                        segno,
                        seg.speaker_id,
                        output_stub.name,
                        cache.get_irodori_speaker_reference_latent_path(
                            seg.speaker_id
                        ),
                    )
                )
                output = output_stub.with_suffix(".flac")
                sf.write(output, np.zeros((config.TTS_SAMPLE_RATE // 10, config.TTS_CHANNELS)),
                         config.TTS_SAMPLE_RATE, format="FLAC")
                return TtsMeta(segno, str(output), 0.1)

            with (
                mock.patch.object(irodori_tts, "ensure_irodori_tts_server"),
                mock.patch.object(
                    irodori_tts,
                    "generate_segment_tts_irodori",
                    side_effect=fake_generate,
                ),
            ):
                pipeline._run_tts_irodori(
                    _segments("ABABCABC"),
                    segment_audio_dir,
                    work_dir,
                    _Progress(),
                    reference_cache,
                )

        self.assertEqual([item[1] for item in calls], list("ABABCABC"))
        self.assertEqual([item[0] for item in calls], list(range(1, 9)))
        self.assertEqual(
            [item[2] for item in calls],
            [f"seg_{index:05d}" for index in range(1, 9)],
        )
        for speaker in "ABC":
            paths = {item[3] for item in calls if item[1] == speaker}
            self.assertEqual(paths, {reference_cache.paths[speaker]})


if __name__ == "__main__":
    unittest.main()
