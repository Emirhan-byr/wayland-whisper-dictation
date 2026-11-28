"""Unit tests for SciPy-based WAV decoding in wayland-whisper-dictation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from scipy.io import wavfile

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import dictate  # noqa: E402


class TranscribeAudioTests(unittest.TestCase):
    """Verify transcribe_audio bypasses PyAV by decoding WAV via SciPy."""

    def test_transcribe_audio_reads_wav_as_float32_ndarray(self) -> None:
        """Read a real 16 kHz mono WAV via scipy and pass float32 ndarray to WhisperModel."""
        edge_samples = np.array([-32768, 0, 16384, 32767], dtype=np.int16)
        tone = (
            np.sin(2.0 * np.pi * 440.0 * np.arange(1600, dtype=np.float64) / 16000.0)
            * 12000.0
        ).astype(np.int16)
        samples = np.concatenate([edge_samples, tone])

        captured: dict[str, object] = {}

        class FakeWhisperModel:
            def __init__(
                self,
                model_size: str,
                device: str,
                compute_type: str,
                cpu_threads: int = 0,
            ) -> None:
                captured["init"] = (model_size, device, compute_type, cpu_threads)

            def transcribe(
                self,
                audio: object,
                *,
                language: str | None = None,
                beam_size: int = 5,
                vad_filter: bool = False,
            ) -> tuple[object, object]:
                captured["audio"] = audio
                captured["language"] = language
                captured["beam_size"] = beam_size
                captured["vad_filter"] = vad_filter
                segments = [
                    SimpleNamespace(text="Merhaba dünya,"),
                    SimpleNamespace(text=" şğüıöç "),
                ]
                info = SimpleNamespace(language="tr")
                return iter(segments), info

        wav_path = dictate.write_temp_wav(samples)
        try:
            config = dictate.DictationConfig(
                model_size="small",
                language="tr",
                device="cpu",
                compute_type="int8",
                cpu_threads=6,
                beam_size=3,
            )
            with mock.patch("faster_whisper.WhisperModel", FakeWhisperModel):
                transcript = dictate.transcribe_audio(wav_path, config)
        finally:
            wav_path.unlink(missing_ok=True)

        audio_arg = captured.get("audio")
        self.assertIsInstance(audio_arg, np.ndarray)
        assert isinstance(audio_arg, np.ndarray)
        self.assertEqual(audio_arg.dtype, np.float32)
        self.assertEqual(audio_arg.ndim, 1)
        self.assertEqual(audio_arg.shape, samples.shape)
        self.assertTrue(
            np.allclose(audio_arg, samples.astype(np.float32) / np.float32(32768.0))
        )
        self.assertEqual(captured.get("init"), ("small", "cpu", "int8", 6))
        self.assertEqual(captured.get("language"), "tr")
        self.assertEqual(captured.get("beam_size"), 3)
        self.assertIs(captured.get("vad_filter"), True)
        self.assertEqual(transcript, "Merhaba dünya, şğüıöç")

    def test_transcribe_audio_rejects_unexpected_sample_rate(self) -> None:
        """Fail fast with ValueError when WAV sample rate is not 16 kHz."""
        samples = np.zeros(4410, dtype=np.int16)
        with tempfile.NamedTemporaryFile(
            prefix="wayland-whisper-badrate-",
            suffix=".wav",
            dir="/tmp",
            delete=False,
        ) as tmp:
            wav_path = Path(tmp.name)

        try:
            wavfile.write(str(wav_path), 44100, samples)
            config = dictate.DictationConfig(
                model_size="small",
                language="tr",
                device="cpu",
                compute_type="int8",
            )
            with mock.patch("faster_whisper.WhisperModel") as model_cls:
                with self.assertRaises(ValueError):
                    dictate.transcribe_audio(wav_path, config)
                model_cls.assert_not_called()
        finally:
            wav_path.unlink(missing_ok=True)

    def test_transcribe_audio_resolves_auto_cpu_threads(self) -> None:
        """Pass resolved physical thread count when cpu_threads is 0 (auto)."""
        samples = np.zeros(1600, dtype=np.int16)
        captured: dict[str, int] = {}

        class FakeWhisperModel:
            def __init__(
                self,
                model_size: str,
                device: str,
                compute_type: str,
                cpu_threads: int = 0,
            ) -> None:
                captured["cpu_threads"] = cpu_threads

            def transcribe(
                self,
                audio: object,
                *,
                language: str | None = None,
                beam_size: int = 2,
                vad_filter: bool = False,
            ) -> tuple[object, object]:
                return iter([]), SimpleNamespace(language="en")

        wav_path = dictate.write_temp_wav(samples)
        try:
            config = dictate.DictationConfig(
                model_size="small",
                language=None,
                device="cpu",
                compute_type="int8",
                cpu_threads=0,
                beam_size=2,
            )
            with (
                mock.patch("faster_whisper.WhisperModel", FakeWhisperModel),
                mock.patch.object(dictate, "_resolve_cpu_threads", return_value=4) as mock_resolve,
            ):
                dictate.transcribe_audio(wav_path, config)
        finally:
            wav_path.unlink(missing_ok=True)

        mock_resolve.assert_called_once_with(0)
        self.assertEqual(captured.get("cpu_threads"), 4)


class RuntimeAndConfigTests(unittest.TestCase):
    """Verify XDG_RUNTIME_DIR handling, /tmp fallbacks, and default config values."""

    def test_runtime_dir_and_pid_file_use_xdg_runtime_dir(self) -> None:
        """Store PID lockfile and ephemeral WAV inside writable XDG_RUNTIME_DIR."""
        samples = np.zeros(1600, dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmpdir:
            runtime_path = Path(tmpdir)
            with mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": tmpdir}):
                self.assertEqual(dictate.get_runtime_dir(), runtime_path)
                self.assertEqual(dictate.get_pid_file(), runtime_path / "wayland-whisper.pid")

                wav_path = dictate.write_temp_wav(samples)
                self.assertEqual(wav_path.parent, runtime_path)
                self.assertEqual(stat.S_IMODE(wav_path.stat().st_mode), 0o600)

                dictate.acquire_pid_lock()
                pid_file = runtime_path / "wayland-whisper.pid"
                self.assertTrue(pid_file.exists())
                self.assertEqual(stat.S_IMODE(pid_file.stat().st_mode), 0o600)
                self.assertEqual(pid_file.read_text(encoding="utf-8").strip(), str(os.getpid()))

                dictate.release_pid_lock()
                self.assertFalse(pid_file.exists())

    def test_runtime_dir_and_pid_file_fallback_when_xdg_unset(self) -> None:
        """Fall back to /tmp and per-UID PID filename when XDG_RUNTIME_DIR is unset."""
        samples = np.zeros(1600, dtype=np.int16)
        cleaned_env = {k: v for k, v in os.environ.items() if k != "XDG_RUNTIME_DIR"}
        wav_path: Path | None = None
        with mock.patch.dict(os.environ, cleaned_env, clear=True):
            self.assertEqual(dictate.get_runtime_dir(), Path("/tmp"))
            self.assertEqual(
                dictate.get_pid_file(),
                Path(f"/tmp/wayland-whisper-{os.getuid()}.pid"),
            )
            try:
                wav_path = dictate.write_temp_wav(samples)
                self.assertEqual(wav_path.parent, Path("/tmp"))
                self.assertEqual(stat.S_IMODE(wav_path.stat().st_mode), 0o600)
            finally:
                if wav_path is not None:
                    wav_path.unlink(missing_ok=True)

    def test_default_config_uses_auto_language(self) -> None:
        """Default generated config and config.example.json enable auto language detection."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": tmpdir}):
                cfg = dictate.load_or_create_config()
                cfg_file = Path(tmpdir) / "wayland-whisper" / "config.json"
                raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

        self.assertEqual(raw_cfg["language"], "auto")
        self.assertEqual(raw_cfg["cpu_threads"], 0)
        self.assertEqual(raw_cfg["beam_size"], 2)
        expected = dictate.DictationConfig(
            model_size="small",
            language=None,
            device="cpu",
            compute_type="int8",
            cpu_threads=0,
            beam_size=2,
        )
        self.assertEqual(cfg, expected)

        example_path = Path(__file__).resolve().parents[1] / "config.example.json"
        self.assertEqual(dictate.load_or_create_config(example_path), expected)

    def test_write_temp_wav_unlinks_file_on_write_failure(self) -> None:
        """Delete orphaned temp WAV file if writing or chmod fails."""
        samples = np.zeros(1600, dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmpdir:
            runtime_path = Path(tmpdir)
            with mock.patch(
                "scipy.io.wavfile.write",
                side_effect=OSError("disk full"),
            ):
                with self.assertRaises(OSError):
                    dictate.write_temp_wav(samples, runtime_dir=runtime_path)
            self.assertEqual(list(runtime_path.iterdir()), [])

    def test_environment_check_requires_wayland_display(self) -> None:
        """Report failure when WAYLAND_DISPLAY is unset and succeed when active."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_dir = Path(tmpdir) / "cfg"
            run_dir = Path(tmpdir) / "run"
            run_dir.mkdir()
            base_env = {
                k: v
                for k, v in os.environ.items()
                if k != "WAYLAND_DISPLAY"
            }
            base_env["XDG_CONFIG_HOME"] = str(cfg_dir)
            base_env["XDG_RUNTIME_DIR"] = str(run_dir)

            with (
                mock.patch.object(
                    dictate.shutil,
                    "which",
                    side_effect=lambda name: f"/usr/bin/{name}",
                ),
                mock.patch(
                    "sounddevice.query_devices",
                    return_value=[{"max_input_channels": 2}],
                ),
            ):
                with mock.patch.dict(os.environ, base_env, clear=True):
                    self.assertEqual(dictate.run_environment_check(), 1)

                with mock.patch.dict(
                    os.environ,
                    {**base_env, "WAYLAND_DISPLAY": "wayland-0"},
                    clear=True,
                ):
                    self.assertEqual(dictate.run_environment_check(), 0)

    def test_import_does_not_load_heavy_dependencies(self) -> None:
        """Importing dictate keeps faster_whisper, numpy, scipy, and sounddevice unloaded."""
        probe = (
            "import sys; "
            f"sys.path.insert(0, {str(SRC_DIR)!r}); "
            "import dictate; "
            "heavy = ('faster_whisper', 'numpy', 'scipy', 'sounddevice'); "
            "loaded = [m for m in heavy if m in sys.modules]; "
            "assert not loaded, f'Unexpected heavy imports: {loaded}'"
        )
        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_is_dictation_process_requires_python_and_exact_script_name(self) -> None:
        """Accept only a Python executable running dictate.py, rejecting editors and -c."""
        cases = [
            (b"/home/user/.venv/bin/python\x00/home/user/src/dictate.py\x00", True),
            (b"/usr/bin/vim\x00src/dictate.py\x00", False),
            (b"/usr/bin/python3\x00-m\x00http.server\x00", False),
            (b"/usr/bin/python3\x00-c\x00print('dictate.py')\x00", False),
            (b"", False),
        ]
        for raw_cmdline, expected in cases:
            with (
                self.subTest(cmdline=raw_cmdline),
                mock.patch.object(dictate.os, "kill"),
                mock.patch.object(Path, "read_bytes", return_value=raw_cmdline),
            ):
                self.assertIs(dictate._is_dictation_process(12345), expected)

    def test_run_dictation_fails_fast_without_wayland_display(self) -> None:
        """Abort before recording or creating a lockfile when WAYLAND_DISPLAY is unset."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_file = Path(tmpdir) / "wayland-whisper.pid"
            cleaned_env = {k: v for k, v in os.environ.items() if k != "WAYLAND_DISPLAY"}
            notifications: list[str] = []

            with (
                mock.patch.dict(os.environ, cleaned_env, clear=True),
                mock.patch.object(
                    dictate,
                    "send_notification",
                    side_effect=lambda summary, *a, **kw: notifications.append(summary),
                ),
                mock.patch.object(dictate, "record_audio") as mock_record,
            ):
                rc = dictate.run_dictation(pid_file=pid_file)

            self.assertEqual(rc, 1)
            self.assertEqual(notifications, ["Dictation Error"])
            mock_record.assert_not_called()
            self.assertFalse(pid_file.exists())

    def test_config_validates_cpu_threads_and_beam_size(self) -> None:
        """Accept valid cpu_threads/beam_size bounds and reject bools or out-of-range values."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config.json"

            cfg_path.write_text(
                json.dumps({"cpu_threads": 0, "beam_size": 1}),
                encoding="utf-8",
            )
            boundary_cfg = dictate.load_or_create_config(cfg_path)
            self.assertEqual(boundary_cfg.cpu_threads, 0)
            self.assertEqual(boundary_cfg.beam_size, 1)

            for bad_threads in (True, False, -1, "4", 2.5, None):
                with self.subTest(cpu_threads=bad_threads):
                    cfg_path.write_text(
                        json.dumps({"cpu_threads": bad_threads}),
                        encoding="utf-8",
                    )
                    with self.assertRaises(ValueError):
                        dictate.load_or_create_config(cfg_path)

            for bad_beam in (True, False, 0, -2, "2", 1.5, None):
                with self.subTest(beam_size=bad_beam):
                    cfg_path.write_text(
                        json.dumps({"beam_size": bad_beam}),
                        encoding="utf-8",
                    )
                    with self.assertRaises(ValueError):
                        dictate.load_or_create_config(cfg_path)

    def test_resolve_cpu_threads_auto_and_override(self) -> None:
        """Auto-detect physical CPU cores (capped at 8) and preserve explicit overrides."""
        for override in (1, 6, 12):
            self.assertEqual(dictate._resolve_cpu_threads(override), override)

        with tempfile.TemporaryDirectory() as tmpdir:
            # 8 logical CPUs across 4 unique (package, core) pairs -> 4 physical cores
            cpu_root_4 = Path(tmpdir) / "cpu_4c_8t"
            for logical_idx in range(8):
                topo = cpu_root_4 / f"cpu{logical_idx}" / "topology"
                topo.mkdir(parents=True)
                (topo / "physical_package_id").write_text("0\n", encoding="utf-8")
                (topo / "core_id").write_text(f"{logical_idx % 4}\n", encoding="utf-8")
            self.assertEqual(dictate._resolve_cpu_threads(0, cpu_root=cpu_root_4), 4)

            # 24 logical CPUs across 12 unique (package, core) pairs -> capped at 8
            cpu_root_12 = Path(tmpdir) / "cpu_12c_24t"
            for logical_idx in range(24):
                topo = cpu_root_12 / f"cpu{logical_idx}" / "topology"
                topo.mkdir(parents=True)
                (topo / "physical_package_id").write_text("0\n", encoding="utf-8")
                (topo / "core_id").write_text(f"{logical_idx % 12}\n", encoding="utf-8")
            self.assertEqual(dictate._resolve_cpu_threads(0, cpu_root=cpu_root_12), 8)

            missing_root = Path(tmpdir) / "nonexistent"
            for logical_count, expected in (
                (1, 1),
                (4, 2),
                (16, 8),
                (32, 8),
                (None, 1),
            ):
                with (
                    self.subTest(logical_count=logical_count),
                    mock.patch.object(dictate.os, "cpu_count", return_value=logical_count),
                ):
                    self.assertEqual(
                        dictate._resolve_cpu_threads(0, cpu_root=missing_root),
                        expected,
                    )


if __name__ == "__main__":
    unittest.main()
