"""Unit tests for SciPy-based WAV decoding in wayland-whisper-dictation."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import time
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

    def test_transcribe_audio_uses_preloaded_model_without_reloading(self) -> None:
        """Use a preloaded model directly without instantiating WhisperModel again."""
        samples = np.zeros(1600, dtype=np.int16)
        captured: dict[str, object] = {}

        class FakePreloadedModel:
            def transcribe(
                self,
                audio: object,
                *,
                language: str | None = None,
                beam_size: int = 2,
                vad_filter: bool = False,
            ) -> tuple[object, object]:
                captured["audio"] = audio
                captured["language"] = language
                captured["beam_size"] = beam_size
                captured["vad_filter"] = vad_filter
                return iter([SimpleNamespace(text="preloaded ok")]), SimpleNamespace(language="en")

        wav_path = dictate.write_temp_wav(samples)
        try:
            config = dictate.DictationConfig(
                model_size="small",
                language="en",
                device="cpu",
                compute_type="int8",
                cpu_threads=0,
                beam_size=2,
            )
            preloaded = FakePreloadedModel()
            with mock.patch("faster_whisper.WhisperModel") as model_cls:
                transcript = dictate.transcribe_audio(wav_path, config, model=preloaded)
                model_cls.assert_not_called()
        finally:
            wav_path.unlink(missing_ok=True)

        audio_arg = captured.get("audio")
        self.assertIsInstance(audio_arg, np.ndarray)
        assert isinstance(audio_arg, np.ndarray)
        self.assertEqual(audio_arg.dtype, np.float32)
        self.assertEqual(captured.get("language"), "en")
        self.assertEqual(captured.get("beam_size"), 2)
        self.assertIs(captured.get("vad_filter"), True)
        self.assertEqual(transcript, "preloaded ok")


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


class ModelPreloadTests(unittest.TestCase):
    """Verify background WhisperModel preloading during recording."""

    def test_run_dictation_preloads_model_concurrently_and_passes_to_transcribe(self) -> None:
        """Start model loading during recording and pass the preloaded instance to transcribe_audio."""
        preload_started = threading.Event()
        created_models: list[object] = []
        notifications: list[str] = []
        copied_texts: list[str] = []
        transcribe_kwargs: list[dict[str, object]] = []

        class FakeWhisperModel:
            def __init__(
                self,
                model_size: str,
                device: str,
                compute_type: str,
                cpu_threads: int = 0,
            ) -> None:
                self.init_args = (model_size, device, compute_type, cpu_threads)
                preload_started.set()
                created_models.append(self)

            def transcribe(
                self,
                audio: object,
                *,
                language: str | None = None,
                beam_size: int = 2,
                vad_filter: bool = False,
            ) -> tuple[object, object]:
                return iter([SimpleNamespace(text="hello world")]), SimpleNamespace(language="en")

        def fake_record_audio(
            _state: dictate.RecorderState,
            on_ready: Callable[[], None] | None = None,
        ) -> np.ndarray:
            self.assertIsNotNone(on_ready)
            self.assertEqual(notifications, [])
            self.assertFalse(preload_started.is_set())
            assert on_ready is not None
            on_ready()
            self.assertEqual(notifications, ["Listening..."])
            self.assertTrue(
                preload_started.wait(timeout=2.0),
                "Background model preload did not start during recording",
            )
            return np.zeros(1600, dtype=np.int16)

        orig_transcribe = dictate.transcribe_audio

        def wrapped_transcribe(
            wav_path: Path,
            config: dictate.DictationConfig,
            model: object = None,
        ) -> str:
            transcribe_kwargs.append({"model": model})
            return orig_transcribe(wav_path, config, model=model)

        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            cfg_dir = Path(tmpdir) / "cfg"
            run_dir.mkdir()
            pid_file = run_dir / "wayland-whisper.pid"

            env = {
                **os.environ,
                "WAYLAND_DISPLAY": "wayland-0",
                "XDG_RUNTIME_DIR": str(run_dir),
                "XDG_CONFIG_HOME": str(cfg_dir),
            }

            cfg = dictate.DictationConfig(
                model_size="small",
                language=None,
                device="cpu",
                compute_type="int8",
                cpu_threads=0,
                beam_size=2,
            )
            self.assertTrue(dictate._ModelPreloader(cfg)._thread.daemon)

            with (
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch.object(
                    dictate.shutil,
                    "which",
                    side_effect=lambda name: f"/usr/bin/{name}",
                ),
                mock.patch.object(
                    dictate,
                    "send_notification",
                    side_effect=lambda summary, *a, **kw: notifications.append(summary),
                ),
                mock.patch.object(dictate, "record_audio", side_effect=fake_record_audio),
                mock.patch.object(
                    dictate,
                    "copy_to_clipboard",
                    side_effect=lambda text: copied_texts.append(text),
                ),
                mock.patch.object(dictate, "_resolve_cpu_threads", return_value=4),
                mock.patch("faster_whisper.WhisperModel", FakeWhisperModel),
                mock.patch.object(dictate, "transcribe_audio", side_effect=wrapped_transcribe),
            ):
                rc = dictate.run_dictation(pid_file=pid_file)

            self.assertEqual(rc, 0)
            self.assertFalse(pid_file.exists())

        self.assertEqual(len(created_models), 1)
        model_instance = created_models[0]
        self.assertEqual(getattr(model_instance, "init_args"), ("small", "cpu", "int8", 4))
        self.assertEqual(transcribe_kwargs, [{"model": model_instance}])
        self.assertEqual(copied_texts, ["hello world"])
        self.assertEqual(
            notifications,
            ["Listening...", "Transcribing...", "Copied to Clipboard (Ctrl+V)"],
        )

    def test_background_preload_exception_propagates_to_dictation_error(self) -> None:
        """Re-raise background model loading exceptions and report Dictation Error."""
        config = dictate.DictationConfig(
            model_size="small",
            language=None,
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
            beam_size=2,
        )
        with mock.patch("faster_whisper.WhisperModel", side_effect=RuntimeError("model load failed")):
            preloader = dictate.start_model_preload(config)
            with self.assertRaisesRegex(RuntimeError, "model load failed"):
                preloader.wait()

        notifications: list[tuple[str, str]] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            cfg_dir = Path(tmpdir) / "cfg"
            run_dir.mkdir()
            pid_file = run_dir / "wayland-whisper.pid"

            env = {
                **os.environ,
                "WAYLAND_DISPLAY": "wayland-0",
                "XDG_RUNTIME_DIR": str(run_dir),
                "XDG_CONFIG_HOME": str(cfg_dir),
            }

            def fake_record_audio(
                _state: dictate.RecorderState,
                on_ready: Callable[[], None] | None = None,
            ) -> np.ndarray:
                if on_ready is not None:
                    on_ready()
                return np.zeros(1600, dtype=np.int16)

            with (
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch.object(
                    dictate.shutil,
                    "which",
                    side_effect=lambda name: f"/usr/bin/{name}",
                ),
                mock.patch.object(
                    dictate,
                    "send_notification",
                    side_effect=lambda summary, body="", *a, **kw: notifications.append((summary, body)),
                ),
                mock.patch.object(
                    dictate,
                    "record_audio",
                    side_effect=fake_record_audio,
                ),
                mock.patch.object(dictate, "copy_to_clipboard") as mock_copy,
                mock.patch("faster_whisper.WhisperModel", side_effect=RuntimeError("model load boom")),
            ):
                rc = dictate.run_dictation(pid_file=pid_file)

            self.assertEqual(rc, 1)
            mock_copy.assert_not_called()
            self.assertFalse(pid_file.exists())
            self.assertEqual(list(run_dir.iterdir()), [])
            self.assertEqual(notifications[-1], ("Dictation Error", "model load boom"))

    def test_run_dictation_exits_immediately_without_waiting_on_abort_or_short_audio(self) -> None:
        """Do not join or block on background preloader when recording is aborted or too short."""
        for scenario in ("abort_requested", "short_audio"):
            with self.subTest(scenario=scenario):
                preload_started = threading.Event()
                release_loader = threading.Event()
                preload_finished = threading.Event()
                notifications: list[str] = []

                def blocking_model(*_args: object, **_kwargs: object) -> object:
                    preload_started.set()
                    release_loader.wait(timeout=5.0)
                    preload_finished.set()
                    return object()

                def fake_record_audio(
                    state: dictate.RecorderState,
                    on_ready: Callable[[], None] | None = None,
                ) -> None:
                    self.assertIsNotNone(on_ready)
                    self.assertEqual(notifications, [])
                    self.assertFalse(preload_started.is_set())
                    assert on_ready is not None
                    on_ready()
                    self.assertEqual(notifications, ["Listening..."])
                    self.assertTrue(preload_started.wait(timeout=2.0))
                    if scenario == "abort_requested":
                        state.abort_requested = True
                    return None

                with tempfile.TemporaryDirectory() as tmpdir:
                    run_dir = Path(tmpdir) / "run"
                    cfg_dir = Path(tmpdir) / "cfg"
                    run_dir.mkdir()
                    pid_file = run_dir / "wayland-whisper.pid"

                    env = {
                        **os.environ,
                        "WAYLAND_DISPLAY": "wayland-0",
                        "XDG_RUNTIME_DIR": str(run_dir),
                        "XDG_CONFIG_HOME": str(cfg_dir),
                    }

                    with (
                        mock.patch.dict(os.environ, env, clear=True),
                        mock.patch.object(
                            dictate.shutil,
                            "which",
                            side_effect=lambda name: f"/usr/bin/{name}",
                        ),
                        mock.patch.object(
                            dictate,
                            "send_notification",
                            side_effect=lambda summary, *a, **kw: notifications.append(summary),
                        ),
                        mock.patch.object(dictate, "record_audio", side_effect=fake_record_audio),
                        mock.patch.object(dictate, "transcribe_audio") as mock_transcribe,
                        mock.patch("faster_whisper.WhisperModel", side_effect=blocking_model),
                    ):
                        try:
                            t0 = time.monotonic()
                            rc = dictate.run_dictation(pid_file=pid_file)
                            elapsed = time.monotonic() - t0

                            self.assertEqual(rc, 0)
                            self.assertLess(elapsed, 0.5)
                            self.assertTrue(preload_started.is_set())
                            self.assertFalse(preload_finished.is_set())
                            mock_transcribe.assert_not_called()
                            self.assertFalse(pid_file.exists())
                            if scenario == "short_audio":
                                self.assertEqual(
                                    notifications,
                                    ["Listening...", "No audio recorded"],
                                )
                            else:
                                self.assertEqual(notifications, ["Listening..."])
                        finally:
                            release_loader.set()
                            preload_finished.wait(timeout=2.0)

    def test_record_audio_invokes_on_ready_only_after_input_stream_entered(self) -> None:
        """Invoke on_ready inside InputStream context and skip it if stream open fails."""
        events: list[str] = []
        captured_callback: list[object] = []

        class FakeInputStream:
            def __init__(self, **kwargs: object) -> None:
                events.append("stream_init")
                captured_callback.append(kwargs["callback"])

            def __enter__(self) -> FakeInputStream:
                events.append("stream_enter")
                return self

            def __exit__(self, *_exc: object) -> None:
                events.append("stream_exit")

        state = dictate.RecorderState()

        def on_ready() -> None:
            self.assertIn("stream_enter", events)
            self.assertNotIn("stream_exit", events)
            events.append("on_ready")
            cb = captured_callback[0]
            assert callable(cb)
            cb(np.ones((1600, 1), dtype=np.int16), 1600, None, None)
            state.stop_requested = True

        with mock.patch("sounddevice.InputStream", FakeInputStream):
            audio = dictate.record_audio(state, on_ready=on_ready)

        self.assertEqual(events, ["stream_init", "stream_enter", "on_ready", "stream_exit"])
        self.assertIsInstance(audio, np.ndarray)
        assert audio is not None
        self.assertEqual(audio.shape, (1600,))
        self.assertEqual(audio.dtype, np.int16)

        on_ready_called = False

        class FailingInputStream:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def __enter__(self) -> FailingInputStream:
                raise RuntimeError("mic unavailable")

            def __exit__(self, *_exc: object) -> None:
                pass

        def fail_on_ready() -> None:
            nonlocal on_ready_called
            on_ready_called = True

        with mock.patch("sounddevice.InputStream", FailingInputStream):
            with self.assertRaisesRegex(RuntimeError, "mic unavailable"):
                dictate.record_audio(dictate.RecorderState(), on_ready=fail_on_ready)
        self.assertFalse(on_ready_called)

    def test_run_dictation_opens_stream_before_notification_and_preload(self) -> None:
        """Open InputStream before emitting Listening... notification or starting model preload."""
        events: list[str] = []
        captured_callback: list[object] = []
        captured_state: list[dictate.RecorderState] = []
        orig_register = dictate.register_signal_handlers

        class FakeInputStream:
            def __init__(self, **kwargs: object) -> None:
                captured_callback.append(kwargs["callback"])

            def __enter__(self) -> FakeInputStream:
                events.append("stream_enter")
                return self

            def __exit__(self, *_exc: object) -> None:
                events.append("stream_exit")

        class FakePreloader:
            def wait(self, abort_check: Callable[[], bool] | None = None) -> object:
                events.append("preload_wait")
                assert abort_check is not None and not abort_check()
                return object()

        def tracking_register(state: dictate.RecorderState) -> None:
            captured_state.append(state)
            orig_register(state)

        def tracking_notify(summary: str, *_args: object, **_kwargs: object) -> None:
            events.append(f"notify:{summary}")

        def tracking_preload(_config: dictate.DictationConfig) -> FakePreloader:
            events.append("preload_start")
            cb = captured_callback[0]
            assert callable(cb)
            cb(np.ones((1600, 1), dtype=np.int16), 1600, None, None)
            captured_state[0].stop_requested = True
            return FakePreloader()

        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            cfg_dir = Path(tmpdir) / "cfg"
            run_dir.mkdir()
            pid_file = run_dir / "wayland-whisper.pid"
            env = {
                **os.environ,
                "WAYLAND_DISPLAY": "wayland-0",
                "XDG_RUNTIME_DIR": str(run_dir),
                "XDG_CONFIG_HOME": str(cfg_dir),
            }

            with (
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch.object(
                    dictate.shutil,
                    "which",
                    side_effect=lambda name: f"/usr/bin/{name}",
                ),
                mock.patch.object(
                    dictate,
                    "register_signal_handlers",
                    side_effect=tracking_register,
                ),
                mock.patch("sounddevice.InputStream", FakeInputStream),
                mock.patch.object(dictate, "send_notification", side_effect=tracking_notify),
                mock.patch.object(dictate, "start_model_preload", side_effect=tracking_preload),
                mock.patch.object(dictate, "transcribe_audio", return_value="hello"),
                mock.patch.object(dictate, "copy_to_clipboard"),
            ):
                rc = dictate.run_dictation(pid_file=pid_file)

            self.assertEqual(rc, 0)
            self.assertEqual(
                events[:4],
                ["stream_enter", "notify:Listening...", "preload_start", "stream_exit"],
            )
            self.assertFalse(pid_file.exists())

    def test_preloader_wait_respects_abort_request(self) -> None:
        """Return None promptly when abort_check becomes True directly or in run_dictation."""
        config = dictate.DictationConfig(
            model_size="small",
            language=None,
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
            beam_size=2,
        )

        # Direct preloader.wait() checks (immediate abort and mid-wait abort)
        preload_started = threading.Event()
        release_loader = threading.Event()
        preload_finished = threading.Event()

        def blocking_model(*_args: object, **_kwargs: object) -> object:
            preload_started.set()
            release_loader.wait(timeout=5.0)
            preload_finished.set()
            return object()

        with mock.patch("faster_whisper.WhisperModel", side_effect=blocking_model):
            preloader = dictate.start_model_preload(config)
            try:
                self.assertTrue(preload_started.wait(timeout=2.0))

                t0 = time.monotonic()
                self.assertIsNone(preloader.wait(abort_check=lambda: True))
                self.assertLess(time.monotonic() - t0, 0.2)

                abort_event = threading.Event()
                timer = threading.Timer(0.05, abort_event.set)
                timer.start()
                try:
                    t1 = time.monotonic()
                    self.assertIsNone(preloader.wait(abort_check=abort_event.is_set))
                    self.assertLess(time.monotonic() - t1, 0.5)
                    self.assertFalse(preload_finished.is_set())
                finally:
                    timer.cancel()
            finally:
                release_loader.set()
                preload_finished.wait(timeout=2.0)

        # End-to-end run_dictation abort while waiting for preloader
        e2e_started = threading.Event()
        e2e_release = threading.Event()
        e2e_finished = threading.Event()
        captured_state: list[dictate.RecorderState] = []

        def blocking_e2e_model(*_args: object, **_kwargs: object) -> object:
            e2e_started.set()
            e2e_release.wait(timeout=5.0)
            e2e_finished.set()
            return object()

        def fake_record_audio(
            state: dictate.RecorderState,
            on_ready: Callable[[], None] | None = None,
        ) -> np.ndarray:
            captured_state.append(state)
            if on_ready is not None:
                on_ready()
            self.assertTrue(e2e_started.wait(timeout=2.0))
            return np.zeros(1600, dtype=np.int16)

        def abort_on_transcribing(summary: str, *_args: object, **_kwargs: object) -> None:
            if summary == "Transcribing...":
                captured_state[0].abort_requested = True

        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            cfg_dir = Path(tmpdir) / "cfg"
            run_dir.mkdir()
            pid_file = run_dir / "wayland-whisper.pid"
            env = {
                **os.environ,
                "WAYLAND_DISPLAY": "wayland-0",
                "XDG_RUNTIME_DIR": str(run_dir),
                "XDG_CONFIG_HOME": str(cfg_dir),
            }

            with (
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch.object(
                    dictate.shutil,
                    "which",
                    side_effect=lambda name: f"/usr/bin/{name}",
                ),
                mock.patch.object(
                    dictate,
                    "send_notification",
                    side_effect=abort_on_transcribing,
                ),
                mock.patch.object(dictate, "record_audio", side_effect=fake_record_audio),
                mock.patch.object(dictate, "transcribe_audio") as mock_transcribe,
                mock.patch.object(dictate, "copy_to_clipboard") as mock_copy,
                mock.patch("faster_whisper.WhisperModel", side_effect=blocking_e2e_model),
            ):
                try:
                    t2 = time.monotonic()
                    rc = dictate.run_dictation(pid_file=pid_file)
                    elapsed = time.monotonic() - t2

                    self.assertEqual(rc, 0)
                    self.assertLess(elapsed, 0.5)
                    self.assertFalse(e2e_finished.is_set())
                    mock_transcribe.assert_not_called()
                    mock_copy.assert_not_called()
                    self.assertEqual(list(run_dir.iterdir()), [])
                finally:
                    e2e_release.set()
                    e2e_finished.wait(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
