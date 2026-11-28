#!/usr/bin/env python3
"""Offline, minimal-footprint voice dictation toggle engine for Wayland.

Workflow:
1. First invocation acquires a ``0600`` PID lockfile in ``$XDG_RUNTIME_DIR``
   (falling back to ``/tmp/wayland-whisper-<uid>.pid`` when unset), captures
   16 kHz mono audio via PortAudio (``sounddevice``), shows a synchronous
   GNOME/Wayland ``"Listening..."`` notification, and preloads the
   ``faster-whisper`` model in a background daemon thread while recording.
2. Second invocation detects the running PID, validates it, sends ``SIGUSR1``,
   and exits immediately.
3. The first process handles ``SIGUSR1``, stops recording cleanly, writes an
   ephemeral ``0600`` WAV file in ``$XDG_RUNTIME_DIR`` (RAM-backed ``tmpfs`` when
   available, falling back to ``/tmp``), transcribes offline with the preloaded
   ``faster-whisper`` model, copies UTF-8 text to the Wayland clipboard via
   ``wl-copy``, removes temporary files, and updates the notification banner.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import sounddevice as sd

SAMPLE_RATE = 16000
CHANNELS = 1
MIN_AUDIO_SECONDS = 0.1
NOTIFY_APP_NAME = "Wayland Whisper"
NOTIFY_SYNC_HINT = "string:x-canonical-private-synchronous:wayland-whisper"
SUBPROCESS_TIMEOUT_SECONDS = 5

DEFAULT_CONFIG: dict[str, Any] = {
    "model_size": "small",
    "language": "auto",
    "device": "cpu",
    "compute_type": "int8",
    "cpu_threads": 0,
    "beam_size": 2,
}

logger = logging.getLogger("wayland_whisper")


@dataclass(frozen=True)
class DictationConfig:
    """Validated runtime configuration for offline Whisper transcription."""

    model_size: str
    language: str | None
    device: str
    compute_type: str
    cpu_threads: int = 0
    beam_size: int = 2


@dataclass
class RecorderState:
    """Lock-free state flags updated asynchronously by POSIX signal handlers."""

    stop_requested: bool = False
    abort_requested: bool = False


class LockExistsError(RuntimeError):
    """Raised when an active PID lockfile already exists."""


def configure_logging(verbose: bool = False) -> None:
    """Configure structured stderr logging for CLI and desktop shortcut runs."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_config_path(override: Path | None = None) -> Path:
    """Return the active config file path, honoring ``XDG_CONFIG_HOME``."""
    if override is not None:
        return override.expanduser()
    xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base_dir = Path(xdg_config).expanduser() if xdg_config else (Path.home() / ".config")
    return base_dir / "wayland-whisper" / "config.json"


def _valid_xdg_runtime_dir() -> Path | None:
    """Return a writable ``XDG_RUNTIME_DIR`` path if set and accessible, else None."""
    raw = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    if candidate.is_dir() and os.access(candidate, os.W_OK | os.X_OK):
        return candidate
    return None


def get_runtime_dir() -> Path:
    """Return ``XDG_RUNTIME_DIR`` when writable (RAM ``tmpfs``), else ``/tmp``."""
    return _valid_xdg_runtime_dir() or Path("/tmp")


def get_pid_file() -> Path:
    """Return the PID lockfile path in ``XDG_RUNTIME_DIR`` or per-UID ``/tmp`` fallback."""
    runtime_dir = _valid_xdg_runtime_dir()
    if runtime_dir is not None and runtime_dir != Path("/tmp"):
        return runtime_dir / "wayland-whisper.pid"
    return Path(f"/tmp/wayland-whisper-{os.getuid()}.pid")


def _require_non_empty_str(data: dict[str, Any], key: str) -> str:
    """Validate that a configuration field is a non-empty string."""
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Configuration field '{key}' must be a non-empty string.")
    return value.strip()


def _require_int(data: dict[str, Any], key: str, *, minimum: int) -> int:
    """Validate that a configuration field is an integer >= ``minimum`` (excluding bools)."""
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(
            f"Configuration field '{key}' must be an integer >= {minimum}."
        )
    return value


def _normalize_language(raw_language: Any) -> str | None:
    """Normalize language code; ``None``, empty string, or ``'auto'`` yields auto-detect."""
    if raw_language is None:
        return None
    if not isinstance(raw_language, str):
        raise ValueError("Configuration field 'language' must be a string or null.")
    cleaned = raw_language.strip()
    if not cleaned or cleaned.lower() == "auto":
        return None
    return cleaned


def load_or_create_config(config_path: Path | None = None) -> DictationConfig:
    """Load configuration from JSON, auto-creating defaults on first run."""
    target = get_config_path(config_path)

    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(DEFAULT_CONFIG, indent=2) + "\n", encoding="utf-8")
        logger.info("Created default configuration at %s", target)
        raw_data = dict(DEFAULT_CONFIG)
    else:
        try:
            loaded = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in configuration file {target}: {exc}") from exc

        if not isinstance(loaded, dict):
            raise ValueError(f"Configuration file {target} must contain a JSON object.")

        # Ignore documentation metadata keys such as "_documentation".
        user_fields = {k: v for k, v in loaded.items() if not str(k).startswith("_")}
        raw_data = {**DEFAULT_CONFIG, **user_fields}

    return DictationConfig(
        model_size=_require_non_empty_str(raw_data, "model_size"),
        language=_normalize_language(raw_data.get("language")),
        device=_require_non_empty_str(raw_data, "device"),
        compute_type=_require_non_empty_str(raw_data, "compute_type"),
        cpu_threads=_require_int(raw_data, "cpu_threads", minimum=0),
        beam_size=_require_int(raw_data, "beam_size", minimum=1),
    )


def send_notification(
    summary: str,
    body: str = "",
    *,
    urgency: str = "normal",
    icon: str | None = None,
) -> None:
    """Send a synchronous, transient desktop notification via ``notify-send``.

    Uses ``x-canonical-private-synchronous`` so sequential status updates
    replace the previous banner instead of stacking up in GNOME's tray.
    """
    if shutil.which("notify-send") is None:
        logger.warning("notify-send not found; skipping notification: %s", summary)
        return

    cmd = [
        "notify-send",
        "-a",
        NOTIFY_APP_NAME,
        "-u",
        urgency,
        "-h",
        NOTIFY_SYNC_HINT,
        "-h",
        "boolean:transient:true",
    ]
    if icon:
        cmd.extend(["-i", icon])
    cmd.extend(["--", summary])
    if body:
        cmd.append(body)

    try:
        subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Failed to deliver notification '%s': %s", summary, exc)


def copy_to_clipboard(text: str) -> None:
    """Copy UTF-8 text to the Wayland clipboard via ``wl-copy``.

    ``stdout`` and ``stderr`` are redirected to ``DEVNULL`` because ``wl-copy``
    forks a background helper to serve Wayland paste requests; capturing pipes
    would block until paste or timeout.
    """
    if shutil.which("wl-copy") is None:
        raise RuntimeError("Required binary 'wl-copy' was not found on PATH.")

    try:
        subprocess.run(
            ["wl-copy", "--type", "text/plain;charset=utf-8"],
            input=text.encode("utf-8"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Timed out while copying text to Wayland clipboard.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"wl-copy exited with status {exc.returncode}.") from exc


def _read_pid_file_no_follow(pid_file: Path) -> str | None:
    """Read a PID file without following symlinks; return None if missing."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(pid_file), flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise RuntimeError(f"Unsafe or unreadable PID file {pid_file}: {exc}") from exc

    try:
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError as exc:
        raise RuntimeError(f"Failed reading PID file {pid_file}: {exc}") from exc


def _is_dictation_process(pid: int) -> bool:
    """Verify ``pid`` is a live process running this dictation engine."""
    if pid <= 0:
        return False

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return False

    cmdline_path = Path(f"/proc/{pid}/cmdline")
    try:
        raw_cmdline = cmdline_path.read_bytes()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False

    args = [arg for arg in raw_cmdline.decode("utf-8", errors="replace").split("\0") if arg]
    if len(args) < 2:
        return False
    is_python = "python" in Path(args[0]).name.lower()
    has_script = any(Path(arg).name == "dictate.py" for arg in args[1:])
    return is_python and has_script


def signal_running_instance(pid_file: Path | None = None) -> bool:
    """If an active dictation process holds ``pid_file``, send ``SIGUSR1`` and return True.

    Stale or invalid PID files (e.g., after a crash or PID reuse) are cleaned up
    automatically and return False so a fresh recording can start.
    """
    resolved = pid_file if pid_file is not None else get_pid_file()
    if resolved.is_symlink():
        logger.warning("Removing unexpected symlink at PID file path %s", resolved)
        resolved.unlink(missing_ok=True)
        return False

    raw_pid = _read_pid_file_no_follow(resolved)
    if raw_pid is None:
        return False

    # Close the tiny race window between O_CREAT|O_EXCL and writing the PID bytes.
    if not raw_pid:
        time.sleep(0.05)
        raw_pid = _read_pid_file_no_follow(resolved)
        if not raw_pid:
            logger.warning("Cleaning up empty stale PID file %s", resolved)
            resolved.unlink(missing_ok=True)
            return False

    try:
        pid = int(raw_pid)
    except ValueError:
        logger.warning("Cleaning up corrupt PID file %s", resolved)
        resolved.unlink(missing_ok=True)
        return False

    if not _is_dictation_process(pid):
        logger.info("Removing stale PID file %s (PID %d is not active)", resolved, pid)
        resolved.unlink(missing_ok=True)
        return False

    try:
        os.kill(pid, signal.SIGUSR1)
    except ProcessLookupError:
        logger.info("Process %d exited before SIGUSR1 delivery; cleaning up PID file.", pid)
        resolved.unlink(missing_ok=True)
        return False

    logger.info("Sent SIGUSR1 to active dictation process (PID %d)", pid)
    return True


def acquire_pid_lock(pid_file: Path | None = None) -> None:
    """Atomically create a ``0600`` PID lockfile without following symlinks."""
    resolved = pid_file if pid_file is not None else get_pid_file()
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(resolved), flags, 0o600)
    except FileExistsError as exc:
        raise LockExistsError(f"PID lockfile already exists at {resolved}") from exc

    try:
        payload = f"{os.getpid()}\n".encode("ascii")
        os.write(fd, payload)
    finally:
        os.close(fd)

    logger.debug("Acquired PID lockfile %s (PID %d)", resolved, os.getpid())


def release_pid_lock(pid_file: Path | None = None) -> None:
    """Remove ``pid_file`` only if it is owned by the current process."""
    resolved = pid_file if pid_file is not None else get_pid_file()
    if resolved.is_symlink():
        return

    try:
        raw_pid = _read_pid_file_no_follow(resolved)
    except RuntimeError:
        return

    if raw_pid == str(os.getpid()):
        resolved.unlink(missing_ok=True)
        logger.debug("Released PID lockfile %s", resolved)


def register_signal_handlers(state: RecorderState) -> None:
    """Install lock-free signal handlers before advertising our PID lockfile."""

    def _handle_stop(_signum: int, _frame: Any) -> None:
        state.stop_requested = True

    def _handle_abort(_signum: int, _frame: Any) -> None:
        state.abort_requested = True

    signal.signal(signal.SIGUSR1, _handle_stop)
    signal.signal(signal.SIGINT, _handle_abort)
    signal.signal(signal.SIGTERM, _handle_abort)


def record_audio(
    state: RecorderState,
    on_ready: Callable[[], None] | None = None,
) -> np.ndarray | None:
    """Capture 16 kHz mono ``int16`` audio until ``SIGUSR1`` or termination signal.

    If provided, ``on_ready`` is invoked immediately after ``sd.InputStream`` is
    opened and before entering the capture loop.
    """
    import numpy as np
    import sounddevice as sd

    audio_queue: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()
    status_flags: list[str] = []

    def _callback(
        indata: np.ndarray,
        _frames: int,
        _time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            # Keep the real-time audio callback free of I/O or logging locks.
            status_flags.append(str(status))
        audio_queue.put(indata.copy())

    logger.info("Starting audio capture (%d Hz, mono, int16)...", SAMPLE_RATE)
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        callback=_callback,
    ):
        if on_ready is not None:
            on_ready()
        while not state.stop_requested and not state.abort_requested:
            time.sleep(0.05)

    if status_flags:
        logger.debug("PortAudio callback reported %d status event(s).", len(status_flags))

    if state.abort_requested:
        return None

    chunks: list[np.ndarray] = []
    while not audio_queue.empty():
        try:
            chunks.append(audio_queue.get_nowait())
        except queue.Empty:
            break

    if not chunks:
        return None

    audio = np.concatenate(chunks, axis=0).reshape(-1)
    min_samples = int(SAMPLE_RATE * MIN_AUDIO_SECONDS)
    if audio.size < min_samples:
        logger.debug("Captured %d samples (< minimum %d).", audio.size, min_samples)
        return None

    duration = audio.size / SAMPLE_RATE
    logger.info("Captured %.2f seconds of audio (%d samples).", duration, audio.size)
    return audio


def write_temp_wav(audio: np.ndarray, runtime_dir: Path | None = None) -> Path:
    """Write ``int16`` PCM audio to a private ``0600`` WAV in ``runtime_dir``."""
    from scipy.io import wavfile

    target_dir = runtime_dir if runtime_dir is not None else get_runtime_dir()
    with tempfile.NamedTemporaryFile(
        prefix="wayland-whisper-",
        suffix=".wav",
        dir=str(target_dir),
        delete=False,
    ) as tmp:
        wav_path = Path(tmp.name)

    try:
        wavfile.write(str(wav_path), SAMPLE_RATE, audio)
        os.chmod(wav_path, 0o600)
    except Exception:
        wav_path.unlink(missing_ok=True)
        raise

    logger.debug("Wrote temporary WAV file %s", wav_path)
    return wav_path


def load_wav_as_float32(wav_path: Path) -> np.ndarray:
    """Decode a 16 kHz WAV file into a normalized 1D ``float32`` array via SciPy.

    Reading PCM directly with SciPy avoids ``faster_whisper.audio.decode_audio``
    and ``PyAV`` (``av.open``), preventing version-specific ``PyAV`` errors.
    """
    import numpy as np
    from scipy.io import wavfile

    sample_rate, data = wavfile.read(str(wav_path))
    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Unexpected WAV sample rate {sample_rate} Hz (expected {SAMPLE_RATE} Hz)."
        )

    if data.dtype == np.int16:
        audio = data.astype(np.float32) / np.float32(32768.0)
    elif np.issubdtype(data.dtype, np.floating):
        audio = data.astype(np.float32, copy=False)
    elif np.issubdtype(data.dtype, np.signedinteger):
        scale = np.float32(abs(np.iinfo(data.dtype).min))
        audio = data.astype(np.float32) / scale
    else:
        raise ValueError(f"Unsupported WAV PCM sample format: {data.dtype}")

    if audio.ndim > 1:
        audio = audio.mean(axis=1, dtype=np.float32)

    return np.ascontiguousarray(audio.reshape(-1), dtype=np.float32)


def _detect_physical_cores(
    cpu_root: Path = Path("/sys/devices/system/cpu"),
) -> int | None:
    """Count unique physical CPU cores via Linux sysfs topology, or None if unavailable."""
    pairs: set[tuple[str, str]] = set()
    try:
        core_id_paths = list(cpu_root.glob("cpu[0-9]*/topology/core_id"))
    except OSError:
        return None

    for core_id_path in core_id_paths:
        try:
            core_id = core_id_path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not core_id:
            continue

        pkg_path = core_id_path.parent / "physical_package_id"
        try:
            pkg_id = pkg_path.read_text(encoding="utf-8").strip() or "0"
        except OSError:
            pkg_id = "0"

        pairs.add((pkg_id, core_id))

    return len(pairs) if pairs else None


def _resolve_cpu_threads(
    configured: int,
    cpu_root: Path = Path("/sys/devices/system/cpu"),
) -> int:
    """Resolve effective CPU thread count; ``0`` auto-detects physical cores (capped at 8)."""
    if configured > 0:
        return configured

    physical = _detect_physical_cores(cpu_root=cpu_root)
    if physical is not None and physical > 0:
        return max(1, min(8, physical))
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def _load_whisper_model(config: DictationConfig) -> Any:
    """Instantiate a ``WhisperModel`` using resolved configuration settings."""
    from faster_whisper import WhisperModel

    effective_threads = _resolve_cpu_threads(config.cpu_threads)
    logger.info(
        "Loading Whisper model '%s' (device=%s, compute_type=%s, language=%s, cpu_threads=%d, beam_size=%d)...",
        config.model_size,
        config.device,
        config.compute_type,
        config.language or "auto",
        effective_threads,
        config.beam_size,
    )
    return WhisperModel(
        config.model_size,
        device=config.device,
        compute_type=config.compute_type,
        cpu_threads=effective_threads,
    )


class _ModelPreloader:
    """Loads ``WhisperModel`` in a background daemon thread during audio capture."""

    def __init__(self, config: DictationConfig) -> None:
        self._config = config
        self._model: Any = None
        self._error: Exception | None = None
        self._done = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="whisper-model-preloader",
            daemon=True,
        )

    def start(self) -> _ModelPreloader:
        """Start background model loading and return self."""
        self._thread.start()
        return self

    def _run(self) -> None:
        start_time = time.monotonic()
        try:
            self._model = _load_whisper_model(self._config)
            logger.debug(
                "Background Whisper model preload completed in %.2fs.",
                time.monotonic() - start_time,
            )
        except Exception as exc:
            self._error = exc
            logger.debug(
                "Background Whisper model preload failed after %.2fs: %s",
                time.monotonic() - start_time,
                exc,
            )
        finally:
            self._done.set()

    def wait(self, abort_check: Callable[[], bool] | None = None) -> Any:
        """Block until preloading finishes, or return ``None`` if aborted."""
        while True:
            if abort_check is not None and abort_check():
                return None
            if self._done.wait(timeout=0.1):
                break
        if abort_check is not None and abort_check():
            return None
        self._thread.join()
        if self._error is not None:
            raise self._error
        return self._model


def start_model_preload(config: DictationConfig) -> _ModelPreloader:
    """Start loading ``WhisperModel`` asynchronously in a daemon thread."""
    return _ModelPreloader(config).start()


def transcribe_audio(wav_path: Path, config: DictationConfig, model: Any = None) -> str:
    """Run offline Whisper transcription on a SciPy-decoded float32 waveform."""
    start_time = time.monotonic()
    # Decode WAV directly via SciPy so faster-whisper skips PyAV (av.open).
    audio = load_wav_as_float32(wav_path)

    if model is None:
        model = _load_whisper_model(config)
    else:
        logger.debug(
            "Using preloaded Whisper model '%s' (language=%s, beam_size=%d).",
            config.model_size,
            config.language or "auto",
            config.beam_size,
        )

    segments, info = model.transcribe(
        audio,
        language=config.language,
        beam_size=config.beam_size,
        vad_filter=True,
    )
    parts = [segment.text.strip() for segment in segments if segment.text and segment.text.strip()]
    transcript = " ".join(parts).strip()

    elapsed = time.monotonic() - start_time
    detected_lang = getattr(info, "language", None)
    # Never log raw dictated speech to avoid leaking sensitive content to journald.
    logger.info(
        "Transcription finished in %.2fs (detected_language=%s, length=%d chars).",
        elapsed,
        detected_lang or "unknown",
        len(transcript),
    )
    return transcript


def run_dictation(
    config_path: Path | None = None,
    pid_file: Path | None = None,
) -> int:
    """Execute one toggle action: signal an active recorder or record & transcribe."""
    resolved_pid_file = pid_file if pid_file is not None else get_pid_file()
    if signal_running_instance(resolved_pid_file):
        return 0

    if not os.environ.get("WAYLAND_DISPLAY", "").strip():
        message = (
            "No active Wayland display session (WAYLAND_DISPLAY is unset). "
            "wl-copy requires Wayland."
        )
        logger.error(message)
        send_notification("Dictation Error", message, urgency="critical", icon="dialog-error")
        return 1

    if shutil.which("wl-copy") is None:
        message = "Required binary 'wl-copy' was not found. Install wl-clipboard."
        logger.error(message)
        send_notification("Dictation Error", message, urgency="critical", icon="dialog-error")
        return 1

    try:
        config = load_or_create_config(config_path)
    except (ValueError, OSError) as exc:
        logger.error("Failed to load configuration: %s", exc)
        send_notification("Dictation Error", str(exc), urgency="critical", icon="dialog-error")
        return 1

    state = RecorderState()
    # Register handlers before creating the PID file so a quick second press stops cleanly.
    register_signal_handlers(state)

    try:
        acquire_pid_lock(resolved_pid_file)
    except LockExistsError:
        if signal_running_instance(resolved_pid_file):
            return 0
        message = f"Unable to acquire dictation lock at {resolved_pid_file}."
        logger.error(message)
        send_notification("Dictation Error", message, urgency="critical", icon="dialog-error")
        return 1

    wav_path: Path | None = None
    preloader: _ModelPreloader | None = None
    try:
        def _on_audio_ready() -> None:
            nonlocal preloader
            send_notification(
                "Listening...",
                "Press shortcut again to stop and transcribe.",
                icon="audio-input-microphone",
            )
            preloader = start_model_preload(config)

        audio = record_audio(state, on_ready=_on_audio_ready)

        if state.abort_requested:
            logger.info("Dictation cancelled by termination signal.")
            return 0

        if audio is None:
            logger.info("No usable audio captured; skipping transcription.")
            send_notification(
                "No audio recorded",
                "Recording was too short or empty.",
                icon="audio-input-microphone",
            )
            return 0

        wav_path = write_temp_wav(audio)
        send_notification(
            "Transcribing...",
            f"Running offline Whisper ({config.model_size})...",
            icon="system-run",
        )
        model = (
            preloader.wait(abort_check=lambda: state.abort_requested)
            if preloader is not None
            else None
        )
        if state.abort_requested:
            logger.info("Dictation cancelled by termination signal.")
            return 0
        transcript = transcribe_audio(wav_path, config, model=model)

        if not transcript:
            logger.info("No speech detected in recorded audio.")
            send_notification(
                "No speech detected",
                "Try speaking closer to the microphone.",
                icon="dialog-information",
            )
            return 0

        copy_to_clipboard(transcript)
        send_notification(
            "Copied to Clipboard (Ctrl+V)",
            f"{len(transcript)} characters ready to paste.",
            icon="edit-paste",
        )
        return 0
    except Exception as exc:
        logger.exception("Dictation pipeline failed: %s", exc)
        send_notification("Dictation Error", str(exc), urgency="critical", icon="dialog-error")
        return 1
    finally:
        if wav_path is not None:
            wav_path.unlink(missing_ok=True)
        release_pid_lock(resolved_pid_file)


def run_environment_check(config_path: Path | None = None) -> int:
    """Validate binaries, configuration, Python dependencies, and audio inputs."""
    errors: list[str] = []

    wl_copy_path = shutil.which("wl-copy")
    notify_path = shutil.which("notify-send")
    wayland_display = os.environ.get("WAYLAND_DISPLAY", "").strip()
    print(f"Python:      {sys.version.split()[0]} ({sys.executable})")
    print(f"Wayland:     {wayland_display or 'MISSING (WAYLAND_DISPLAY is unset)'}")
    print(f"wl-copy:     {wl_copy_path or 'MISSING'}")
    print(f"notify-send: {notify_path or 'MISSING (notifications disabled)'}")
    print(f"Runtime dir: {get_runtime_dir()} (pid={get_pid_file()})")

    if not wayland_display:
        errors.append(
            "No active Wayland display session (WAYLAND_DISPLAY is unset). "
            "wl-copy requires Wayland."
        )

    if not wl_copy_path:
        errors.append("Missing required 'wl-copy' binary (install wl-clipboard).")

    resolved_cfg = get_config_path(config_path)
    try:
        config = load_or_create_config(config_path)
        threads_desc = (
            f"auto ({_resolve_cpu_threads(0)})"
            if config.cpu_threads == 0
            else str(config.cpu_threads)
        )
        print(
            f"Config OK:   {resolved_cfg} "
            f"(model={config.model_size}, lang={config.language or 'auto'}, "
            f"device={config.device}, compute={config.compute_type}, "
            f"cpu_threads={threads_desc}, beam_size={config.beam_size})"
        )
    except (ValueError, OSError) as exc:
        print(f"Config ERR:  {resolved_cfg} ({exc})")
        errors.append(f"Configuration error: {exc}")

    try:
        import sounddevice as sd

        devices = sd.query_devices()
        input_devices = [dev for dev in devices if int(dev.get("max_input_channels", 0)) > 0]
        print(f"Audio:       {len(input_devices)} input device(s) available via PortAudio")
    except Exception as exc:
        print(f"Audio ERR:   {exc}")
        errors.append(f"PortAudio device query failed: {exc}")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print("Status:      Ready")
    return 0


def build_argument_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="dictate.py",
        description="Offline, privacy-first Wayland voice dictation toggle.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.json (default: ~/.config/wayland-whisper/config.json)",
    )
    parser.add_argument(
        "--init-config",
        action="store_true",
        help="Create default configuration file if missing and exit.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check required system tools, configuration, and audio devices, then exit.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    configure_logging(verbose=args.verbose)

    if args.init_config:
        try:
            load_or_create_config(args.config)
            print(f"Configuration ready at {get_config_path(args.config)}")
            return 0
        except (ValueError, OSError) as exc:
            logger.error("Failed to initialize configuration: %s", exc)
            return 1

    if args.check:
        return run_environment_check(args.config)

    return run_dictation(config_path=args.config)


if __name__ == "__main__":
    sys.exit(main())
