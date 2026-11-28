"""Unit tests for SciPy-based WAV decoding in wayland-whisper-dictation."""

from __future__ import annotations

from pathlib import Path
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
            def __init__(self, model_size: str, device: str, compute_type: str) -> None:
                captured["init"] = (model_size, device, compute_type)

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
            )
            with mock.patch.object(dictate, "WhisperModel", FakeWhisperModel):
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
        self.assertEqual(captured.get("init"), ("small", "cpu", "int8"))
        self.assertEqual(captured.get("language"), "tr")
        self.assertEqual(captured.get("beam_size"), 5)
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
            with mock.patch.object(dictate, "WhisperModel") as model_cls:
                with self.assertRaises(ValueError):
                    dictate.transcribe_audio(wav_path, config)
                model_cls.assert_not_called()
        finally:
            wav_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
