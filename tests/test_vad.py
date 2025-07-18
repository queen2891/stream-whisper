import numpy as np
import pytest
from unittest.mock import patch, MagicMock

from stream_whisper.vad import SileroVAD


class TestSileroVAD:
    """
    Unit tests for SileroVAD.
    Mocks torch.hub.load to avoid downloading the model in CI.
    """

    def _make_vad_with_mock(self, speech_prob: float) -> SileroVAD:
        vad = SileroVAD(threshold=0.5)
        mock_model = MagicMock()
        mock_model.return_value = MagicMock()
        mock_model.return_value.item.return_value = speech_prob
        vad._model = mock_model
        vad._utils = [MagicMock()]
        return vad

    def test_is_speech_above_threshold(self):
        vad = self._make_vad_with_mock(0.9)
        audio = np.random.randn(16000).astype(np.float32)
        assert vad.is_speech(audio) is True

    def test_is_silence_below_threshold(self):
        vad = self._make_vad_with_mock(0.2)
        audio = np.zeros(16000, dtype=np.float32)
        assert vad.is_speech(audio) is False

    def test_filter_silence_returns_empty_for_silence(self):
        vad = self._make_vad_with_mock(0.1)
        audio = np.zeros(16000, dtype=np.float32)
        filtered, has_speech = vad.filter_silence(audio)
        assert has_speech is False
        assert len(filtered) == 0

    def test_filter_silence_passes_speech(self):
        vad = self._make_vad_with_mock(0.9)
        audio = np.random.randn(16000).astype(np.float32)
        filtered, has_speech = vad.filter_silence(audio)
        assert has_speech is True
        assert len(filtered) == len(audio)

    def test_threshold_boundary(self):
        vad = self._make_vad_with_mock(0.5)  # exactly at threshold
        audio = np.random.randn(16000).astype(np.float32)
        # >= threshold should be True
        assert vad.is_speech(audio) is True
