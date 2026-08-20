"""Voice activity detection behind a two-method interface.

`SileroVad` is the real one: Silero v6 running on ggml inside pysilero-vad, no
torch and no onnxruntime. `EnergyVad` is a pure-numpy fallback that needs no
wheels at all — useful for debugging and if the abi3 assumption ever breaks.
"""

from __future__ import annotations

from collections import deque
from typing import Protocol

import numpy as np


class VadBackend(Protocol):
    frame_samples: int

    def probability(self, frame: np.ndarray) -> float:
        """Speech likelihood in [0, 1] for one int16 frame."""

    def reset(self) -> None:
        """Forget per-utterance state."""


class SileroVad:
    """Silero v6 via pysilero-vad. Frame size is fixed at 512 samples."""

    def __init__(self) -> None:
        from pysilero_vad import SileroVoiceActivityDetector

        self._vad = SileroVoiceActivityDetector()
        self.frame_samples = SileroVoiceActivityDetector.chunk_samples()
        self._frame_bytes = SileroVoiceActivityDetector.chunk_bytes()

    def probability(self, frame: np.ndarray) -> float:
        # process_chunks() has an off-by-one that drops the last aligned chunk,
        # so we feed frames one at a time ourselves.
        data = frame.tobytes()
        if len(data) != self._frame_bytes:
            raise ValueError(f"expected {self._frame_bytes} bytes, got {len(data)}")
        return float(self._vad.process_chunk(data))

    def reset(self) -> None:
        self._vad.reset()   # recurrent state, drifts if left alone


class EnergyVad:
    """RMS against an adaptive noise floor, shaped into a [0, 1] score.

    The floor is the 20th percentile of the last few seconds of RMS, which
    approximates "the quiet part" without needing to know where speech is. The
    score is scaled so the same threshold pair works for both backends.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_samples: int = 512,
        history_s: float = 3.0,
        min_floor: float = 0.006,
    ) -> None:
        self.frame_samples = frame_samples
        self._min_floor = min_floor
        self._history: deque[float] = deque(
            maxlen=max(8, int(history_s * sample_rate / frame_samples))
        )

    def probability(self, frame: np.ndarray) -> float:
        samples = frame.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples)))
        self._history.append(rms)

        floor = self._min_floor
        if len(self._history) >= 16:
            floor = max(float(np.percentile(self._history, 20)), self._min_floor)

        # Crosses ~0.35 at 3x the floor and ~0.6 at 4x, matching the Silero
        # thresholds closely enough to share one config.
        score = (rms - 1.5 * floor) / (4.5 * floor)
        return float(min(max(score, 0.0), 1.0))

    def reset(self) -> None:
        pass    # the noise floor is deliberately kept across utterances


def build(name: str, sample_rate: int) -> VadBackend:
    if name == "silero":
        return SileroVad()
    if name == "energy":
        return EnergyVad(sample_rate=sample_rate)
    raise ValueError(f"unknown VAD backend: {name!r}")
