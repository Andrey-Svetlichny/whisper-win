"""Turns a stream of VAD-scored frames into whole utterances.

Hysteresis on both ends: it takes several frames above the start threshold to
open an utterance (so key clicks and chair creaks are ignored) and a run of
frames below the lower continue threshold to close it (so a pause inside a word
does not cut the phrase in half).
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import Config
from .vad import VadBackend

log = logging.getLogger(__name__)

# Whisper is poor at the very edges of its input; a little silence in front helps.
LEAD_SILENCE_MS = 100


@dataclass(frozen=True)
class Segment:
    audio: np.ndarray       # 1-D float32 at cfg.sample_rate, in [-1, 1]
    speech_ms: float        # how much of it the VAD called speech
    duration_ms: float
    speech_ratio: float
    truncated: bool         # hit max_utterance_ms rather than a real pause


class Segmenter:
    def __init__(self, cfg: Config, backend: VadBackend) -> None:
        self._cfg = cfg
        self._vad = backend
        self.frame_samples = backend.frame_samples
        self._frame_ms = 1000 * self.frame_samples / cfg.sample_rate

        f = cfg.frames_for_ms
        self._silence_frames = f(cfg.silence_ms, self.frame_samples)
        self._tail_frames = f(cfg.tail_pad_ms, self.frame_samples)
        self._max_frames = f(cfg.max_utterance_ms, self.frame_samples)
        self._lead_samples = round(LEAD_SILENCE_MS * cfg.sample_rate / 1000)

        preroll = max(f(cfg.preroll_ms, self.frame_samples), cfg.speech_start_frames)
        self._preroll: deque[np.ndarray] = deque(maxlen=preroll)

        self._speaking = False
        self._frames: list[np.ndarray] = []
        self._pending = 0        # consecutive above-start frames while idle
        self._speech_frames = 0
        self._frames_since_start = 0
        self._silence_run = 0
        self.last_probability = 0.0

    @property
    def speaking(self) -> bool:
        return self._speaking

    def push(self, frame: np.ndarray) -> Segment | None:
        """Feed one int16 frame. Returns a Segment when an utterance closes."""
        probability = self._vad.probability(frame)
        self.last_probability = probability

        if not self._speaking:
            self._preroll.append(frame)
            if probability >= self._cfg.threshold_start:
                self._pending += 1
                if self._pending >= self._cfg.speech_start_frames:
                    self._open()
            else:
                self._pending = 0
            return None

        self._frames.append(frame)
        self._frames_since_start += 1
        if probability >= self._cfg.threshold_continue:
            self._speech_frames += 1
            self._silence_run = 0
        else:
            self._silence_run += 1

        if self._silence_run >= self._silence_frames:
            return self._close(truncated=False)
        if len(self._frames) >= self._max_frames:
            return self._close(truncated=True)
        return None

    # -- internals ----------------------------------------------------------
    def _open(self) -> None:
        # The preroll already holds the frames that triggered the start, so the
        # first phoneme is not clipped.
        self._frames = list(self._preroll)
        self._frames_since_start = self._pending
        self._speech_frames = self._pending
        self._silence_run = 0
        self._speaking = True
        self._preroll.clear()
        log.debug("speech start")

    def _close(self, *, truncated: bool) -> Segment | None:
        frames = self._frames
        # Keep a little of the closing silence, drop the rest.
        excess = self._silence_run - self._tail_frames
        if excess > 0:
            frames = frames[:-excess]

        speech_ms = self._speech_frames * self._frame_ms
        ratio = self._speech_frames / max(self._frames_since_start, 1)
        self._reset()

        if not frames:
            return None
        if speech_ms < self._cfg.min_speech_ms or ratio < self._cfg.min_speech_ratio:
            log.debug("too short, ignored (%.0f ms speech, ratio %.2f)", speech_ms, ratio)
            return None

        audio = np.concatenate(frames).astype(np.float32) / 32768.0
        audio = np.concatenate([np.zeros(self._lead_samples, np.float32), audio])
        return Segment(
            audio=audio,
            speech_ms=speech_ms,
            duration_ms=1000 * len(audio) / self._cfg.sample_rate,
            speech_ratio=ratio,
            truncated=truncated,
        )

    def _reset(self) -> None:
        self._speaking = False
        self._frames = []
        self._pending = 0
        self._speech_frames = 0
        self._frames_since_start = 0
        self._silence_run = 0
        self._preroll.clear()
        self._vad.reset()
