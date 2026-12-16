"""The transcription thread — the only thread that owns the CUDA context.

CTranslate2 builds its CUDA context, its cuBLAS handle and its stream on the
thread that first touches the model, and the loaded weights are a ~1.6 GB VRAM
arena we want exactly one of, so one thread owns all of it including the warmup.

Filtering lives here too: whisper invents confident text out of silence, and
faster-whisper's own no_speech/logprob gates let the confident kind through, so
we switch them off and apply our own. The gate is a module-level function rather
than a method because it is the most valuable code in the project and deserves
to be testable without a GPU — `accept()` takes plain objects with the same
attributes faster-whisper's Segment has.

One performance fact shapes the code below: the encoder always runs on a mel
padded to 3000 frames, so a 2 s phrase costs the same encode as a 30 s one, and
automatic language detection performs an *extra* full encoder pass before
decoding. Reusing a detected language is therefore a latency optimisation here,
not only the accuracy one it was on the Mac.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import text as textlib
from .config import Config
from .segmenter import Segment

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

log = logging.getLogger(__name__)

# Below this, auto-detection is unreliable enough to prefer the previous
# language — and, on this backend, cheap enough to matter twice over.
STICKY_BELOW_MS = 1200

# Thresholds, tighter than faster-whisper's defaults on purpose. These were
# tuned against a greedy decode, which is why beam_size defaults to 1: beam
# search shifts avg_logprob and would silently invalidate them.
SEGMENT_NO_SPEECH = 0.6
SEGMENT_LOGPROB = -0.7
RESULT_LOGPROB = -0.9
COMPRESSION_RATIO = 2.4
MAX_TEMPERATURE = 0.8


@dataclass(frozen=True)
class Recognition:
    utterance: textlib.Utterance
    language: str | None
    speech_ms: float
    latency_s: float


def accept(
    segments: list,
    speech_ms: float,
    *,
    blocklist_extra: frozenset[str] = frozenset(),
    prose: bool = False,
) -> tuple[str, str | None]:
    """Return (text, reason_to_drop). A reason of None means keep it.

    `segments` are faster-whisper Segment objects, or anything exposing the same
    no_speech_prob / avg_logprob / compression_ratio / temperature / start / end
    / text attributes.
    """
    if not segments:
        # faster-whisper has no whole-result text to fall back on the way
        # mlx_whisper did: no segments means nothing was decoded at all.
        return "", "model produced no segments"

    kept = [
        s for s in segments
        if not (s.no_speech_prob > SEGMENT_NO_SPEECH and s.avg_logprob < SEGMENT_LOGPROB)
    ]
    if not kept:
        return "", "every segment looks like silence"

    parts = (s.text for s in kept)
    text = textlib.normalize(textlib.join_prose_segments(parts) if prose else "".join(parts))

    weights = [max(s.end - s.start, 1e-3) for s in kept]
    mean_logprob = sum(s.avg_logprob * w for s, w in zip(kept, weights)) / sum(weights)
    if mean_logprob < RESULT_LOGPROB:
        return text, f"avg_logprob {mean_logprob:.2f}"

    worst = max(kept, key=lambda s: s.compression_ratio)
    if worst.compression_ratio > COMPRESSION_RATIO:
        return text, f"compression ratio {worst.compression_ratio:.2f}"

    longest = max(kept, key=lambda s: s.end - s.start)
    # temperature is Optional on a faster-whisper Segment, and is always 0.0
    # while the temperature ladder has a single entry — so this check lies
    # dormant until someone configures a fallback ladder, and then it wakes up.
    if (longest.temperature or 0.0) >= MAX_TEMPERATURE:
        return text, f"temperature {longest.temperature:.1f}"

    reason = textlib.looks_like_hallucination(text, speech_ms)
    if reason:
        return text, reason
    if textlib.compare_key(text) in blocklist_extra:
        return text, "blocklisted by config"
    if textlib.dominant_token_share(text) > 0.6 and len(text.split()) > 6:
        return text, "one token dominates"
    return text, None


class Transcriber:
    def __init__(
        self,
        cfg: Config,
        *,
        segments: queue.Queue,
        emit,                       # callable(Recognition) -> None, thread-safe
        ready: threading.Event,
        stop: threading.Event,
    ) -> None:
        self._cfg = cfg
        self._segments = segments
        self._emit = emit
        self._ready = ready
        self._stop = stop
        self._model = None
        self._hotwords: str | None = None
        self._sticky_language: str | None = None
        self._blocklist_extra = frozenset(
            textlib.compare_key(s) for s in cfg.blocklist_extra
        )
        self._keyword_extra = frozenset(
            textlib.compare_key(s) for s in cfg.keyword_extra
        )
        self.dropped = 0

    def run(self) -> None:
        # Imported here, not at module scope, so that CTranslate2 initialises its
        # CUDA state on this thread — and so that importing this module for the
        # tests never loads a GPU library.
        from faster_whisper import WhisperModel

        model = WhisperModel(
            self._cfg.model,
            device="cuda",
            device_index=self._cfg.gpu_index,
            compute_type=self._cfg.compute_type,
            num_workers=1,          # one owning thread, so one worker
            cpu_threads=0,          # only consulted by the CPU backend
        )
        self._hotwords = self._vocabulary_hint(model)
        self._model = model
        self._warmup()

        while not self._stop.is_set():
            try:
                segment = self._segments.get(timeout=0.25)
            except queue.Empty:
                continue
            if segment is None:
                break
            try:
                self._handle(segment)
            except Exception:                       # noqa: BLE001
                log.exception("transcription failed; continuing")

    # -- internals ----------------------------------------------------------
    def _vocabulary_hint(self, model: WhisperModel) -> str | None:
        terms = self._cfg.vocabulary
        if not terms:
            return None

        def tokens(value: str) -> int:
            return len(model.hf_tokenizer.encode(" " + value.strip(), add_special_tokens=False).ids)

        # faster-whisper budgets up to half the context for each hint separately.
        # Share that half so an initial prompt and hotwords leave room to decode.
        budget = model.max_length // 2 - 1
        prompt = self._cfg.prompt
        if prompt:
            budget -= tokens(prompt)
        hint = ", ".join(terms)
        if tokens(hint) <= budget:
            return hint

        hint = ""
        count = 0
        for term in terms:
            candidate = f"{hint}, {term}" if hint else term
            if tokens(candidate) > budget:
                break
            hint = candidate
            count += 1
        log.warning("vocabulary exceeds the model's prompt budget; using %d of %d entries "
                    "(shorten vocabulary or initial_prompt)", count, len(terms))
        return hint or None

    def _warmup(self) -> None:
        started = time.monotonic()
        log.info("loading %s (first run reads ~1.6 GB from the model cache)",
                 self._cfg.model)
        silence = np.zeros(self._cfg.sample_rate, np.float32)
        self._transcribe(silence, language="en")
        if self._cfg.whisper_language is None:
            # Language detection is a separately compiled path with its own
            # encoder pass; without this it would be warmed by the user's first
            # real phrase instead of by silence nobody is waiting on.
            self._transcribe(silence, language=None)
        self._ready.set()
        log.info("model ready in %.1fs — listening", time.monotonic() - started)

    def _transcribe(self, audio: np.ndarray, *, language: str | None):
        segments, info = self._model.transcribe(
            audio,
            language=language,              # None means detect
            task="transcribe",
            beam_size=self._cfg.beam_size,
            best_of=1,
            # A one-element ladder: no temperature fallback, matching the Mac's
            # greedy decode that the thresholds above were tuned against.
            temperature=[0.0],
            condition_on_previous_text=False,
            no_speech_threshold=None,       # we filter ourselves, see accept()
            log_prob_threshold=None,
            compression_ratio_threshold=COMPRESSION_RATIO,
            initial_prompt=self._cfg.prompt,
            hotwords=self._hotwords,
            word_timestamps=False,
            without_timestamps=False,       # accept() duration-weights on start/end
            # Our segmenter has already cut the phrase, and faster-whisper's own
            # Silero defaults to min_silence_duration_ms=2000, which would fight
            # a 500 ms end-of-phrase rule and swallow short commands.
            vad_filter=False,
            suppress_blank=True,
            log_progress=False,
        )
        # transcribe() is lazy: it returns a generator, and the encoder does not
        # run until it is drained. Nothing works without this line.
        return list(segments), info

    def _handle(self, segment: Segment) -> None:
        language = self._cfg.whisper_language
        if (language is None and self._cfg.sticky_language
                and segment.speech_ms < STICKY_BELOW_MS):
            # Short clips both detect badly and pay for the extra encoder pass,
            # so they borrow the language a long clip established. Long clips
            # always re-detect, which is what lets the sticky value change.
            language = self._sticky_language

        started = time.monotonic()
        segments, info = self._transcribe(segment.audio, language=language)
        latency = time.monotonic() - started
        detected = info.language

        raw, reason = accept(
            segments, segment.speech_ms, blocklist_extra=self._blocklist_extra,
            prose=self._cfg.prose)
        if reason:
            self.dropped += 1
            log.info("dropped (%s): %r [%s p=%.2f, %.0f ms speech, %.2fs]",
                     reason, raw.strip(), detected, info.language_probability,
                     segment.speech_ms, latency)
            return

        utterance = textlib.parse(
            raw,
            strip_punctuation=self._cfg.strip_trailing_punctuation and not self._cfg.prose,
            extra_keywords=self._keyword_extra,
        )
        if utterance.send_enter and not self._cfg.keyword_enter:
            log.info("keyword heard but Enter is disabled")
            return
        if utterance.is_empty:
            self.dropped += 1
            log.info("dropped (nothing left after normalization): %r", raw)
            return

        if segment.speech_ms >= STICKY_BELOW_MS and detected:
            self._sticky_language = detected

        self._emit(Recognition(
            utterance=utterance,
            language=detected,
            speech_ms=segment.speech_ms,
            latency_s=latency,
        ))
