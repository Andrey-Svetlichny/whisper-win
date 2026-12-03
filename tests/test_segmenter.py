"""Utterance boundaries, driven by a scripted VAD.

The segmenter was the one module with no tests at all, and it is the module that
decides whether a one-word "Roger" survives to the model — a phrase this drops
is a phrase that never happened, which looks exactly like a broken microphone.
"""

import numpy as np
import pytest

from whisper_win.config import Config
from whisper_win.segmenter import LEAD_SILENCE_MS, Segmenter

FRAME = 512
FRAME_MS = 1000 * FRAME / 16000         # 32 ms at 16 kHz


class ScriptedVad:
    """Returns the probabilities it is given, one per frame."""

    frame_samples = FRAME

    def __init__(self, probabilities):
        self._probabilities = list(probabilities)
        self._index = 0
        self.resets = 0

    def probability(self, frame):
        value = self._probabilities[min(self._index, len(self._probabilities) - 1)]
        self._index += 1
        return value

    def reset(self):
        self.resets += 1


def run(probabilities, **overrides):
    """Push one frame per probability; return every segment that closed."""
    cfg = Config(**overrides)
    vad = ScriptedVad(probabilities)
    segmenter = Segmenter(cfg, vad)
    tone = np.full(FRAME, 1000, dtype=np.int16)
    return [s for p in probabilities if (s := segmenter.push(tone)) is not None], vad


def speech(n):
    return [0.9] * n


def silence(n):
    return [0.05] * n


# --- opening --------------------------------------------------------------
def test_a_single_loud_frame_does_not_open_an_utterance():
    # speech_start_frames is 3: one frame is a key click, not a word.
    segments, _ = run([0.9] + silence(40))
    assert segments == []


def test_speech_must_persist_to_open():
    segments, _ = run(speech(2) + silence(2) + speech(2) + silence(40))
    assert segments == []


def test_sustained_speech_then_a_pause_produces_one_utterance():
    segments, _ = run(speech(30) + silence(40))
    assert len(segments) == 1


# --- closing --------------------------------------------------------------
def test_a_short_pause_inside_a_phrase_does_not_split_it():
    # silence_ms=500 is ~16 frames; 8 frames of quiet is a pause between words.
    segments, _ = run(speech(20) + silence(8) + speech(20) + silence(40))
    assert len(segments) == 1


def test_two_phrases_separated_by_a_real_pause():
    segments, _ = run(speech(20) + silence(30) + speech(20) + silence(30))
    assert len(segments) == 2


def test_the_hard_cap_marks_the_segment_truncated():
    segments, _ = run(speech(200), max_utterance_ms=2000)
    assert segments
    assert segments[0].truncated is True
    assert all(s.truncated for s in segments)


def test_a_normal_close_is_not_truncated():
    segments, _ = run(speech(30) + silence(40))
    assert segments[0].truncated is False


# --- rejection ------------------------------------------------------------
def test_too_little_speech_is_rejected():
    # min_speech_ms is 300, so ~9 frames. Five is not a word.
    segments, _ = run(speech(5) + silence(40))
    assert segments == []


def test_a_one_word_roger_survives_the_minimum():
    # ~13 frames is a little over 400 ms, which is what "Roger" sounds like.
    segments, _ = run(speech(13) + silence(40))
    assert len(segments) == 1
    assert segments[0].speech_ms >= 300


def test_mostly_silence_is_rejected_on_ratio():
    # Opens, then dribbles just above the continue threshold too rarely to be
    # speech: min_speech_ratio is 0.25.
    pattern = speech(3) + ([0.4] + silence(5)) * 12 + silence(40)
    segments, _ = run(pattern, min_speech_ratio=0.5)
    assert segments == []


# --- the audio handed to the model ----------------------------------------
def test_audio_is_float32_in_the_unit_range():
    segments, _ = run(speech(30) + silence(40))
    audio = segments[0].audio
    assert audio.dtype == np.float32
    assert audio.min() >= -1.0 and audio.max() <= 1.0


def test_a_lead_of_silence_is_prepended():
    # Whisper is poor at the very edges of its input.
    segments, _ = run(speech(30) + silence(40))
    lead = round(LEAD_SILENCE_MS * 16000 / 1000)
    assert np.all(segments[0].audio[:lead] == 0.0)
    assert np.any(segments[0].audio[lead:] != 0.0)


def test_preroll_keeps_more_than_the_frames_that_opened_the_utterance():
    # Without the preroll the first phoneme is clipped, because an utterance
    # only opens after the third loud frame.
    segments, _ = run(speech(30) + silence(40))
    lead = round(LEAD_SILENCE_MS * 16000 / 1000)
    frames_kept = (segments[0].audio.size - lead) / FRAME
    assert frames_kept > 30


def test_reported_speech_and_duration_are_consistent():
    segments, _ = run(speech(30) + silence(40))
    segment = segments[0]
    assert segment.speech_ms == pytest.approx(30 * FRAME_MS, rel=0.2)
    assert segment.duration_ms > segment.speech_ms
    assert 0 < segment.speech_ratio <= 1.0


# --- state ----------------------------------------------------------------
def test_the_vad_is_reset_between_utterances():
    # Silero's recurrent state drifts if it is carried across phrases.
    _, vad = run(speech(20) + silence(30) + speech(20) + silence(30))
    assert vad.resets >= 2


# --- diagnostics ----------------------------------------------------------
# A muted headset and a broken pipeline both print nothing at all; these are
# what --verbose shows instead.
def test_last_probability_follows_the_vad():
    segmenter = Segmenter(Config(), ScriptedVad([0.1, 0.7]))
    tone = np.full(FRAME, 1000, dtype=np.int16)
    segmenter.push(tone)
    assert segmenter.last_probability == 0.1
    segmenter.push(tone)
    assert segmenter.last_probability == 0.7


def test_a_phrase_too_short_to_keep_is_logged_not_silently_lost(caplog):
    caplog.set_level("DEBUG", logger="whisper_win.segmenter")
    # 4 frames (~128 ms) opens an utterance but is under min_speech_ms=300.
    segments, _ = run(speech(4) + silence(40))
    assert segments == []
    messages = [r.getMessage() for r in caplog.records]
    assert "speech start" in messages
    assert any(m.startswith("too short, ignored") for m in messages)
