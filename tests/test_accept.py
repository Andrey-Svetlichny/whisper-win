"""The acceptance gate, on fake segments.

On the Mac this was untestable: mlx_whisper handed back nested dicts straight
from the model, so exercising the gate meant loading 1.6 GB and speaking into a
microphone. faster-whisper returns a plain dataclass, so the whole thing runs
offline here — which matters, because every branch of this gate is the
difference between a dropped command and a wrong one.

Each case asserts the *reason string* as well as the drop, since the reason is
what a person reads in the log when dictation mysteriously goes quiet.
"""

import queue
import sys
import threading
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from whisper_win.asr import Transcriber, accept
from whisper_win.config import Config
from whisper_win.segmenter import Segment


@dataclass
class FakeSegment:
    """The seven attributes accept() reads off a faster-whisper Segment."""

    text: str = " hello"
    start: float = 0.0
    end: float = 1.0
    no_speech_prob: float = 0.05
    avg_logprob: float = -0.2
    compression_ratio: float = 1.2
    temperature: float | None = 0.0


def test_no_segments_at_all():
    # faster-whisper has no whole-result text to fall back on, so this needs a
    # branch of its own — the Mac version could lean on result["text"].
    text, reason = accept([], 800)
    assert (text, reason) == ("", "model produced no segments")


def test_a_clean_phrase_is_kept():
    text, reason = accept([FakeSegment(text=" git status")], 800)
    assert reason is None
    assert text == "git status"


def test_every_segment_looking_like_silence():
    silence = FakeSegment(no_speech_prob=0.9, avg_logprob=-1.5)
    text, reason = accept([silence, silence], 800)
    assert reason == "every segment looks like silence"
    assert text == ""


def test_a_silent_segment_is_dropped_but_its_neighbour_survives():
    good = FakeSegment(text=" git push", no_speech_prob=0.05, avg_logprob=-0.2)
    bad = FakeSegment(text=" thank you", no_speech_prob=0.95, avg_logprob=-1.4)
    text, reason = accept([good, bad], 900)
    assert reason is None
    assert text == "git push"


def test_low_average_logprob_is_dropped():
    weak = FakeSegment(text=" glorp", no_speech_prob=0.1, avg_logprob=-1.2)
    text, reason = accept([weak], 800)
    assert reason.startswith("avg_logprob")
    assert "-1.2" in reason


def test_average_logprob_is_weighted_by_duration():
    # A long confident segment must not be outvoted by a short poor one. Both
    # survive the per-segment filter, so only the weighting decides this.
    long_good = FakeSegment(text=" deploy the thing", start=0.0, end=4.0,
                            avg_logprob=-0.2)
    short_bad = FakeSegment(text=" uh", start=4.0, end=4.2, avg_logprob=-2.5)
    text, reason = accept([long_good, short_bad], 4200)
    assert reason is None, reason

    # Flip the durations and the same two numbers now fail the gate.
    long_bad = FakeSegment(text=" uh", start=0.0, end=4.0, avg_logprob=-2.5)
    short_good = FakeSegment(text=" ok", start=4.0, end=4.2, avg_logprob=-0.2)
    _, reason = accept([long_bad, short_good], 4200)
    assert reason.startswith("avg_logprob")


def test_worst_compression_ratio_decides():
    fine = FakeSegment(text=" ls -la", compression_ratio=1.1)
    repeated = FakeSegment(text=" no no no no", compression_ratio=3.0)
    _, reason = accept([fine, repeated], 900)
    assert reason == "compression ratio 3.00"


def test_temperature_of_the_longest_segment_decides():
    short_hot = FakeSegment(text=" a", start=0.0, end=0.2, temperature=1.0)
    long_cold = FakeSegment(text=" git status", start=0.2, end=3.0, temperature=0.0)
    _, reason = accept([short_hot, long_cold], 3000)
    assert reason is None, reason

    long_hot = FakeSegment(text=" whatever", start=0.0, end=3.0, temperature=0.9)
    _, reason = accept([long_hot], 3000)
    assert reason == "temperature 0.9"


def test_temperature_of_none_is_treated_as_cold():
    # faster-whisper types temperature as Optional, so None must not blow up.
    _, reason = accept([FakeSegment(text=" git status", temperature=None)], 800)
    assert reason is None


@pytest.mark.parametrize("phrase", [" Thanks for watching!", " Спасибо за просмотр"])
def test_known_hallucinations_are_dropped(phrase):
    _, reason = accept([FakeSegment(text=phrase)], 900)
    assert reason is not None


def test_filler_word_on_almost_no_speech():
    _, reason = accept([FakeSegment(text=" you")], 200)
    assert "filler word" in reason


def test_config_blocklist_is_applied():
    blocked = frozenset({"delete everything"})
    _, reason = accept([FakeSegment(text=" delete everything")], 900,
                       blocklist_extra=blocked)
    assert reason == "blocklisted by config"


def test_one_token_dominating_a_long_result():
    _, reason = accept([FakeSegment(text=" go go go go go go go go")], 3000)
    assert reason in ("repetition loop", "one token dominates")


def test_the_keyword_survives_the_gate():
    # "Roger" is one short word on little speech, which is exactly the shape the
    # filler-word rule targets. If the gate ate it, Enter would stop working.
    text, reason = accept([FakeSegment(text=" Roger.")], 500)
    assert reason is None, reason
    assert text == "Roger."


@pytest.mark.parametrize("parts, expected", [
    (["Первое.", "Второе"], "Первое. Второе"),
    (["Первое", "слово"], "Первое слово"),
    (["Привет", ",", " мир"], "Привет, мир"),
    (["Число 3.", "14."], "Число 3.14."),
])
def test_prose_repairs_missing_spaces_at_model_boundaries(parts, expected):
    text, reason = accept([FakeSegment(text=part) for part in parts], 2200, prose=True)
    assert (text, reason) == (expected, None)


@pytest.fixture
def transcribe(monkeypatch):
    def run(cfg, *inputs):
        calls = []

        class Model:
            max_length = 64
            hf_tokenizer = SimpleNamespace(encode=lambda value, **kw: SimpleNamespace(
                ids=value.split()))

            def __init__(self, *args, **kwargs):
                pass

            def transcribe(self, audio, **kwargs):
                calls.append(kwargs)
                parts = [FakeSegment(text=raw) for raw in inputs] if audio.any() else []
                return iter(parts), SimpleNamespace(language="ru", language_probability=1.0)

        segments = queue.Queue()
        segments.put(Segment(np.ones(1), 1500, 1600, 0.9, False))
        segments.put(None)
        received = []
        monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Model))
        Transcriber(cfg, segments=segments, emit=received.append, ready=threading.Event(),
                    stop=threading.Event()).run()
        return received, calls[-1]

    return run


@pytest.mark.parametrize("mode, expected", [
    ("commands", "Когда приедешь, позвони"),
    ("prose", "Когда приедешь, позвони."),
])
def test_dictation_mode_and_vocabulary_reach_recognition(transcribe, mode, expected):
    cfg = Config(language="ru", dictation_mode=mode, vocabulary=("СКБ", "Northwind Labs"))
    received, kwargs = transcribe(cfg, " Когда приедешь, позвони.")
    assert received[0].utterance.text == expected
    assert kwargs["hotwords"] == "СКБ, Northwind Labs"
    if mode == "prose":
        assert "," in kwargs["initial_prompt"] and "?" in kwargs["initial_prompt"]


def test_prose_does_not_change_keyword_matching(transcribe):
    cfg = Config(dictation_mode="prose", language="ru")
    received, kwargs = transcribe(cfg, " Роджер!")
    assert received[0].utterance.send_enter
    assert received[0].utterance.text == ""
    assert kwargs["hotwords"] is None


def test_oversized_vocabulary_warns_and_keeps_complete_terms(transcribe, caplog):
    cfg = Config(language="en", initial_prompt="An existing prompt.",
                 vocabulary=("Northwind Labs", "АБВ " * 40 + "СКБ"))
    _, kwargs = transcribe(cfg, " A sample phrase.")
    assert kwargs["hotwords"] == "Northwind Labs"
    assert "using 1 of 2 entries" in caplog.text
