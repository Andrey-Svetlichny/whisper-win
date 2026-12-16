"""Text normalization, hallucination filtering and the "Roger" keyword matcher.

Everything here is a pure function: no audio, no model, no Win32. This is the one
module where a bug is *dangerous* rather than merely annoying — a mis-stripped
keyword executes a command the user never asked for — so it is kept
dependency-free and covered by tests/test_text.py.

The destination is a Windows console input buffer rather than a pty, which
lengthens the list of characters we must never emit without changing the rule
that removes them. Windows Terminal enables ENABLE_VIRTUAL_TERMINAL_INPUT, so
\\x1b is still an escape introducer; \\x03 is still Ctrl-C; \\x1a is Ctrl-Z, which
ends input for cmd and for a PowerShell here-string; \\x00 truncates every
C-string Win32 call the sink makes; \\x08 and \\x7f would eat characters the user
has already typed; \\x0c clears the screen under PSReadLine. Every one of those is
a non-printable, so the single rule in normalize() already covers all of them —
which is the best property this module has.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

# Longest string we are willing to type into a shell.
MAX_LEN = 2000

# Highest code point that fits in one UTF-16 code unit. WriteConsoleInputW
# carries exactly one code unit per KEY_EVENT_RECORD (and SendInput one per
# KEYEVENTF_UNICODE event), so anything above this has to be split into a
# surrogate pair by whoever builds the records. Whisper does occasionally emit
# emoji and rare CJK, and a sink that forgot the split would send a lone
# surrogate. Dropping astral characters here means no sink can get it wrong,
# and nothing a person dictates into a shell lives up there anyway.
MAX_CODE_UNIT = 0xFFFF

# Punctuation whisper likes to emit that is silently wrong in a shell.
_PUNCT_MAP = {
    "“": '"', "”": '"', "„": '"', "‟": '"',   # “ ” „ ‟
    "«": '"', "»": '"',                                 # « »
    "‘": "'", "’": "'", "‚": "'", "‛": "'",   # ‘ ’ ‚ ‛
    "—": "-", "–": "-", "‒": "-", "−": "-",   # — – ‒ −
    " ": " ", " ": " ", " ": " ", "​": "",     # nbsp, thin, zwsp
    "…": "...",                                              # …
}
_PUNCT_RE = re.compile("|".join(map(re.escape, _PUNCT_MAP)))

# Command mode strips dangling punctuation, but "cd .." must keep its dots.
_TRAILING_PUNCT_RE = re.compile(r"(?<=\w)[.!?…。！？,;:]+\s*$")


def join_prose_segments(parts: Iterable[str]) -> str:
    """Keep the model's spacing and fill gaps between adjacent words."""
    chunks: list[str] = []
    for part in parts:
        if not part:
            continue
        if chunks and part[0].isalnum():
            previous = chunks[-1]
            end = previous[-1]
            decimal = (end in ".," and len(previous) > 1 and previous[-2].isdigit()
                       and part[0].isdigit())
            if not decimal and (end.isalnum() or end in ".!?…。！？,;:»”)]}"):
                chunks.append(" ")
        chunks.append(part)
    return "".join(chunks)


def normalize(raw: str) -> str:
    """Make text safe to inject into a console input buffer.

    Removes *all* control characters, not just newlines: a stray \\x1b from a
    hallucinated token would become an escape sequence, and \\x03 / \\x1a would
    be Ctrl-C / EOF. Astral-plane characters go too, for the reason on
    MAX_CODE_UNIT. Lone surrogates need no special case of their own —
    "\\ud800".isprintable() is already False.
    """
    text = unicodedata.normalize("NFKC", raw)
    text = _PUNCT_RE.sub(lambda m: _PUNCT_MAP[m.group(0)], text)
    text = text.replace("\r", " ").replace("\n", " ")
    text = "".join(c if _is_safe_char(c) else " " for c in text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_LEN]


def is_console_safe(text: str) -> bool:
    """Belt and braces: nothing leaves this program unless this holds."""
    return all(_is_safe_char(c) for c in text) and len(text) <= MAX_LEN


def _is_safe_char(c: str) -> bool:
    return (c.isprintable() or c == " ") and ord(c) <= MAX_CODE_UNIT


def strip_trailing_punctuation(text: str) -> str:
    """Drop punctuation left dangling at the end of a command.

    Whisper likes to end a phrase with a period, and a period breaks a command.
    Only punctuation glued to a word is removed, so "cd .." survives intact.
    """
    return _TRAILING_PUNCT_RE.sub("", text).rstrip()


def compare_key(text: str) -> str:
    """Casefolded, punctuation-free form used for blocklist comparison."""
    key = unicodedata.normalize("NFKC", text).casefold()
    key = re.sub(r"[^\w\s]", " ", key, flags=re.UNICODE)
    return re.sub(r"\s+", " ", key).strip()


def has_content(text: str) -> bool:
    """True if there is at least one letter or digit to say."""
    return any(c.isalnum() for c in text)


# --------------------------------------------------------------------------
# The "Roger" keyword
# --------------------------------------------------------------------------
# The keyword is a command of its own: you read the line that was typed, then say
# "Roger" to run it. That keeps this matcher trivial — a whole-utterance
# comparison rather than tail-stripping — and, more importantly, means a misheard
# word can never execute anything, because the keyword is never glued to a
# command in the first place.
#
# Matching happens on compare_key(), so punctuation and case are already gone.
# Two patterns rather than a transliteration table: with auto language detection
# whisper writes the word in whichever script it picked.
KEYWORD_PATTERNS: tuple[re.Pattern[str], ...] = (
    # roger, rogger, rodger, roooger, rogers, roga  (+ optional "that")
    re.compile(r"(?:ro+[dt]?g+e+r+s?|rog+a+)(?:\s+(?:that|zat|ze[dt]))?"),
    # роджер, роджерс, роуджер, роджа  (+ optional "зэт"/"это")
    re.compile(r"(?:ро+у?[дт]?ж+е+р+с?|роджа)(?:\s+(?:зэт|зет|зэд|дэт|это))?"),
)


def is_keyword(text: str, extra: frozenset[str] = frozenset()) -> bool:
    """True if the whole utterance is just the keyword."""
    key = compare_key(text)
    if not key:
        return False
    if key in extra:
        return True
    return any(pattern.fullmatch(key) for pattern in KEYWORD_PATTERNS)


@dataclass(frozen=True)
class Utterance:
    """What to do with one recognized phrase."""

    text: str           # console-safe, ready to send (empty for a bare Enter)
    send_enter: bool    # press Return instead of typing anything

    @property
    def is_empty(self) -> bool:
        return not self.text and not self.send_enter


def parse(
    raw: str,
    *,
    strip_punctuation: bool = True,
    extra_keywords: frozenset[str] = frozenset(),
) -> Utterance:
    """Turn a transcription into an action.

    "Roger"   -> Utterance("", send_enter=True)     # run what is on the line
    "ls -la." -> Utterance("ls -la", send_enter=False)
    """
    text = normalize(raw)
    if is_keyword(text, extra_keywords):
        return Utterance(text="", send_enter=True)
    if strip_punctuation:
        text = strip_trailing_punctuation(text)
    return Utterance(text=text, send_enter=False)


# --------------------------------------------------------------------------
# Hallucination filtering
# --------------------------------------------------------------------------
# Whisper confidently invents these on silence and background noise. Matched as
# an exact compare_key(), never as a substring.
BLOCKLIST_MULTIWORD: frozenset[str] = frozenset(
    compare_key(s)
    for s in (
        # English
        "thank you", "thank you very much", "thanks for watching",
        "thank you for watching", "thanks for watching!", "please subscribe",
        "subscribe to my channel", "like and subscribe", "[blank_audio]",
        "(silence)", "[music]", "(music)", "[applause]", "bye bye",
        "subtitles by the amara.org community", "transcription by ESO",
        "translation by", "www.mooji.org",
        # Russian
        "спасибо за просмотр", "спасибо за внимание", "спасибо большое",
        "продолжение следует", "субтитры сделал DimaTorzok",
        "субтитры создавал DimaTorzok", "субтитры делал DimaTorzok",
        "редактор субтитров А.Синецкая", "корректор А.Егорова",
        "подписывайтесь на канал", "ставьте лайки", "всем пока", "до встречи",
        "[музыка]", "аплодисменты",
    )
)

# These are also legitimate things to say, so they only count as hallucinations
# when there was barely any speech behind them.
BLOCKLIST_SHORT_ONLY: frozenset[str] = frozenset(
    compare_key(s)
    for s in (
        "you", "so", "okay", "ok", "yeah", "mm", "hmm", "uh", "um", "oh", "bye",
        "thanks", "thank", "music", "applause",
        "да", "нет", "ну", "так", "и", "а", "э", "ой", "оу", "ага", "вот",
        "спасибо", "музыка",
    )
)

# Below this much detected speech, a single-word result is almost never real.
SHORT_SPEECH_MS = 600


def looks_like_hallucination(text: str, speech_ms: float) -> str | None:
    """Return a reason to drop this text, or None to keep it."""
    if not has_content(text):
        return "no letters or digits"
    if len(text) < 2:
        return "too short"

    key = compare_key(text)
    if not key:
        return "empty after normalization"
    if key in BLOCKLIST_MULTIWORD:
        return f"blocklisted phrase: {key!r}"

    tokens = key.split()
    if len(tokens) == 1 and key in BLOCKLIST_SHORT_ONLY and speech_ms < SHORT_SPEECH_MS:
        return f"filler word {key!r} on {speech_ms:.0f} ms of speech"

    if len(tokens) > 4 and _max_run(tokens) > 4:
        return "repetition loop"

    return None


def _max_run(tokens: list[str]) -> int:
    """Longest run of one token repeated back to back."""
    best = run = 1
    for prev, cur in zip(tokens, tokens[1:]):
        run = run + 1 if cur == prev else 1
        best = max(best, run)
    return best


def dominant_token_share(text: str) -> float:
    """Share of the most frequent token — another repetition signal."""
    tokens = compare_key(text).split()
    if not tokens:
        return 0.0
    return Counter(tokens).most_common(1)[0][1] / len(tokens)
