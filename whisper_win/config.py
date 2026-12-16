"""Configuration: TOML file, then whisper_win_* env vars, then CLI flags."""

from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

log = logging.getLogger("whisper_win")

LANGUAGES = ("auto", "ru", "en")
VAD_BACKENDS = ("silero", "energy")
# What CTranslate2 will accept on this GPU. float16 is the default because an
# Ampere card runs it at full rate and the model is only 1.6 GB; the int8
# variants buy memory we do not need and cost a quantize step per utterance,
# which is exactly the overhead a single short phrase cannot amortize.
COMPUTE_TYPES = ("float16", "int8_float16", "int8", "float32")
# "console" injects into the target pane's console input buffer. "foreground"
# synthesizes keystrokes into whichever pane Windows Terminal has focused — only
# sane with a single pane, and it cannot honour a target, so it stays opt-in.
DELIVERY_MODES = ("console", "foreground")
DICTATION_MODES = ("commands", "prose")


def _appdata() -> Path:
    """Roaming AppData, where a small portable preference belongs."""
    return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")


CONFIG_PATHS = (
    Path("config.toml"),
    _appdata() / "whisper-win" / "config.toml",
    # Kept third so a config copied off the Mac still works unchanged.
    Path.home() / ".config" / "whisper-win" / "config.toml",
)

# Nudges whisper to spell technical words in Latin instead of transliterating
# them ("гит коммит"). Only used when the language is not pinned to English.
DEFAULT_PROMPT = (
    "Терминальные команды: git commit, git push, docker compose, kubectl, ssh, "
    "winget install, npm run, python, dotnet, node, wsl, curl, grep, cd, ls, "
    "cat, Get-ChildItem."
)

PROSE_PROMPTS = {
    "ru": "Когда закончим обсуждение, запишем итог. Что сделаем дальше?",
    "en": "When the discussion ends, we'll write a summary. What should we do next?",
}


@dataclass
class Config:
    # --- speech recognition -------------------------------------------------
    language: str = "auto"                 # auto | ru | en
    # Pinned rather than the "large-v3-turbo" alias: faster-whisper resolves that
    # through its own _MODELS table, and this is the conversion we tested against.
    model: str = "deepdml/faster-whisper-large-v3-turbo-ct2"
    initial_prompt: str | None = None      # None -> a default prompt for the selected mode
    vocabulary: tuple[str, ...] = ()
    compute_type: str = "float16"
    gpu_index: int = 0
    # Greedy, like the Mac version. Beam search shifts avg_logprob, which would
    # invalidate the acceptance thresholds in asr.py without re-tuning them.
    beam_size: int = 1
    # Reuse an already-detected language instead of detecting again. On this
    # backend that is not only more accurate on short clips but measurably
    # faster: auto-detect costs an extra encoder pass over the same 30 s window.
    sticky_language: bool = True

    # --- audio input --------------------------------------------------------
    device: str | None = None              # name substring, never an index
    sample_rate: int = 16000
    # Pinned, because PortAudio's default on Windows is MME, which accepts any
    # sample rate and resamples in the kernel mixer behind our back.
    host_api: str = "Windows WASAPI"

    # --- voice activity detection -------------------------------------------
    vad: str = "silero"                    # silero | energy
    threshold_start: float = 0.6
    threshold_continue: float = 0.35
    speech_start_frames: int = 3           # ~96 ms, rejects key clicks
    silence_ms: int = 500                  # end of utterance
    preroll_ms: int = 320                  # kept so the first phoneme survives
    tail_pad_ms: int = 200                 # trailing silence handed to whisper
    min_speech_ms: int = 300      # a one-word "Roger" must survive this
    min_speech_ratio: float = 0.25
    max_utterance_ms: int = 20_000         # whisper's window is 30 s

    # --- keyword and output -------------------------------------------------
    dictation_mode: str = "commands"       # commands | prose
    # "Roger" is said as a phrase of its own, after reading what was typed.
    keyword_enter: bool = True             # the keyword presses Return
    keyword_extra: tuple[str, ...] = ()    # extra spellings, tuned after real use
    strip_trailing_punctuation: bool = True
    join_with_space: bool = True
    join_window_s: float = 8.0             # command mode: how recent counts as the same line
    delivery: str = "console"              # console | foreground

    # --- plumbing -----------------------------------------------------------
    asr_queue_size: int = 4                # oldest utterance is dropped on overflow
    blocklist_extra: tuple[str, ...] = ()
    # Where the CUDA DLLs live, for the case where the nvidia-* wheels are absent
    # and a system CUDA Toolkit is being used instead.
    cudnn_dir: str | None = None
    cublas_dir: str | None = None
    dry_run: bool = False
    verbose: bool = False
    tab_status: bool = True                # status colour in the WT tab

    def __post_init__(self) -> None:
        if self.language not in LANGUAGES:
            raise ValueError(f"language must be one of {LANGUAGES}, got {self.language!r}")
        if self.vad not in VAD_BACKENDS:
            raise ValueError(f"vad must be one of {VAD_BACKENDS}, got {self.vad!r}")
        if self.compute_type not in COMPUTE_TYPES:
            raise ValueError(
                f"compute_type must be one of {COMPUTE_TYPES}, got {self.compute_type!r}")
        if self.delivery not in DELIVERY_MODES:
            raise ValueError(
                f"delivery must be one of {DELIVERY_MODES}, got {self.delivery!r}")
        if self.dictation_mode not in DICTATION_MODES:
            raise ValueError(
                f"dictation_mode must be one of {DICTATION_MODES}, got {self.dictation_mode!r}")
        if not isinstance(self.vocabulary, tuple):
            raise ValueError("vocabulary must be an array of strings")
        for i, term in enumerate(self.vocabulary, start=1):
            if not isinstance(term, str) or not term.strip() or not term.isprintable():
                raise ValueError(f"vocabulary entry {i} must be a non-empty printable string")
        self.vocabulary = tuple(dict.fromkeys(term.strip() for term in self.vocabulary))
        if self.beam_size < 1:
            raise ValueError(f"beam_size must be at least 1, got {self.beam_size}")
        if not 0 < self.threshold_continue <= self.threshold_start <= 1:
            raise ValueError("need 0 < threshold_continue <= threshold_start <= 1")
        if self.silence_ms < 100:
            raise ValueError("silence_ms below 100 would chop every phrase")

    # --- derived ------------------------------------------------------------
    @property
    def whisper_language(self) -> str | None:
        """What to hand faster-whisper: None means auto-detect."""
        return None if self.language == "auto" else self.language

    @property
    def prose(self) -> bool:
        return self.dictation_mode == "prose"

    @property
    def prompt(self) -> str | None:
        if self.initial_prompt is not None:
            return self.initial_prompt or None
        if self.prose:
            if self.language == "auto":
                return " ".join(PROSE_PROMPTS.values())
            return PROSE_PROMPTS[self.language]
        return None if self.language == "en" else DEFAULT_PROMPT

    def frames_for_ms(self, ms: float, frame_samples: int) -> int:
        """How many VAD frames cover `ms` milliseconds."""
        return max(1, round(ms * self.sample_rate / 1000 / frame_samples))


def _coerce(value: str, target: type):
    if target is bool:
        low = value.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"expected a boolean, got {value!r}")
    if target is int:
        return int(value)
    if target is float:
        return float(value)
    return value


def load(path: Path | None = None, overrides: dict | None = None) -> Config:
    """Build a Config from file, then environment, then explicit overrides."""
    data: dict = {}

    candidates = [path] if path else list(CONFIG_PATHS)
    for candidate in candidates:
        if candidate and candidate.is_file():
            # Opened in binary and decoded as UTF-8 by tomllib, which is what
            # TOML is defined to be. read_text() would decode with the process
            # ANSI codepage instead and mangle every Cyrillic string in here.
            with candidate.open("rb") as handle:
                data.update(tomllib.load(handle))
            log.info("config from %s", candidate)
            break

    # Field annotations are strings under `from __future__ import annotations`,
    # so derive the target type from each field's default value instead.
    defaults = {f.name: f.default for f in fields(Config)}
    unknown = set(data) - set(defaults)
    if unknown:
        raise ValueError(f"unknown config keys: {', '.join(sorted(unknown))}")

    for name, default in defaults.items():
        env = os.environ.get(f"whisper_win_{name.upper()}")
        if env is None:
            continue
        target = type(default) if default is not None else str
        if target is tuple:
            data[name] = tuple(part.strip() for part in env.split(",") if part.strip())
        else:
            data[name] = _coerce(env, target)

    for name, value in (overrides or {}).items():
        if value is not None:
            data[name] = value

    # TOML has no tuple type, so a list in the file has to become one here.
    for name in ("blocklist_extra", "keyword_extra", "vocabulary"):
        if isinstance(data.get(name), list):
            data[name] = tuple(data[name])

    return Config(**data)
