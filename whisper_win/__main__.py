"""whisper-win — hands-free dictation into Windows Terminal.

Layout: the asyncio loop in the main thread delivers into the target pane, while
three daemon threads do the work — microphone capture, VAD segmentation, and
transcription (the only thread that owns the CUDA context and the model's
weights). Plain queues bridge them, so nothing is bound to a particular event
loop and a restarted injector changes nothing upstream.

That layout is inherited unchanged from the macOS version, which is the point:
only the sink and the ASR backend are platform-specific, and both sit behind the
same two queues they always did.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import os
import queue
import sys
import threading
from pathlib import Path

# Set before huggingface_hub is imported by the ASR thread: the model is already
# cached, and its download bar has nothing useful to say in a dictation log. The
# symlink warning is equally noisy — it means Developer Mode is off, which costs
# disk space in the cache and nothing else.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from . import cuda_dlls, vad
from .asr import Transcriber
from .audio_source import AudioSource, describe_devices
from .config import COMPUTE_TYPES, LANGUAGES, VAD_BACKENDS, Config, load
from .segmenter import Segmenter
from .tab_status import TabStatus
from .wt_profile import install_profile
from .wt_sink import ConsoleSink, DryRunSink, ForegroundSink, own_session_id

log = logging.getLogger("whisper_win")

FRAME_QUEUE_SIZE = 64       # ~2 s of audio; the segmenter is never this slow
HOOK_PATH = Path(__file__).parent / "hooks" / "prompt-hook.ps1"
HOOK_MARKER = "whisper-win shell hook"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whisper-win",
        description="Dictate into the Windows Terminal pane you were last "
                    'working in. Read what was typed, then say "Roger" on its '
                    "own to press Return.",
    )
    parser.add_argument("--config", type=Path, help="path to a TOML config file")
    parser.add_argument("--list-devices", action="store_true",
                        help="list input devices and exit")
    parser.add_argument("--print-hook", action="store_true",
                        help="print the PowerShell profile line and exit")
    parser.add_argument("--install-hook", action="store_true",
                        help="append that line to your PowerShell profile")
    parser.add_argument("--install-profile", action="store_true",
                        help="add a 'Whisper' Windows Terminal profile with a mic icon")
    parser.add_argument("--language", choices=LANGUAGES,
                        help="recognition language (default: auto)")
    parser.add_argument("--model", help="faster-whisper model repo or local path")
    parser.add_argument("--compute-type", choices=COMPUTE_TYPES,
                        help="CTranslate2 compute type (default: float16)")
    parser.add_argument("--beam-size", type=int,
                        help="beam width; 1 is greedy, which the thresholds assume")
    parser.add_argument("--gpu", type=int, help="CUDA device index (default: 0)")
    parser.add_argument("--device", help="input device name substring")
    parser.add_argument("--vad", choices=VAD_BACKENDS, help="VAD backend")
    parser.add_argument("--silence-ms", type=int,
                        help="silence that ends a phrase (default: 500)")
    parser.add_argument("--no-enter", action="store_true",
                        help="ignore the keyword; never press Enter")
    parser.add_argument("--prose", action="store_true",
                        help="dictate ordinary text with punctuation and phrase spacing")
    parser.add_argument("--keep-punctuation", action="store_true",
                        help="keep trailing punctuation in command mode")
    parser.add_argument("--dry-run", action="store_true",
                        help="print what would be typed; never touch a pane")
    parser.add_argument("--no-tab-status", action="store_true",
                        help="do not show the status colour in the Windows Terminal tab")
    parser.add_argument("--wt-session",
                        help="our own pane's GUID, if WT_SESSION is unset")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    overrides = {
        "language": args.language,
        "model": args.model,
        "compute_type": args.compute_type,
        "beam_size": args.beam_size,
        "gpu_index": args.gpu,
        "device": args.device,
        "vad": args.vad,
        "silence_ms": args.silence_ms,
        "dictation_mode": "prose" if args.prose else None,
        "keyword_enter": False if args.no_enter else None,
        "strip_trailing_punctuation": False if args.keep_punctuation else None,
        "dry_run": True if args.dry_run else None,
        "verbose": True if args.verbose else None,
        "tab_status": False if args.no_tab_status else None,
    }
    return load(args.config, overrides=overrides)


class LevelMeter:
    """Under --verbose, one line a second: what the microphone actually hears.

    Without it a muted headset and a broken pipeline look identical — nothing
    at all is printed. Speech shows up as vad jumping towards 1.0; the
    segmenter opens a phrase at threshold_start.
    """

    def __init__(self, sample_rate: int) -> None:
        self._period = sample_rate          # samples per report
        self._reset()

    def _reset(self) -> None:
        self._count = 0
        self._sumsq = 0.0
        self._peak = 0
        self._vad_max = 0.0

    def add(self, frame, probability: float) -> None:
        samples = frame.astype("float64")
        self._count += samples.size
        self._sumsq += float((samples * samples).sum())
        self._peak = max(self._peak, int(abs(samples).max()) if samples.size else 0)
        self._vad_max = max(self._vad_max, probability)
        if self._count >= self._period:
            log.debug("mic  rms %s  peak %s  vad max %.2f",
                      _dbfs((self._sumsq / self._count) ** 0.5), _dbfs(self._peak),
                      self._vad_max)
            self._reset()


def _dbfs(value: float) -> str:
    if value <= 0:
        return "  -inf dB"
    return f"{20 * math.log10(value / 32768):6.1f} dB"


def segmenter_loop(
    cfg: Config,
    backend: vad.VadBackend,
    frames: queue.Queue,
    segments: queue.Queue,
    ready: threading.Event,
    stop: threading.Event,
) -> None:
    segmenter = Segmenter(cfg, backend)
    meter = LevelMeter(cfg.sample_rate) if cfg.verbose else None
    while not stop.is_set():
        try:
            frame = frames.get(timeout=0.25)
        except queue.Empty:
            continue

        segment = segmenter.push(frame)
        if meter is not None:
            meter.add(frame, segmenter.last_probability)
        if segment is None:
            continue
        if not ready.is_set():
            log.info("model still loading, discarded %.1fs of speech",
                     segment.duration_ms / 1000)
            continue
        if segment.truncated:
            log.warning("phrase hit the %.0fs limit and was cut",
                        cfg.max_utterance_ms / 1000)

        try:
            segments.put_nowait(segment)
        except queue.Full:
            # Bounded on purpose: an unbounded backlog would deliver stale
            # commands to a shell minutes later.
            try:
                segments.get_nowait()
            except queue.Empty:
                pass
            segments.put_nowait(segment)
            log.warning("transcription backlog full, dropped the oldest phrase")


def hook_line() -> str:
    return f'. "{HOOK_PATH}"'


def print_hook() -> int:
    print("Add this to your PowerShell profile so whisper-win can tell which")
    print("pane you are working in:\n")
    print("    " + hook_line())
    print("\nOr let it do that for you:  whisper-win --install-hook")
    return 0


def _profile_path(shell: str) -> Path | None:
    import subprocess
    try:
        out = subprocess.run(
            [shell, "-NoLogo", "-NoProfile", "-Command", "$PROFILE"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout.strip()
    except FileNotFoundError:
        return None
    except Exception as exc:                        # noqa: BLE001
        print(f"could not ask {shell} where its profile lives: {exc}",
              file=sys.stderr)
        return None
    return Path(out) if out else None


def install_hook() -> int:
    """Append the hook to the profile of every installed PowerShell, once.

    Windows PowerShell 5.1 and PowerShell 7 use different profile files, and
    a pane may run either, so both get the hook.
    """
    paths: list[Path] = []
    for shell in ("powershell.exe", "pwsh.exe"):
        path = _profile_path(shell)
        if path is not None and path not in paths:
            paths.append(path)
    if not paths:
        print("could not find any PowerShell profile", file=sys.stderr)
        return 2

    for path in paths:
        existing = path.read_text(encoding="utf-8-sig") if path.is_file() else ""
        if HOOK_MARKER in existing or hook_line() in existing:
            print(f"already installed in {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n# {HOOK_MARKER}\n{hook_line()}\n")
        print(f"installed in {path}")
    print("Open a new Windows Terminal pane for it to take effect.")
    return 0

def banner(cfg: Config, own: str | None) -> None:
    log.info("whisper-win: language=%s vad=%s silence=%dms model=%s",
             cfg.language, cfg.vad, cfg.silence_ms, cfg.model)
    log.info("gpu=%d compute=%s beam=%d delivery=%s mode=%s",
             cfg.gpu_index, cfg.compute_type, cfg.beam_size, cfg.delivery, cfg.dictation_mode)
    log.info('say "Roger" on its own to press Enter: %s | join with space: %s | dry run: %s',
             "on" if cfg.keyword_enter else "off",
             "on" if cfg.join_with_space else "off",
             "yes" if cfg.dry_run else "no")
    if own:
        log.info("own pane %s will never be typed into", own[:8])
    elif cfg.delivery == "console":
        log.warning("WT_SESSION is unset — cannot exclude our own pane; "
                    "pass --wt-session if this is running inside Windows Terminal")


async def amain(cfg: Config, threads: list[threading.Thread], stop: threading.Event,
                ready: threading.Event, frames: queue.Queue, segments: queue.Queue,
                backend: vad.VadBackend, own: str | None,
                streaming: threading.Event, tab: TabStatus) -> None:
    loop = asyncio.get_running_loop()
    results: asyncio.Queue = asyncio.Queue()

    def emit(recognition) -> None:
        # Called from the ASR thread. Never block it on delivery.
        try:
            loop.call_soon_threadsafe(results.put_nowait, recognition)
        except RuntimeError:
            pass        # loop already closed, we are shutting down

    source = AudioSource(
        device=cfg.device,
        sample_rate=cfg.sample_rate,
        frame_samples=backend.frame_samples,
        frames=frames,
        stop=stop,
        host_api=cfg.host_api,
        streaming=streaming,
    )
    transcriber = Transcriber(cfg, segments=segments, emit=emit, ready=ready, stop=stop)

    threads.extend([
        threading.Thread(target=source.run, name="audio", daemon=True),
        threading.Thread(target=segmenter_loop,
                         args=(cfg, backend, frames, segments, ready, stop),
                         name="segmenter", daemon=True),
        threading.Thread(target=transcriber.run, name="asr", daemon=True),
        threading.Thread(target=tab.watch, args=(ready, streaming, stop),
                         name="tab-status", daemon=True),
    ])
    for thread in threads:
        thread.start()

    if cfg.dry_run:
        sink = DryRunSink(cfg, own)
    elif cfg.delivery == "foreground":
        sink = ForegroundSink(cfg, own)
    else:
        sink = ConsoleSink(cfg, own)

    # Ctrl-C is left entirely to Python. The Proactor loop wakes for signals on
    # its own, so a KeyboardInterrupt arrives here within milliseconds even
    # while nothing at all is being dictated — measured, because the obvious
    # worry is that the loop sits in an IOCP wait and never runs bytecode.
    await sink.run(results)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # A console gets UTF-8 for free, but the moment this log is redirected to a
    # file or a pipe Python falls back to the ANSI codepage and the first
    # Russian transcription raises UnicodeEncodeError from inside logging.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    if args.print_hook:
        return print_hook()
    if args.install_hook:
        return install_hook()
    if args.install_profile:
        return install_profile()
    if args.list_devices:
        print(describe_devices())
        return 0

    try:
        cfg = config_from_args(args)
    except ValueError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    # --verbose means "more from us", not "everything from asyncio and urllib3".
    logging.getLogger("whisper_win").setLevel(
        logging.DEBUG if cfg.verbose else logging.INFO)
    for noisy in ("httpx", "httpcore", "urllib3", "asyncio",
                  "huggingface_hub", "filelock",
                  # faster_whisper logs "Processing audio with duration ..." and
                  # the detected language at INFO, once per phrase. That is the
                  # same flood the Mac version silenced with verbose=None, only
                  # through a logger rather than a progress bar.
                  "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Unconditional, dry run included: a dry run still loads the model and still
    # transcribes. And a missing cuDNN sub-library does not raise — it aborts
    # the process from inside cuDNN's dispatcher — so it has to be caught here
    # rather than by the ASR thread's "log it and carry on" handler.
    try:
        cuda_dlls.prepare(cfg)
    except ValueError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    own = own_session_id(args.wt_session)
    banner(cfg, own)

    backend = vad.build(cfg.vad, cfg.sample_rate)
    stop = threading.Event()
    ready = threading.Event()
    frames: queue.Queue = queue.Queue(maxsize=FRAME_QUEUE_SIZE)
    segments: queue.Queue = queue.Queue(maxsize=cfg.asr_queue_size)
    threads: list[threading.Thread] = []
    streaming = threading.Event()
    tab = TabStatus(enabled=cfg.tab_status, dry_run=cfg.dry_run)
    tab.set(ready=False)

    try:
        asyncio.run(amain(cfg, threads, stop, ready, frames, segments, backend, own,
                          streaming, tab))
    except KeyboardInterrupt:
        log.info("stopping")
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=3.0)
        tab.close()
        # The microphone is released when the audio thread leaves its stream.
        log.info("microphone released")
    return 0


if __name__ == "__main__":
    sys.exit(main())
