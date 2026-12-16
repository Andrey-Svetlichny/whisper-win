"""Choosing a target pane, and delivering into it.

Windows Terminal renders every pane into a single window and raises no
pane-focus event, so iTerm2's FocusMonitor has no equivalent and "the pane you
last focused" is not a question the platform will answer. What it *will* answer,
if we ask the shells themselves, is "the pane you last did something in" — and
for dictation that is arguably the better target anyway, since you dictate into
the shell you are working in.

So each shell stamps a small JSON file under
`%LOCALAPPDATA%\\whisper-win\\sessions\\<WT_SESSION>.json` from its prompt and from
its command-start hook, carrying the pane's WT_SESSION, the shell's PID and a
sequence number. This module reads that directory, drops entries whose process
has died, ignores our own pane, and takes the most recent of what is left.

Two consequences are worth stating plainly rather than hiding:

* Clicking into a pane and typing nothing does not update its stamp, so the
  previous pane stays the target until you actually do something there.
* Nothing in the public API says which pane is currently *visible*, so there is
  no faithful equivalent of iTerm2's "skip a buried pane". Recency is the proxy,
  and it is a decent one, because the user just acted there.
"""

from __future__ import annotations

import asyncio
import ctypes
import json
import logging
import os
import time
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path

from . import injector as injectorlib
from . import text as textlib
from .asr import Recognition
from .config import Config

log = logging.getLogger(__name__)

# How long a failed delivery waits before the next phrase is even attempted.
RETRY_BACKOFF_S = 0.5


def sessions_dir() -> Path:
    """Where the shell hooks write. LocalAppData: this is machine state, and
    following the user onto another machine would only mean stale PIDs."""
    local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local) / "whisper-win" / "sessions"


def own_session_id(explicit: str | None = None) -> str | None:
    """Our own pane, so we never type into ourselves.

    WT_SESSION is a per-pane GUID that Windows Terminal puts in every pane's
    environment. It is absent when the daemon is started outside a pane, in
    which case self-exclusion is simply not needed.
    """
    raw = explicit or os.environ.get("WT_SESSION")
    return raw.strip().lower() or None if raw else None


@dataclass(frozen=True)
class Session:
    wt_session: str
    pid: int
    kind: str
    cwd: str
    seq: int
    ts: float

    @property
    def key(self) -> tuple[float, int]:
        """Recency, most recent last.

        The timestamp leads, and it has to: `seq` counts prompts within one
        shell and restarts at 1 in every new pane, so comparing it across panes
        would mean a pane you have been using all day always outranks the one
        you just opened. It only breaks ties, where it is genuinely better than
        a wall clock with millisecond resolution.
        """
        return (self.ts, self.seq)


def process_alive(pid: int) -> bool:
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    handle = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        code = wintypes.DWORD(0)
        if not _kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == STILL_ACTIVE
    finally:
        _kernel32.CloseHandle(handle)


class TargetTracker:
    """Picks the pane to type into, and forgets the ones that have gone."""

    def __init__(
        self,
        own: str | None,
        *,
        directory: Path | None = None,
        alive=process_alive,
    ) -> None:
        self._own = own
        self._directory = directory or sessions_dir()
        self._alive = alive
        self._last: str | None = None

    def target(self) -> Session | None:
        candidates = [s for s in self._live_sessions() if s.wt_session != self._own]
        if not candidates:
            return None
        chosen = max(candidates, key=lambda s: s.key)
        if chosen.wt_session != self._last:
            log.info("target pane %s (pid %d) in %s",
                     chosen.wt_session[:8], chosen.pid, chosen.cwd or "?")
            self._last = chosen.wt_session
        return chosen

    # -- internals ----------------------------------------------------------
    def _live_sessions(self) -> list[Session]:
        sessions = []
        for path in sorted(self._directory.glob("*.json")):
            session = self._read(path)
            if session is None:
                continue
            if session.kind != "win" or session.pid <= 0:
                # Only a Windows PID can be attached to. This matters more than
                # it looks: a WSL shell knows its Linux PID, and that number
                # will happily collide with some unrelated Windows process that
                # we would then type a shell command into.
                continue
            if not self._alive(session.pid):
                # The shell exited without cleaning up — a closed pane, or one
                # killed outright. Nobody else will remove this.
                path.unlink(missing_ok=True)
                continue
            sessions.append(session)
        return sessions

    @staticmethod
    def _read(path: Path) -> Session | None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return Session(
                wt_session=str(raw["wt_session"]).strip().lower(),
                pid=int(raw["pid"]),
                kind=str(raw.get("kind", "win")),
                cwd=str(raw.get("cwd", "")),
                seq=int(raw.get("seq", 0)),
                ts=float(raw.get("ts", 0.0)),
            )
        except (OSError, ValueError, KeyError, TypeError):
            # A half-written or hand-edited file is not worth a traceback; the
            # hook rewrites it on the next prompt anyway.
            return None


def _delivery_text(cfg: Config, utterance: textlib.Utterance) -> str:
    text = utterance.text
    if cfg.prose and cfg.join_with_space and text and not utterance.send_enter:
        # Leave room for the separator within the console safety limit.
        return text[:textlib.MAX_LEN - 1].rstrip(" ") + " "
    return text


class ConsoleSink:
    """Types into the target pane's console input buffer."""

    def __init__(self, cfg: Config, own: str | None, *,
                 directory: Path | None = None) -> None:
        self._cfg = cfg
        self._tracker = TargetTracker(own, directory=directory)
        self._injector = injectorlib.Injector()
        self._last_session: str | None = None
        self._last_sent = 0.0
        self._sent_enter = True
        self._warned_denied = False

    async def run(self, results: asyncio.Queue) -> None:
        try:
            while True:
                recognition = await results.get()
                try:
                    await self._deliver(recognition)
                except asyncio.CancelledError:
                    raise
                except Exception:                   # noqa: BLE001
                    log.exception("delivery failed; continuing")
                    await asyncio.sleep(RETRY_BACKOFF_S)
        finally:
            self._injector.close()

    # -- internals ----------------------------------------------------------
    async def _deliver(self, recognition: Recognition) -> None:
        utterance = recognition.utterance
        session = self._tracker.target()
        if session is None:
            log.warning("no target session — open a pane with the shell hook "
                        "installed (whisper-win --print-hook)")
            return

        text = _delivery_text(self._cfg, utterance)
        if text and not self._cfg.prose and self._should_join(session.wt_session):
            text = " " + text
        if text and not textlib.is_console_safe(text):
            log.error("refusing to send unsafe text: %r", text)
            return

        try:
            # Text and Return travel in one WriteConsoleInput call, so a phrase
            # can never be half-delivered with the Enter arriving separately.
            await asyncio.to_thread(
                self._injector.send, session.pid, text, enter=utterance.send_enter)
        except OSError as exc:
            code = exc.errno or 0
            if code == injectorlib.ERROR_ACCESS_DENIED and not self._warned_denied:
                self._warned_denied = True
                log.error("cannot type into pane %s: %s",
                          session.wt_session[:8], injectorlib.describe(code))
            else:
                log.warning("dropped %r: %s", text, exc)
            return

        self._last_session = session.wt_session
        self._last_sent = time.monotonic()
        self._sent_enter = utterance.send_enter
        log.info("%s%s [%s, %.0f ms speech, %.2fs]",
                 text or "", " ⏎" if utterance.send_enter else "",
                 recognition.language, recognition.speech_ms, recognition.latency_s)

    def _should_join(self, session_id: str) -> bool:
        """A space before text that continues a line somebody is still writing."""
        return (
            self._cfg.join_with_space
            and not self._sent_enter
            and session_id == self._last_session
            and time.monotonic() - self._last_sent < self._cfg.join_window_s
        )


class ForegroundSink:
    """Types into whichever pane Windows Terminal has focused.

    Opt-in, for a single-pane setup. It cannot honour a target, so it is never
    selected automatically — see the note in injector.py.
    """

    def __init__(self, cfg: Config, own: str | None) -> None:
        self._cfg = cfg

    async def run(self, results: asyncio.Queue) -> None:
        while True:
            recognition = await results.get()
            utterance = recognition.utterance
            text = _delivery_text(self._cfg, utterance)
            try:
                await asyncio.to_thread(
                    injectorlib.send_foreground,
                    text, enter=utterance.send_enter)
            except asyncio.CancelledError:
                raise
            except (OSError, ValueError) as exc:
                log.warning("dropped %r: %s", text, exc)
                continue
            log.info("%s%s [%s]", text,
                     " ⏎" if utterance.send_enter else "", recognition.language)


class DryRunSink:
    """Prints what would be typed, and touches nothing."""

    def __init__(self, cfg: Config, own: str | None, *,
                 directory: Path | None = None) -> None:
        self._cfg = cfg
        self._tracker = TargetTracker(own, directory=directory)

    async def run(self, results: asyncio.Queue) -> None:
        while True:
            recognition = await results.get()
            utterance = recognition.utterance
            text = _delivery_text(self._cfg, utterance)
            if self._cfg.delivery == "foreground":
                where = "focused pane"
            else:
                session = self._tracker.target()
                where = f"pane {session.wt_session[:8]} (pid {session.pid})" if session \
                    else "no target pane"
            log.info("[dry run -> %s] %s%s [%s, %.0f ms speech, %.2fs]",
                     where, repr(text) if self._cfg.prose and text else text,
                     " ⏎" if utterance.send_enter else "",
                     recognition.language, recognition.speech_ms, recognition.latency_s)


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
_kernel32.GetExitCodeProcess.restype = wintypes.BOOL
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.CloseHandle.restype = wintypes.BOOL
