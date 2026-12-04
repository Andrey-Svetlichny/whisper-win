"""A one-glance "will speech be typed?" indicator in the Windows Terminal tab.

The tab background carries the state: amber while the model is loading, green
while the model is loaded and the microphone is open, red when the microphone is
lost after start-up. Windows Terminal draws the tab from palette entry 264
(FRAME_BACKGROUND), which OSC 4 can set; versions without that entry ignore it
and only the title changes.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import NamedTuple, TextIO

TAB_COLOR_INDEX = 264


class State(NamedTuple):
    title: str
    color: str      # #rrggbb


INITIALIZING = State("Whisper initializing", "#c28a00")
ACTIVE = State("Whisper", "#2e7d32")
DRY_RUN = State("Whisper dry-run", "#2e7d32")
ERROR = State("Whisper", "#c62828")


def _osc_color(color: str) -> str:
    r, g, b = color[1:3], color[3:5], color[5:7]
    return f"\x1b]4;{TAB_COLOR_INDEX};rgb:{r}/{g}/{b}\x07"


class TabStatus:
    def __init__(self, enabled: bool = True, dry_run: bool = False,
                 stream: TextIO | None = None) -> None:
        self._stream = stream if stream is not None else sys.stdout
        self._enabled = enabled and self._stream.isatty()
        self._dry_run = dry_run
        self._current: State | None = None
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self._enabled

    def state_for(self, ready: bool, streaming: bool) -> State:
        if not ready:
            return INITIALIZING
        if not streaming:
            return ERROR
        return DRY_RUN if self._dry_run else ACTIVE

    def set(self, ready: bool, streaming: bool = True) -> None:
        if not self._enabled:
            return
        state = self.state_for(ready, streaming)
        with self._lock:
            if state == self._current:
                return
            self._current = state
            self._write(f"\x1b]2;{state.title}\x07{_osc_color(state.color)}")

    def close(self) -> None:
        """Restore the default tab colour and clear the title."""
        if not self._enabled:
            return
        with self._lock:
            self._current = None
            self._write(f"\x1b]104;{TAB_COLOR_INDEX}\x07\x1b]2;\x07")

    def watch(self, ready: threading.Event, streaming: threading.Event,
              stop: threading.Event, period: float = 0.5) -> None:
        """Thread body: follow the model and microphone state."""
        while not stop.is_set():
            self.set(ready.is_set(), streaming.is_set())
            time.sleep(period)

    def _write(self, text: str) -> None:
        try:
            self._stream.write(text)
            self._stream.flush()
        except (OSError, ValueError):
            self._enabled = False
