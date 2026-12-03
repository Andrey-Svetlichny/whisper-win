"""A one-glance "will speech be typed?" indicator in the Windows Terminal tab.

The tab title carries the state as a coloured dot: yellow while the model is
loading, green while the model is loaded and the microphone is open, red when the
microphone is lost after start-up.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import TextIO

INITIALIZING = "\N{LARGE YELLOW CIRCLE} Whisper initializing"
ACTIVE = "\N{LARGE GREEN CIRCLE} Whisper"
DRY_RUN = "\N{LARGE GREEN CIRCLE} Whisper dry-run"
ERROR = "\N{LARGE RED CIRCLE} Whisper"


class TabStatus:
    def __init__(self, enabled: bool = True, dry_run: bool = False,
                 stream: TextIO | None = None) -> None:
        self._stream = stream if stream is not None else sys.stdout
        self._enabled = enabled and self._stream.isatty()
        self._dry_run = dry_run
        self._current: str | None = None
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self._enabled

    def title_for(self, ready: bool, streaming: bool) -> str:
        if not ready:
            return INITIALIZING
        if not streaming:
            return ERROR
        return DRY_RUN if self._dry_run else ACTIVE

    def set(self, ready: bool, streaming: bool = True) -> None:
        if not self._enabled:
            return
        title = self.title_for(ready, streaming)
        with self._lock:
            if title == self._current:
                return
            self._current = title
            self._write(f"\x1b]2;{title}\x07")

    def close(self) -> None:
        """Clear the title; the shell prompt restores its own."""
        if not self._enabled:
            return
        with self._lock:
            self._current = None
            self._write("\x1b]2;\x07")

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
