"""Typing into another pane's shell, by writing its console input buffer.

Windows Terminal has no scripting API and no way to address a pane, but it does
host every pane's shell inside a real conhost pseudoconsole with a genuine
console input buffer. The VT translation sits between Windows Terminal and that
conhost, *not* between the conhost and the shell, so `WriteConsoleInputW` puts
records into the very buffer the conhost itself fills from the pty pipe. The
shell cannot tell them apart from typing. That gives us what iTerm2's
`async_send_text` gave us: delivery to one specific pane, no clipboard, and no
dependence on which window happens to be focused.

The catch is that a process may be attached to only one console at a time, and
`AttachConsole` fails with ERROR_ACCESS_DENIED if it already has one. The daemon
runs in its own Windows Terminal pane so you can watch its log, which means it
*does* have a console, and calling `FreeConsole()` on it would permanently break
its stdio. So the attaching is done by a helper process started with
DETACHED_PROCESS — it owns no console, and is free to attach to anybody's. The
helper is long-lived rather than per-utterance because a Python interpreter
costs a quarter of a second to start, which is most of a phrase's latency
budget.

Two invariants come from text.py and are re-checked here, immediately before
anything is built: nothing but printable characters and spaces is ever emitted,
and Return is sent as CR. Never LF — CR is what the Return key produces, and
raw-mode readers (PSReadLine, fzf, vim) require it.
"""

from __future__ import annotations

import ctypes
import json
import logging
import subprocess
import sys
import threading
from ctypes import wintypes

from . import text as textlib

log = logging.getLogger(__name__)

# CreateProcess flags. DETACHED_PROCESS is the load-bearing one: it gives the
# helper no console of its own, which is the whole reason it exists.
DETACHED_PROCESS = 0x00000008
CREATE_NO_WINDOW = 0x08000000

KEY_EVENT = 0x0001
VK_RETURN = 0x0D
MAPVK_VK_TO_VSC = 0

GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
FILE_SHARE_READ = 0x00000001
FILE_SHARE_WRITE = 0x00000002
OPEN_EXISTING = 3
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

# The errors worth telling apart when an attach fails. A PID that no longer
# exists comes back as ERROR_INVALID_PARAMETER rather than anything that sounds
# like "no such process", which is worth writing down because it is the one a
# closed pane actually produces.
ERROR_ACCESS_DENIED = 5
ERROR_INVALID_HANDLE = 6
ERROR_GEN_FAILURE = 31
ERROR_INVALID_PARAMETER = 87


class _Char(ctypes.Union):
    # Value aliases UnicodeChar so a surrogate code unit can be assigned as a
    # plain integer; c_wchar would refuse to hold half a pair.
    _fields_ = [("UnicodeChar", ctypes.c_wchar),
                ("Value", ctypes.c_ushort),
                ("AsciiChar", ctypes.c_char)]


class KEY_EVENT_RECORD(ctypes.Structure):
    _fields_ = [("bKeyDown", wintypes.BOOL),
                ("wRepeatCount", wintypes.WORD),
                ("wVirtualKeyCode", wintypes.WORD),
                ("wVirtualScanCode", wintypes.WORD),
                ("uChar", _Char),
                ("dwControlKeyState", wintypes.DWORD)]


class _Event(ctypes.Union):
    # The other record types (mouse, resize, focus) are never written by us, and
    # a union is only as big as its largest member, so KEY_EVENT_RECORD alone
    # would understate it. They are all smaller, so this is exact.
    _fields_ = [("KeyEvent", KEY_EVENT_RECORD)]


class INPUT_RECORD(ctypes.Structure):
    _fields_ = [("EventType", wintypes.WORD), ("Event", _Event)]


# 20 bytes on x64. If this ever trips, the layout above stopped matching the C
# struct and every record written would be garbage.
assert ctypes.sizeof(INPUT_RECORD) == 20, ctypes.sizeof(INPUT_RECORD)


def records_for(text: str, *, enter: bool) -> list[INPUT_RECORD]:
    """Build the key events for `text`, optionally followed by Return.

    One key-down plus one key-up per UTF-16 code unit. Down-only would be
    enough for cooked input and for PSReadLine, but some raw-mode readers watch
    for the pair, and a released key is what really happened.
    """
    if not textlib.is_console_safe(text):
        raise ValueError(f"refusing to build records for unsafe text: {text!r}")

    records: list[INPUT_RECORD] = []
    # Encoded rather than iterated as characters so that anything outside the
    # BMP becomes its two surrogate units, one record each. normalize() already
    # drops those, so this is the belt to that pair of braces.
    units = text.encode("utf-16-le")
    for offset in range(0, len(units), 2):
        unit = units[offset] | (units[offset + 1] << 8)
        records.append(_key(True, 0, 0, unit))
        records.append(_key(False, 0, 0, unit))

    if enter:
        scan = _user32.MapVirtualKeyW(VK_RETURN, MAPVK_VK_TO_VSC)
        records.append(_key(True, VK_RETURN, scan, 0x000D))
        records.append(_key(False, VK_RETURN, scan, 0x000D))
    return records


def inject(pid: int, text: str, *, enter: bool) -> None:
    """Type `text` into the console owned by `pid`. Raises OSError on failure."""
    records = records_for(text, enter=enter)
    if not records:
        return

    with _ATTACH_LOCK:
        # Ignored if we have no console, which is the normal case for the
        # helper; it only matters if somebody runs this in-process.
        _kernel32.FreeConsole()
        if not _kernel32.AttachConsole(pid):
            raise OSError(ctypes.get_last_error(), f"AttachConsole({pid}) failed")
        try:
            handle = _kernel32.CreateFileW(
                "CONIN$", GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE, None, OPEN_EXISTING, 0, None)
            if handle == INVALID_HANDLE_VALUE:
                raise OSError(ctypes.get_last_error(), "opening CONIN$ failed")
            try:
                buffer = (INPUT_RECORD * len(records))(*records)
                written = wintypes.DWORD(0)
                ok = _kernel32.WriteConsoleInputW(
                    handle, buffer, len(records), ctypes.byref(written))
                if not ok:
                    raise OSError(ctypes.get_last_error(), "WriteConsoleInputW failed")
                if written.value != len(records):
                    raise OSError(0, f"wrote {written.value} of {len(records)} records")
            finally:
                _kernel32.CloseHandle(handle)
        finally:
            _kernel32.FreeConsole()


# --------------------------------------------------------------------------
# The opt-in second path: synthesized keystrokes to the focused window
# --------------------------------------------------------------------------
# This exists for a single-pane setup where per-pane targeting is meaningless.
# It cannot honour a target — SendInput goes wherever the focus is — so it is
# never used as an automatic fallback: mis-delivering a shell command to the
# wrong pane is worse than dropping the phrase, which is the same judgement the
# Mac version made about buried panes.
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
TERMINAL_IMAGE = "windowsterminal.exe"


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_void_p)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_void_p)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD),
                ("wParamH", wintypes.WORD)]


class _InputUnion(ctypes.Union):
    # All three are listed so the union is the size the API expects; MOUSEINPUT
    # is the largest, and leaving it out would make INPUT too small.
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _InputUnion)]


def terminal_has_focus() -> bool:
    """True when the foreground window belongs to Windows Terminal."""
    window = _user32.GetForegroundWindow()
    if not window:
        return False
    pid = wintypes.DWORD(0)
    _user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
    return _image_name(pid.value).lower() == TERMINAL_IMAGE


def send_foreground(text: str, *, enter: bool) -> None:
    """Type into whatever Windows Terminal currently has focused."""
    if not textlib.is_console_safe(text):
        raise ValueError(f"refusing to send unsafe text: {text!r}")
    if not terminal_has_focus():
        raise OSError(0, "Windows Terminal does not have focus")

    events: list[INPUT] = []
    units = text.encode("utf-16-le")
    for offset in range(0, len(units), 2):
        unit = units[offset] | (units[offset + 1] << 8)
        events.append(_keyboard(0, unit, KEYEVENTF_UNICODE))
        events.append(_keyboard(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
    if enter:
        events.append(_keyboard(VK_RETURN, 0, 0))
        events.append(_keyboard(VK_RETURN, 0, KEYEVENTF_KEYUP))
    if not events:
        return

    buffer = (INPUT * len(events))(*events)
    sent = _user32.SendInput(len(events), buffer, ctypes.sizeof(INPUT))
    if sent != len(events):
        raise OSError(ctypes.get_last_error(), f"SendInput sent {sent}/{len(events)}")


def _keyboard(vk: int, scan: int, flags: int) -> INPUT:
    event = INPUT()
    event.type = INPUT_KEYBOARD
    event.union.ki = KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags,
                                time=0, dwExtraInfo=None)
    return event


def _image_name(pid: int) -> str:
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    handle = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(260)
        buffer = ctypes.create_unicode_buffer(size.value)
        if not _kernel32.QueryFullProcessImageNameW(
                handle, 0, buffer, ctypes.byref(size)):
            return ""
        return buffer.value.rsplit("\\", 1)[-1]
    finally:
        _kernel32.CloseHandle(handle)


def describe(error: int) -> str:
    """What a failed attach actually means, in words worth logging."""
    if error == ERROR_ACCESS_DENIED:
        return ("access denied — the target pane is probably running elevated, "
                "and an unelevated process cannot inject into it")
    if error in (ERROR_INVALID_HANDLE, ERROR_GEN_FAILURE, ERROR_INVALID_PARAMETER):
        return "the target shell is gone"
    return f"windows error {error}"


# --------------------------------------------------------------------------
# The client side: a long-lived helper, respawned like a dropped connection
# --------------------------------------------------------------------------
class Injector:
    """Sends text to a pane via a detached, console-less helper process."""

    def __init__(self, *, timeout_s: float = 5.0) -> None:
        self._timeout_s = timeout_s
        self._process: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def send(self, pid: int, text: str, *, enter: bool) -> None:
        """Blocking. Raises OSError if the phrase could not be delivered."""
        with self._lock:
            request = json.dumps({"pid": pid, "text": text, "enter": enter})
            try:
                reply = self._exchange(request)
            except (OSError, ValueError) as exc:
                # A broken pipe means the helper died; the next call starts a
                # fresh one, exactly as the Mac version reconnected its socket.
                log.warning("injector helper failed (%s); restarting it", exc)
                self._shutdown()
                reply = self._exchange(request)

            if not reply.get("ok"):
                raise OSError(reply.get("code", 0), reply.get("error", "unknown"))

    def close(self) -> None:
        with self._lock:
            self._shutdown()

    # -- internals ----------------------------------------------------------
    def _exchange(self, request: str) -> dict:
        process = self._ensure()
        process.stdin.write(request + "\n")
        process.stdin.flush()
        line = process.stdout.readline()
        if not line:
            raise OSError("injector helper closed its output")
        return json.loads(line)

    def _ensure(self) -> subprocess.Popen:
        if self._process is not None and self._process.poll() is None:
            return self._process
        self._process = subprocess.Popen(
            [sys.executable, "-m", "whisper_win.injector"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            # No console of its own, and no window flashing up once per phrase.
            creationflags=DETACHED_PROCESS | CREATE_NO_WINDOW,
            text=True, encoding="utf-8", bufsize=1,
        )
        log.info("injector helper started (pid %d)", self._process.pid)
        return self._process

    def _shutdown(self) -> None:
        if self._process is None:
            return
        try:
            self._process.stdin.close()
            self._process.wait(timeout=2.0)
        except Exception:                           # noqa: BLE001 - it is going away
            self._process.kill()
        self._process = None


# --------------------------------------------------------------------------
# The helper process itself
# --------------------------------------------------------------------------
def serve() -> int:
    """Read one JSON request per line, inject it, answer on stdout."""
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            inject(int(request["pid"]), request["text"], enter=bool(request["enter"]))
            reply = {"ok": True}
        except OSError as exc:
            code = exc.errno or exc.winerror or 0
            reply = {"ok": False, "code": code, "error": describe(code)}
        except Exception as exc:                    # noqa: BLE001
            reply = {"ok": False, "code": 0, "error": str(exc)}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
    return 0


def _key(down: bool, vk: int, scan: int, unit: int) -> INPUT_RECORD:
    record = INPUT_RECORD()
    record.EventType = KEY_EVENT
    key = record.Event.KeyEvent
    key.bKeyDown = 1 if down else 0
    key.wRepeatCount = 1
    key.wVirtualKeyCode = vk
    key.wVirtualScanCode = scan
    key.uChar.Value = unit
    key.dwControlKeyState = 0
    return record


_ATTACH_LOCK = threading.Lock()

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32 = ctypes.WinDLL("user32", use_last_error=True)

_kernel32.FreeConsole.restype = wintypes.BOOL
_kernel32.AttachConsole.argtypes = [wintypes.DWORD]
_kernel32.AttachConsole.restype = wintypes.BOOL
_kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                  ctypes.c_void_p]
_kernel32.CreateFileW.restype = ctypes.c_void_p
_kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
_kernel32.CloseHandle.restype = wintypes.BOOL
_kernel32.WriteConsoleInputW.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                         wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
_kernel32.WriteConsoleInputW.restype = wintypes.BOOL
_kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
_kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
_user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
_user32.MapVirtualKeyW.restype = wintypes.UINT
_user32.GetForegroundWindow.restype = wintypes.HWND
_user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
_user32.GetWindowThreadProcessId.restype = wintypes.DWORD
_user32.SendInput.argtypes = [wintypes.UINT, ctypes.c_void_p, ctypes.c_int]
_user32.SendInput.restype = wintypes.UINT


if __name__ == "__main__":
    sys.exit(serve())
