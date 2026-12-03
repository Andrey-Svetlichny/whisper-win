"""Key-event construction, without attaching to anybody's console.

The records themselves are the dangerous part: a wrong struct layout writes
garbage into a live shell's input buffer, and an LF where a CR belongs would
type a newline into a raw-mode reader instead of pressing Return.
"""

import ctypes

import pytest

from whisper_win import injector

KEY_EVENT = 0x0001
VK_RETURN = 0x0D


def units(records):
    """The UTF-16 code unit carried by each record, in order."""
    return [r.Event.KeyEvent.uChar.Value for r in records]


def test_the_struct_is_the_size_windows_expects():
    # 20 bytes on x64. If the layout drifts, every record written is garbage.
    assert ctypes.sizeof(injector.INPUT_RECORD) == 20


def test_one_down_up_pair_per_character():
    records = injector.records_for("ab", enter=False)
    assert len(records) == 4
    assert [r.Event.KeyEvent.bKeyDown for r in records] == [1, 0, 1, 0]
    assert units(records) == [ord("a"), ord("a"), ord("b"), ord("b")]


def test_every_record_is_a_key_event_with_a_repeat_count_of_one():
    for record in injector.records_for("hi", enter=True):
        assert record.EventType == KEY_EVENT
        assert record.Event.KeyEvent.wRepeatCount == 1
        assert record.Event.KeyEvent.dwControlKeyState == 0


def test_characters_carry_no_virtual_key_code():
    # A character is delivered by its unicode value alone; naming a virtual key
    # as well would make the shell see a second, different keystroke.
    for record in injector.records_for("x", enter=False):
        assert record.Event.KeyEvent.wVirtualKeyCode == 0
        assert record.Event.KeyEvent.wVirtualScanCode == 0


def test_enter_is_carriage_return_and_never_line_feed():
    records = injector.records_for("", enter=True)
    assert len(records) == 2
    for record in records:
        key = record.Event.KeyEvent
        assert key.wVirtualKeyCode == VK_RETURN
        assert key.uChar.Value == 0x000D          # CR
        assert key.uChar.Value != 0x000A          # never LF
        assert key.wVirtualScanCode != 0          # a real scan code, as a key press has


def test_enter_follows_the_text_in_one_batch():
    records = injector.records_for("ls", enter=True)
    # Text and Return in a single WriteConsoleInput call, so a phrase can never
    # be half delivered with the Return arriving on its own afterwards.
    assert len(records) == 2 * 2 + 2
    assert units(records)[-1] == 0x000D


def test_cyrillic_is_one_pair_per_character():
    records = injector.records_for("привет", enter=False)
    assert len(records) == 12
    assert units(records)[:2] == [0x043F, 0x043F]


@pytest.mark.parametrize("bad", [
    "echo \x1b[31m",        # escape introducer
    "rm -rf\n",             # newline
    "echo \x03",            # Ctrl-C
    "party \U0001f389",     # astral: would need a surrogate pair
])
def test_unsafe_text_never_becomes_records(bad):
    with pytest.raises(ValueError, match="unsafe"):
        injector.records_for(bad, enter=False)


def test_nothing_at_all_produces_nothing():
    assert injector.records_for("", enter=False) == []


# --- what a failure means -------------------------------------------------
def test_a_closed_pane_is_reported_as_gone():
    # AttachConsole answers ERROR_INVALID_PARAMETER for a PID that no longer
    # exists, which is not the error anyone would guess.
    assert "gone" in injector.describe(injector.ERROR_INVALID_PARAMETER)
    assert "gone" in injector.describe(injector.ERROR_INVALID_HANDLE)


def test_an_elevated_pane_says_so():
    assert "elevated" in injector.describe(injector.ERROR_ACCESS_DENIED)


# inject() itself is deliberately not called from the suite: it begins with
# FreeConsole(), which would detach the console of whoever is running pytest.
# Its failure paths are covered by describe() above and by a real pane in the
# manual check in the README.
