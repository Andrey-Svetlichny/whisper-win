import io
import threading

from whisper_win.tab_status import ACTIVE, DRY_RUN, ERROR, INITIALIZING, TabStatus


class FakeTty(io.StringIO):
    def isatty(self):
        return True


def test_not_a_tty_writes_nothing():
    out = io.StringIO()
    tab = TabStatus(stream=out)
    tab.set(True)
    tab.close()
    assert out.getvalue() == ""


def test_states_emit_title_only_on_change():
    out = FakeTty()
    tab = TabStatus(stream=out)
    tab.set(ready=False)
    tab.set(True, True)
    tab.set(True, True)
    tab.set(True, False)
    written = out.getvalue()
    assert written == (f"\x1b]2;{INITIALIZING}\x07\x1b]2;{ACTIVE}\x07"
                       f"\x1b]2;{ERROR}\x07")
    assert "\x1b]9;4" not in written


def test_dry_run_title():
    out = FakeTty()
    TabStatus(dry_run=True, stream=out).set(True, True)
    assert out.getvalue() == f"\x1b]2;{DRY_RUN}\x07"


def test_close_clears_title():
    out = FakeTty()
    tab = TabStatus(stream=out)
    tab.set(True)
    tab.close()
    assert out.getvalue().endswith("\x07\x1b]2;\x07")


def test_watch_follows_events():
    out = FakeTty()
    tab = TabStatus(stream=out)
    ready, streaming, stop = threading.Event(), threading.Event(), threading.Event()
    ready.set()
    streaming.set()
    stop.set()
    tab.watch(ready, streaming, stop)    # stop already set: no iterations
    assert out.getvalue() == ""
    stop.clear()
    thread = threading.Thread(target=tab.watch, args=(ready, streaming, stop, 0.01))
    thread.start()
    for _ in range(100):
        if ACTIVE in out.getvalue():
            break
        threading.Event().wait(0.02)
    stop.set()
    thread.join()
    assert ACTIVE in out.getvalue()
