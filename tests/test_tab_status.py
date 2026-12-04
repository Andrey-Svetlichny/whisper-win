import io
import threading
from pathlib import Path

from whisper_win import wt_profile
from whisper_win.tab_status import ACTIVE, DRY_RUN, ERROR, INITIALIZING, TabStatus


class FakeTty(io.StringIO):
    def isatty(self):
        return True


def emitted(state):
    r, g, b = state.color[1:3], state.color[3:5], state.color[5:7]
    return f"\x1b]2;{state.title}\x07\x1b]4;264;rgb:{r}/{g}/{b}\x07"


def test_not_a_tty_writes_nothing():
    out = io.StringIO()
    tab = TabStatus(stream=out)
    tab.set(True)
    tab.close()
    assert out.getvalue() == ""


def test_states_set_title_and_tab_colour_only_on_change():
    out = FakeTty()
    tab = TabStatus(stream=out)
    tab.set(ready=False)
    tab.set(True, True)
    tab.set(True, True)
    tab.set(True, False)
    assert out.getvalue() == emitted(INITIALIZING) + emitted(ACTIVE) + emitted(ERROR)
    assert ACTIVE.title == ERROR.title == "Whisper"


def test_dry_run_state():
    out = FakeTty()
    TabStatus(dry_run=True, stream=out).set(True, True)
    assert out.getvalue() == emitted(DRY_RUN)


def test_close_restores_tab_colour_and_title():
    out = FakeTty()
    tab = TabStatus(stream=out)
    tab.set(True)
    tab.close()
    assert out.getvalue().endswith("\x1b]104;264\x07\x1b]2;\x07")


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
        if emitted(ACTIVE) in out.getvalue():
            break
        threading.Event().wait(0.02)
    stop.set()
    thread.join()
    assert emitted(ACTIVE) in out.getvalue()


def test_profile_fragment_points_at_repo():
    repo = Path(r"C:\tools\whisper-win")
    profile = wt_profile.profile_fragment(repo, shell="pwsh.exe")["profiles"][0]
    assert profile["guid"] == wt_profile.PROFILE_GUID
    assert profile["name"] == profile["tabTitle"] == "Whisper"
    assert profile["icon"] == str(repo / "whisper_win" / "assets" / "whisper.png")
    assert profile["startingDirectory"] == str(repo)
    assert profile["commandline"] == (
        rf'pwsh.exe -NoLogo -ExecutionPolicy Bypass -File "{repo}\start.ps1"')


def test_install_profile_writes_fragment(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert wt_profile.install_profile() == 0
    path = wt_profile.fragment_path()
    assert path.is_relative_to(tmp_path / "Microsoft" / "Windows Terminal" / "Fragments")
    assert wt_profile.PROFILE_GUID in path.read_text(encoding="utf-8")
    assert wt_profile.ICON_PATH.is_file()
