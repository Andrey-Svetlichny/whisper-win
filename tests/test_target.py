"""Choosing the target pane, against a directory of stub session files.

No Windows Terminal, no live processes: the tracker takes its liveness check as
a parameter precisely so this can run anywhere. The cases mirror the ones the
macOS version had against fake iTerm2 objects — cold start, stickiness, a pane
that has closed, and never typing into ourselves.
"""

import json

import pytest

from whisper_win.wt_sink import Session, TargetTracker

ALIVE = lambda pid: True            # noqa: E731 - a stub, not a policy
DEAD = lambda pid: False            # noqa: E731


def stamp(directory, wt_session, pid, *, ts, seq=1, kind="win", cwd="C:\\Projects"):
    payload = {"wt_session": wt_session, "pid": pid, "kind": kind,
               "cwd": cwd, "seq": seq, "ts": ts}
    (directory / f"{wt_session}.json").write_text(json.dumps(payload), encoding="utf-8")


def tracker(directory, own=None, alive=ALIVE):
    return TargetTracker(own, directory=directory, alive=alive)


# --- cold start -----------------------------------------------------------
def test_no_sessions_at_all(tmp_path):
    assert tracker(tmp_path).target() is None


def test_a_single_pane_is_the_target(tmp_path):
    stamp(tmp_path, "aaa", 100, ts=10.0)
    assert tracker(tmp_path).target().pid == 100


# --- recency --------------------------------------------------------------
def test_the_most_recently_used_pane_wins(tmp_path):
    stamp(tmp_path, "aaa", 100, ts=10.0)
    stamp(tmp_path, "bbb", 200, ts=20.0)
    assert tracker(tmp_path).target().pid == 200


def test_a_long_lived_pane_does_not_outrank_a_freshly_used_one(tmp_path):
    # seq counts prompts *within* one shell and restarts at 1 in every new pane,
    # so ordering on it would mean the pane you have had open all day always
    # wins. Only the timestamp compares across panes.
    stamp(tmp_path, "old", 100, ts=10.0, seq=500)
    stamp(tmp_path, "new", 200, ts=20.0, seq=1)
    assert tracker(tmp_path).target().pid == 200


def test_seq_breaks_a_tied_timestamp(tmp_path):
    stamp(tmp_path, "aaa", 100, ts=10.0, seq=3)
    stamp(tmp_path, "bbb", 200, ts=10.0, seq=9)
    assert tracker(tmp_path).target().pid == 200


def test_the_choice_follows_the_user_to_another_pane(tmp_path):
    stamp(tmp_path, "aaa", 100, ts=10.0)
    stamp(tmp_path, "bbb", 200, ts=20.0)
    live = tracker(tmp_path)
    assert live.target().pid == 200
    stamp(tmp_path, "aaa", 100, ts=30.0)        # user goes back and runs something
    assert live.target().pid == 100


# --- never ourselves ------------------------------------------------------
def test_our_own_pane_is_never_the_target(tmp_path):
    stamp(tmp_path, "mine", 100, ts=30.0)       # ours, and the most recent
    stamp(tmp_path, "other", 200, ts=10.0)
    assert tracker(tmp_path, own="mine").target().pid == 200


def test_only_our_own_pane_means_no_target(tmp_path):
    stamp(tmp_path, "mine", 100, ts=30.0)
    assert tracker(tmp_path, own="mine").target() is None


def test_own_session_matching_is_case_insensitive(tmp_path):
    stamp(tmp_path, "AAA-BBB", 100, ts=30.0)
    assert tracker(tmp_path, own="aaa-bbb").target() is None


# --- panes that have gone -------------------------------------------------
def test_a_dead_pane_is_skipped_and_its_file_removed(tmp_path):
    stamp(tmp_path, "gone", 100, ts=30.0)
    assert tracker(tmp_path, alive=DEAD).target() is None
    assert not (tmp_path / "gone.json").exists()


def test_a_dead_pane_does_not_hide_a_live_one(tmp_path):
    stamp(tmp_path, "gone", 100, ts=30.0)       # more recent, but closed
    stamp(tmp_path, "live", 200, ts=10.0)
    alive = lambda pid: pid == 200              # noqa: E731
    assert tracker(tmp_path, alive=alive).target().pid == 200


def test_re_resolving_after_the_target_closes(tmp_path):
    stamp(tmp_path, "aaa", 100, ts=20.0)
    stamp(tmp_path, "bbb", 200, ts=10.0)
    closed: set[int] = set()
    live = tracker(tmp_path, alive=lambda pid: pid not in closed)

    assert live.target().pid == 100
    assert live.target().pid == 100             # stable while it is alive
    closed.add(100)
    assert live.target().pid == 200             # falls on to the survivor


# --- things that must never be typed into ---------------------------------
def test_a_wsl_pane_is_never_addressed(tmp_path):
    # A WSL shell only knows its Linux PID, and that number will happily collide
    # with an unrelated Windows process we would then type a command into.
    stamp(tmp_path, "wsl", 42, ts=30.0, kind="wsl")
    stamp(tmp_path, "win", 200, ts=10.0)
    assert tracker(tmp_path).target().pid == 200


@pytest.mark.parametrize("pid", [0, -1])
def test_a_nonsense_pid_is_skipped(tmp_path, pid):
    stamp(tmp_path, "bad", pid, ts=30.0)
    assert tracker(tmp_path).target() is None


# --- robustness -----------------------------------------------------------
def test_a_half_written_file_is_ignored_not_fatal(tmp_path):
    (tmp_path / "torn.json").write_text('{"wt_session": "torn", "pi', encoding="utf-8")
    stamp(tmp_path, "good", 200, ts=10.0)
    assert tracker(tmp_path).target().pid == 200


def test_an_empty_file_is_ignored(tmp_path):
    (tmp_path / "empty.json").write_text("", encoding="utf-8")
    assert tracker(tmp_path).target() is None


def test_a_file_missing_required_keys_is_ignored(tmp_path):
    (tmp_path / "partial.json").write_text('{"wt_session": "x"}', encoding="utf-8")
    assert tracker(tmp_path).target() is None


def test_a_missing_directory_is_not_an_error(tmp_path):
    assert tracker(tmp_path / "never-created").target() is None


# --- the value object -----------------------------------------------------
def test_recency_key_orders_by_time_then_sequence():
    older = Session("a", 1, "win", "", seq=99, ts=10.0)
    newer = Session("b", 2, "win", "", seq=1, ts=11.0)
    assert max([older, newer], key=lambda s: s.key) is newer
