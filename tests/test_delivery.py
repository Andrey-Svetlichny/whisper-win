"""Delivery with stubbed input and clocks; never touches a terminal pane."""

import asyncio
import logging
from types import SimpleNamespace

import pytest

from whisper_win import text, wt_sink
from whisper_win.asr import Recognition
from whisper_win.config import Config


def phrase(value="", *, enter=False):
    return Recognition(text.Utterance(value, enter), "ru", 1500, 0.1)


def run(sink, *phrases):
    remaining = iter(phrases)

    async def get():
        try:
            return next(remaining)
        except StopIteration:
            raise asyncio.CancelledError from None

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(sink.run(SimpleNamespace(get=get)))


@pytest.fixture
def console(monkeypatch):
    sent = []

    def send(pid, value, *, enter):
        sent.append((value, enter))

    monkeypatch.setattr(wt_sink.injectorlib, "Injector",
                        lambda: SimpleNamespace(send=send, close=lambda: None))

    def create(cfg):
        sink = wt_sink.ConsoleSink(cfg, "own")
        monkeypatch.setattr(sink._tracker, "target", lambda: wt_sink.Session(
            "target", 10, "win", "", 0, 0.0))
        return sink

    return create, sent


def test_console_prose_separates_after_pause_and_restart(console, monkeypatch):
    create, sent = console
    clock = SimpleNamespace(now=1.0)
    monkeypatch.setattr(wt_sink, "time", SimpleNamespace(monotonic=lambda: clock.now))
    cfg = Config(dictation_mode="prose")
    sink = create(cfg)
    run(sink, phrase("Первое."))
    clock.now += cfg.join_window_s + 20
    run(sink, phrase("Второе?"))
    run(create(cfg), phrase("Третье."), phrase(enter=True))
    assert sent == [("Первое. ", False), ("Второе? ", False),
                    ("Третье. ", False), ("", True)]


def test_console_commands_keep_existing_join_window(console, monkeypatch):
    create, sent = console
    clock = SimpleNamespace(now=1.0)
    monkeypatch.setattr(wt_sink, "time", SimpleNamespace(monotonic=lambda: clock.now))
    cfg = Config()
    sink = create(cfg)
    run(sink, phrase("git"), phrase("status"))
    clock.now += cfg.join_window_s + 1
    run(sink, phrase("git"), phrase(enter=True), phrase("ls"))
    assert sent == [("git", False), (" status", False), ("git", False),
                    ("", True), ("ls", False)]


def test_foreground_prose_keeps_spacing_within_the_input_limit(monkeypatch):
    sent = []
    monkeypatch.setattr(wt_sink.injectorlib, "send_foreground",
                        lambda value, *, enter: sent.append((value, enter)))
    cfg = Config(dictation_mode="prose", delivery="foreground")
    run(wt_sink.ForegroundSink(cfg, None), phrase("Первое."), phrase("x" * text.MAX_LEN))
    assert sent == [("Первое. ", False), ("x" * (text.MAX_LEN - 1) + " ", False)]


def test_prose_spacing_can_be_disabled(console):
    create, sent = console
    sink = create(Config(dictation_mode="prose", join_with_space=False))
    run(sink, phrase("Первое."), phrase("Второе."))
    assert sent == [("Первое.", False), ("Второе.", False)]


def test_dry_run_shows_the_prose_separator(caplog):
    caplog.set_level(logging.INFO, logger="whisper_win.wt_sink")
    cfg = Config(dictation_mode="prose", delivery="foreground", dry_run=True)
    run(wt_sink.DryRunSink(cfg, None), phrase("Первое."))
    assert "[dry run -> focused pane] 'Первое. '" in caplog.text
