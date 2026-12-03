"""Host-API selection, stream planning and frame fitting, with no real device.

The device table below is the one from the machine this was written on, MME
truncation and all: the same microphone appears under four host APIs, and MME
reports its name cut to 31 characters. Those two facts are the whole reason
audio_source pins WASAPI, so they are pinned here too.
"""

import queue
import threading

import numpy as np
import pytest

import whisper_win.audio_source as mod
from whisper_win.audio_source import AudioSource

HOSTAPIS = [
    {"name": "MME", "default_input_device": 1},
    {"name": "Windows DirectSound", "default_input_device": 6},
    {"name": "Windows WASAPI", "default_input_device": 12},
    {"name": "Windows WDM-KS", "default_input_device": 18},
]

DEVICES = [
    {"index": 0, "hostapi": 0, "name": "Microsoft Sound Mapper - Input",
     "max_input_channels": 2, "default_samplerate": 44100.0},
    # MME truncates at 31 characters: the real name ends "BT600)".
    {"index": 1, "hostapi": 0, "name": "Headset Microphone (Plantronics",
     "max_input_channels": 1, "default_samplerate": 44100.0},
    {"index": 6, "hostapi": 1, "name": "Headset Microphone (Plantronics BT600)",
     "max_input_channels": 1, "default_samplerate": 44100.0},
    {"index": 12, "hostapi": 2, "name": "Headset Microphone (Plantronics BT600)",
     "max_input_channels": 2, "default_samplerate": 48000.0},
    {"index": 14, "hostapi": 3, "name": "Microphone (Realtek HD Audio Mic input)",
     "max_input_channels": 2, "default_samplerate": 44100.0},
    {"index": 18, "hostapi": 3, "name": "Headset Microphone (Plantronics BT600)",
     "max_input_channels": 1, "default_samplerate": 16000.0},
]


class FakeWasapiSettings:
    def __init__(self, *, exclusive, auto_convert):
        self.exclusive = exclusive
        self.auto_convert = auto_convert


@pytest.fixture(autouse=True)
def fake_devices(monkeypatch):
    def query_hostapis(index=None):
        return HOSTAPIS if index is None else HOSTAPIS[index]

    def query_devices(index=None, kind=None):
        if index is None:
            return DEVICES
        return next(d for d in DEVICES if d["index"] == index)

    monkeypatch.setattr(mod.sd, "query_hostapis", query_hostapis)
    monkeypatch.setattr(mod.sd, "query_devices", query_devices)
    monkeypatch.setattr(mod.sd, "WasapiSettings", FakeWasapiSettings)


def make_source(sample_rate=16000, frame_samples=512):
    return AudioSource(
        device=None,
        sample_rate=sample_rate,
        frame_samples=frame_samples,
        frames=queue.Queue(),
        stop=threading.Event(),
    )


# --- host API selection ---------------------------------------------------
def test_wasapi_is_found_and_is_not_index_zero():
    assert mod.hostapi_index() == 2


def test_an_absent_host_api_says_what_is_available():
    with pytest.raises(RuntimeError, match="not available"):
        mod.hostapi_index("CoreAudio")


def test_only_wasapi_devices_are_listed():
    # Without this the same microphone shows up four times and "first match"
    # becomes a coin toss between host APIs.
    assert [d["index"] for d in mod.list_devices()] == [12]


def test_default_comes_from_wasapi_not_from_sd_default(monkeypatch):
    # sd.default.device[0] is MME's default (1) and would be the wrong device
    # *and* the wrong host API.
    monkeypatch.setattr(mod.sd, "default", type("D", (), {"device": [1, 3]})())
    assert mod.default_index() == 12


def test_name_matching_prefers_wasapi_over_the_duplicates():
    assert mod.resolve_device("Plantronics") == 12


def test_the_full_name_matches_only_because_mme_is_excluded():
    # "BT600" is exactly what MME's 31-character truncation loses, so this
    # search would fail against the MME entry and succeed against WASAPI.
    assert mod.resolve_device("BT600") == 12


def test_a_device_on_another_host_api_only_is_not_found():
    with pytest.raises(RuntimeError, match="no Windows WASAPI input device"):
        mod.resolve_device("Realtek")


def test_describe_mentions_the_host_api_and_the_hidden_duplicates():
    described = mod.describe_devices()
    assert "Windows WASAPI" in described
    assert "Headset Microphone (Plantronics BT600)" in described
    assert "MME" in described               # named as deliberately hidden


# --- stream planning ------------------------------------------------------
def test_device_that_accepts_the_target_rate_needs_no_resampling(monkeypatch):
    monkeypatch.setattr(mod.sd, "check_input_settings", lambda **kw: None)
    source = make_source()
    native, read_samples, up, down, extra = source._plan(12)
    assert (native, read_samples, up, down) == (16000, 512, 1, 1)
    assert source._resample is None          # scipy stays unimported


def test_device_at_48k_is_decimated_three_to_one(monkeypatch):
    monkeypatch.setattr(mod.sd, "check_input_settings", _refuse)
    source = make_source()
    native, read_samples, up, down, extra = source._plan(12)
    assert (native, up, down) == (48000, 1, 3)
    assert read_samples == 1536              # 512 output samples per read
    assert source._resample is not None      # scipy loaded on demand


def test_44100_gets_the_right_ratio(monkeypatch):
    monkeypatch.setattr(mod.sd, "check_input_settings", _refuse)
    native, read_samples, up, down, _ = make_source()._plan(14)
    assert (native, up, down) == (44100, 160, 441)
    assert read_samples == round(512 * 441 / 160)


def test_wasapi_settings_are_attached_and_convert_nothing(monkeypatch):
    monkeypatch.setattr(mod.sd, "check_input_settings", lambda **kw: None)
    _, _, _, _, extra = make_source()._plan(12)
    assert isinstance(extra, FakeWasapiSettings)
    # auto_convert would put WASAPI's own resampler back in the path, which is
    # the black box the decimation exists to avoid; exclusive would take the
    # microphone away from every other application.
    assert extra.auto_convert is False
    assert extra.exclusive is False


def test_no_wasapi_settings_for_a_device_on_another_host_api(monkeypatch):
    # sounddevice raises if WasapiSettings reaches a non-WASAPI device.
    monkeypatch.setattr(mod.sd, "check_input_settings", lambda **kw: None)
    _, _, _, _, extra = make_source()._plan(14)
    assert extra is None


def test_resampling_actually_yields_one_frame(monkeypatch):
    """End to end through scipy: 1536 samples at 48 kHz -> 512 at 16 kHz."""
    monkeypatch.setattr(mod.sd, "check_input_settings", _refuse)
    source = make_source()
    _, read_samples, up, down, _ = source._plan(12)

    tone = np.sin(np.arange(read_samples) * 2 * np.pi * 440 / 48000) * 8000
    out = source._resample(tone.astype(np.float32), up, down)
    out = np.clip(out, -32768, 32767).astype(np.int16)
    assert source._fit(out).size == 512
    assert np.abs(out).max() > 1000           # the signal survived, not zeroed


# --- frame fitting --------------------------------------------------------
@pytest.mark.parametrize("size, expected", [(510, 512), (512, 512), (600, 512)])
def test_fit_forces_the_exact_frame_length(size, expected):
    frame = np.ones(size, dtype=np.int16)
    assert make_source()._fit(frame).size == expected


def test_fit_pads_with_silence_not_garbage():
    fitted = make_source()._fit(np.ones(500, dtype=np.int16))
    assert fitted[:500].tolist() == [1] * 500
    assert fitted[500:].tolist() == [0] * 12


def _refuse(**kwargs):
    raise ValueError("Invalid sample rate")


# --- channels and the silence watchdog ---------------------------------------
def test_to_mono_averages_channels():
    block = np.array([[100, 300], [-200, -200], [32767, 32767]], dtype=np.int16)
    assert mod.to_mono(block).tolist() == [200, -200, 32767]
    assert mod.to_mono(block).dtype == np.int16


def test_to_mono_passes_a_single_channel_through():
    block = np.array([[5], [6]], dtype=np.int16)
    assert mod.to_mono(block).tolist() == [5, 6]


def _clock(monkeypatch, start=1000.0):
    now = [start]
    monkeypatch.setattr(mod.time, "monotonic", lambda: now[0])
    return now


def test_near_silence_counts_as_silence(monkeypatch, caplog):
    # A muted Poly headset sends a faint hiss, not zeros.
    now = _clock(monkeypatch)
    source = make_source()
    hiss = np.full(512, 40, dtype=np.int16)
    source._watch_for_silence(hiss)
    now[0] += mod.SILENCE_WARN_S + 1
    with caplog.at_level("WARNING", logger="whisper_win.audio_source"):
        source._watch_for_silence(hiss)
    assert any("silent" in r.getMessage() for r in caplog.records)


def test_speech_level_resets_the_silence_timer(monkeypatch, caplog):
    now = _clock(monkeypatch)
    source = make_source()
    source._watch_for_silence(np.zeros(512, dtype=np.int16))
    now[0] += mod.SILENCE_WARN_S - 1
    source._watch_for_silence(np.full(512, 2000, dtype=np.int16))
    now[0] += 5
    with caplog.at_level("WARNING", logger="whisper_win.audio_source"):
        source._watch_for_silence(np.zeros(512, dtype=np.int16))
    assert not caplog.records
