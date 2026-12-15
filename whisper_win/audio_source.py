"""Microphone capture: one thread, blocking reads, exact-size int16 frames.

Capturing at 48 kHz and decimating to 16 kHz is the *normal* path here, not the
exception. That is a deliberate consequence of pinning the host API to WASAPI,
and pinning it is what makes the rest of this module correct:

* PortAudio's Windows host-API table lists MME first, so it is what sounddevice
  picks by default. Under MME the kernel mixer accepts any sample rate you ask
  for, so `check_input_settings(samplerate=16000)` *succeeds* on a 48 kHz
  microphone and PortAudio quietly resamples through a black box of unknown
  quality — the polyphase path below would never run. WASAPI in shared mode
  without `auto_convert` refuses the rate outright, which is what we want: an
  honest error we can plan around.
* MME truncates device names to 31 characters (`WAVEINCAPS.szPname` is
  `MAXPNAMELEN`), so `Headset Microphone (Plantronics BT600)` arrives as
  `Headset Microphone (Plantronics` and substring matching silently misses.
  WASAPI reports the full endpoint name.
* Every physical microphone appears once per host API — four times over on this
  machine. Without filtering, "the first device whose name matches" is a coin
  toss between MME, DirectSound, WASAPI and WDM-KS.

Devices are always selected by *name*, never by index: indices renumber whenever
anything is plugged in or a virtual driver loads, and silently switching to a
loopback device such as "Stereo Mix" would mean transcribing system audio.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time

import numpy as np
import sounddevice as sd

log = logging.getLogger(__name__)

# A revoked microphone grant does not raise — it yields digital silence forever.
# A muted headset is nearly the same: a Poly/Plantronics headset in Mute sends
# exact zeros or a hiss far below speech, never an error. So "silent" means a
# peak below NEAR_SILENCE_PEAK (about -50 dBFS), not only exact zeros.
SILENCE_WARN_S = 20.0
NEAR_SILENCE_PEAK = 100

# The host API everything below is resolved against.
HOST_API = "Windows WASAPI"


def hostapi_index(host_api: str = HOST_API) -> int:
    for index, api in enumerate(sd.query_hostapis()):
        if api["name"] == host_api:
            return index
    available = ", ".join(a["name"] for a in sd.query_hostapis())
    raise RuntimeError(f"host API {host_api!r} is not available. Found: {available}")


def list_devices(host_api: str = HOST_API) -> list[dict]:
    api = hostapi_index(host_api)
    return [
        d for d in sd.query_devices()
        if d["max_input_channels"] > 0 and d["hostapi"] == api
    ]


def default_index(host_api: str = HOST_API) -> int:
    """WASAPI's own default input, not sd.default.device[0] — which is MME's."""
    index = sd.query_hostapis(hostapi_index(host_api))["default_input_device"]
    if index is None or index < 0:
        raise RuntimeError(f"no default input device on {host_api}")
    return index


def describe_devices(host_api: str = HOST_API) -> str:
    default = default_index(host_api)
    lines = [f"input devices on {host_api}:"]
    for device in list_devices(host_api):
        mark = "*" if device["index"] == default else " "
        lines.append(
            f" {mark} [{device['index']:>2}] {device['name']}  "
            f"({device['max_input_channels']} ch, {device['default_samplerate']:.0f} Hz)"
        )
    lines.append(
        '\n * = current system default input. Configure by name, e.g. device = "Plantronics"'
    )
    others = sorted(
        a["name"] for a in sd.query_hostapis() if a["name"] != host_api
    )
    lines.append(
        f"\nThe same microphones also appear under {', '.join(others)}; those are\n"
        "hidden on purpose — see the module docstring for why."
    )
    return "\n".join(lines)


def resolve_device(name: str | None, host_api: str = HOST_API) -> int:
    """Map a name substring to a live device index on the pinned host API."""
    if not name:
        return default_index(host_api)
    needle = name.casefold()
    for device in list_devices(host_api):
        if needle in device["name"].casefold():
            return device["index"]
    available = ", ".join(d["name"] for d in list_devices(host_api))
    raise RuntimeError(
        f"no {host_api} input device matching {name!r}. Available: {available}")


def _extra_settings(index: int):
    """WASAPI knobs, and only when the device really is a WASAPI one.

    `auto_convert` stays off because WASAPI's own sample-rate converter is
    exactly the black box we are avoiding; a refusal is more useful than a
    silent conversion. `exclusive` stays off because exclusive mode takes the
    microphone away from Teams and the browser, and fails outright if anything
    else already holds it — not acceptable for a daemon that runs all day.
    """
    if sd.query_devices(index)["hostapi"] != hostapi_index():
        return None
    return sd.WasapiSettings(exclusive=False, auto_convert=False)


def to_mono(block: np.ndarray) -> np.ndarray:
    """(n, channels) int16 -> (n,) int16, averaging the channels."""
    if block.ndim == 1:
        return block
    if block.shape[1] == 1:
        return block[:, 0]
    return block.astype(np.int32).mean(axis=1).round().astype(np.int16)


class AudioSource:
    """Pushes fixed-size int16 frames onto `frames` until `stop` is set."""

    def __init__(
        self,
        *,
        device: str | None,
        sample_rate: int,
        frame_samples: int,
        frames: queue.Queue,
        stop: threading.Event,
        host_api: str = HOST_API,
        streaming: threading.Event | None = None,
    ) -> None:
        self._device_name = device
        self._sample_rate = sample_rate
        self._frame_samples = frame_samples
        self._frames = frames
        self._stop = stop
        self._host_api = host_api
        self._streaming = streaming     # set while the input stream is open
        self.overflows = 0
        self.reopens = 0
        self._silent_since: float | None = None
        self._silence_warned = False
        self._resample = None       # set by _plan when the device refuses 16 kHz

    def run(self) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            try:
                self._capture_forever()
                backoff = 0.5
            except Exception as exc:                # noqa: BLE001 - device errors are varied
                if self._stop.is_set():
                    break
                self.reopens += 1
                log.warning("microphone read failed (%s); reopening in %.1fs", exc, backoff)
                time.sleep(backoff)
                backoff = min(backoff * 2, 10.0)

    # -- internals ----------------------------------------------------------
    def _capture_forever(self) -> None:
        index = resolve_device(self._device_name, self._host_api)
        native_rate, read_samples, up, down, extra = self._plan(index)
        info = sd.query_devices(index)
        channels = max(1, int(info["max_input_channels"]))

        log.info(
            "microphone: [%s] %s on %s at %d Hz, %d ch%s",
            index, info["name"], self._host_api, native_rate, channels,
            "" if up == down else f" -> {self._sample_rate} Hz (resampling {up}/{down})",
        )

        # The stream is opened with the device's own channel count and the
        # default (not "low") latency. Measured on a Plantronics BT600 under
        # WASAPI shared mode: channels=1 with latency="low" delivered audio at
        # the right level but with the voice destroyed (Silero <= 0.39, whisper
        # hallucinating "Thank you."), while channels=2 at the default latency,
        # same headset state, a minute later, gave Silero 1.00 and a clean
        # transcript. Which of the two was at fault was not isolated; both are
        # changed. The extra buffering costs tens of ms against a 500 ms
        # end-of-phrase pause.
        with sd.InputStream(
            device=index,
            channels=channels,
            samplerate=native_rate,
            dtype="int16",
            blocksize=read_samples,
            extra_settings=extra,
        ) as stream:
            if self._streaming is not None:
                self._streaming.set()
            try:
                while not self._stop.is_set():
                    block, overflowed = stream.read(read_samples)
                    if overflowed:
                        self.overflows += 1
                        if self.overflows % 50 == 1:
                            log.warning("PortAudio input overflow (%d so far)",
                                        self.overflows)

                    frame = to_mono(block)
                    if up != down:
                        frame = self._resample(frame.astype(np.float32), up, down)
                        frame = np.clip(frame, -32768, 32767).astype(np.int16)
                        frame = self._fit(frame)

                    self._watch_for_silence(frame)
                    try:
                        self._frames.put_nowait(frame)
                    except queue.Full:
                        # The segmenter is wedged; dropping is better than growing.
                        log.warning("frame queue full, dropping audio")
            finally:
                if self._streaming is not None:
                    self._streaming.clear()

    @staticmethod
    def _resampler():
        """Imported lazily: scipy costs seconds to import, and a device that
        happens to accept 16 kHz never needs it."""
        from scipy.signal import resample_poly

        return resample_poly

    def _plan(self, index: int) -> tuple[int, int, int, int, object]:
        """Pick a stream rate and the resampling ratio to reach sample_rate."""
        extra = _extra_settings(index)
        try:
            sd.check_input_settings(
                device=index, channels=1, dtype="int16",
                samplerate=self._sample_rate, extra_settings=extra,
            )
            return self._sample_rate, self._frame_samples, 1, 1, extra
        except Exception as exc:                    # noqa: BLE001
            native = int(round(sd.query_devices(index)["default_samplerate"]))
            log.info("device rejects %d Hz (%s); capturing at %d Hz",
                     self._sample_rate, exc, native)
            divisor = math.gcd(self._sample_rate, native)
            up, down = self._sample_rate // divisor, native // divisor
            read_samples = round(self._frame_samples * down / up)
            self._resample = self._resampler()
            return native, read_samples, up, down, extra

    def _fit(self, frame: np.ndarray) -> np.ndarray:
        """Resampling can be off by a sample; the VAD needs an exact length."""
        if frame.size == self._frame_samples:
            return frame
        if frame.size > self._frame_samples:
            return frame[: self._frame_samples]
        pad = np.zeros(self._frame_samples - frame.size, dtype=np.int16)
        return np.concatenate([frame, pad])

    def _watch_for_silence(self, frame: np.ndarray) -> None:
        if frame.size and int(np.abs(frame.astype(np.int32)).max()) >= NEAR_SILENCE_PEAK:
            self._silent_since = None
            self._silence_warned = False
            return
        now = time.monotonic()
        if self._silent_since is None:
            self._silent_since = now
        elif not self._silence_warned and now - self._silent_since > SILENCE_WARN_S:
            self._silence_warned = True
            log.warning(
                "microphone is (nearly) silent for %.0fs — is the headset muted? "
                "(Poly/Plantronics: the Mute button mutes only while a program has "
                "the mic open; otherwise it toggles Open Mic.) Also check "
                "Settings > Privacy & security > Microphone, where a revoked grant "
                "yields zeros rather than an error",
                now - self._silent_since,
            )
