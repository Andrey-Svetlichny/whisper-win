# whisper-win

Hands-free dictation into Windows Terminal. It listens continuously, cuts speech
into phrases with a VAD, transcribes each phrase locally with whisper on the GPU,
and types the result into the Windows Terminal pane you were last working in.

Saying **"Roger"** as a phrase of its own presses Return — so you read the line
first, then decide to run it. The keyword is never stripped out of a command,
which means a misheard word cannot execute anything.

```
you: "git status"        ->  git status        appears at the prompt
you: (read it)
you: "Roger"             ->  Return
```

This is the Windows Terminal counterpart of
[whisper-iterm](https://github.com/Andrey-Svetlichny/whisper-iterm), which does
the same thing for iTerm2 on Apple Silicon. Same UX, same safety properties; the
microphone, VAD, segmentation and text handling are shared, while the ASR
backend and the delivery mechanism are necessarily different.

## Requirements

- Windows 10 or 11, x64
- An NVIDIA GPU and driver 525 or newer. ~2.5 GB of VRAM in use.
- **Python 3.14, the standard build — not the free-threaded `3.14t`.**
  `pysilero-vad` ships only `abi3` wheels, which a free-threaded interpreter
  cannot load at all.
- Windows Terminal, and PowerShell in the panes you dictate into
- About 3 GB of disk: ~1.7 GB of model, ~1.3 GB of NVIDIA libraries

## Install

```powershell
winget install -e --id Python.Python.3.14
py -3.14 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install --no-deps faster-whisper==1.2.1
```

The `--no-deps` line is deliberate: faster-whisper pulls in `onnxruntime` (~120 MB)
purely for its own Silero VAD filter, which this project never uses — our
segmenter has already cut the phrase by the time the model sees it. Everything
faster-whisper actually imports is listed in `requirements.txt` instead.

**Use `py`, never a bare `python`.** Windows ships an `python.exe` alias stub in
`%LOCALAPPDATA%\Microsoft\WindowsApps` that redirects to the Store, and it sits
early on `PATH`; a bare `python` may well not be the interpreter you just
installed. (You can turn the stub off under Settings → Apps → Advanced app
settings → App execution aliases.)

Then install the shell hook, which is how the daemon knows which pane you are
working in:

```powershell
.venv\Scripts\python -m whisper_win --install-hook
```

That appends one `.` line to your PowerShell profile; `--print-hook` shows you
the line without writing anything. Open a new pane afterwards for it to take
effect. Panes without the hook are invisible to the daemon and will never be
typed into.

## Usage

Run it in its own pane, next to the one you want to dictate into:

```powershell
.\start.ps1
```

`start.ps1` runs `.venv\Scripts\python -m whisper_win` from the repository root
(where `config.toml` is looked up), passes every flag through, and warns if the
prompt hook is missing from your profile. It never types into its own pane. Useful flags:

| Flag | |
|---|---|
| `--dry-run` | log what would be typed, touch nothing |
| `--list-devices` | show input devices, by name |
| `--language ru` | pin the language, which also removes an encoder pass |
| `--prose` | dictate ordinary text with punctuation and a space after each phrase |
| `--no-enter` | ignore the keyword; never press Return |
| `-v` | log the metrics behind every accept and drop |
| `--no-tab-status` | do not show the status circle in the tab title |
| `--install-profile` | add a **Whisper** Windows Terminal profile with a mic icon |

The daemon's tab title starts with a status circle: 🟡 "Whisper initializing" while
the model loads, 🟢 "Whisper" once the model is loaded and the microphone
is open — speak and it will be typed — and 🔴 "Whisper" if the microphone is
lost; a dry run shows 🟢 "Whisper dry-run". If the shell prompt keeps
overwriting the title, set `suppressApplicationTitle` on that profile.

`--install-profile` writes a settings fragment to
`%LOCALAPPDATA%\Microsoft\Windows Terminal\Fragments\whisper-win\`, adding a
**Whisper** profile that runs `start.ps1` with a microphone icon
(`whisper_win\assets\whisper.png`) instead of the PowerShell one. Restart Windows
Terminal and open a tab with that profile; re-run the flag if you move the repository.

### Ordinary text and vocabulary

Run `.\start.ps1 --prose`, or set `dictation_mode = "prose"` in your config, to
dictate prose instead of commands. Whisper predicts punctuation from the speech;
pauses do not automatically become periods. Prose mode keeps the punctuation
and types one space after each phrase so the next phrase can continue the same
line even after a long pause or a restart. Set `join_with_space = false` if you
do not want that space. The default command mode still strips dangling
punctuation unless you pass `--keep-punctuation`. Saying “Roger” on its own
still presses Enter in either mode, unless you use `--no-enter`.

Add company names, people, and acronyms to the UTF-8 TOML config, for example
in `%APPDATA%\whisper-win\config.toml` (a repository-local `config.toml` takes
precedence):

```toml
vocabulary = ["Северный Контур", "Northwind Labs", "СКБ"]
```

Save and restart dictation to load the list. The terms hint at preferred
spellings in either mode; they do not force replacements. Put the most important
terms first, since an oversized list uses only the entries that fit the model's
prompt budget and logs a warning.

## How it works

```
WASAPI thread ──int16 frames──▶ segmenter thread ──utterances──▶ ASR thread
 (sounddevice)                  (Silero v6 VAD)                 (CTranslate2/CUDA)
                                                                      │
                       main thread: asyncio + ConsoleSink  ◀──────────┘
                                          │
                          detached, console-less injector process
                                          │  AttachConsole + WriteConsoleInputW
                                          ▼
                              the target pane's shell

  each shell ──prompt/Enter hook──▶ %LOCALAPPDATA%\whisper-win\sessions\<WT_SESSION>.json
```

**Delivery.** Windows Terminal has no scripting API, no plugin model and no way
to address a pane — but it hosts every pane's shell inside a real conhost
pseudoconsole with a genuine console input buffer, and the VT translation sits
between Windows Terminal and that conhost rather than between the conhost and
the shell. So `AttachConsole(shell_pid)` followed by `WriteConsoleInputW` puts
key events into the very buffer the conhost itself fills, and the shell cannot
tell them from typing. That buys the three properties that mattered about
iTerm2's API: one specific pane, no clipboard, and no dependence on which window
has focus — you can dictate into a pane while looking at your browser.

A process may only be attached to one console at a time, and the daemon has its
own, so the attaching is done by a helper process started with
`DETACHED_PROCESS`. It is long-lived, because a Python interpreter costs ~250 ms
to start and a warm round trip costs about 2 ms.

Text and Return travel in one `WriteConsoleInput` call, so a phrase is never
half-delivered with the Return arriving separately. Return is sent as **CR**,
never LF: CR is what the Return key produces, and raw-mode readers (PSReadLine,
fzf, vim) require it.

**Which pane.** Windows Terminal raises no pane-focus event, so "the pane you
last focused" is not a question the platform will answer. Instead each shell
reports for itself: the hook stamps a small JSON file from the prompt *and* from
the Enter key, and the daemon takes the most recently stamped pane that is not
its own and whose process is still alive. Stamping on Enter is what keeps a pane
running `vim` or a long build correctly targeted — it draws no further prompts,
but the stamp landed the moment the command started.

**Language and latency.** The encoder always runs on a mel padded to 30 seconds,
so a 2-second phrase costs the same encode as a long one, and automatic language
detection performs an *extra* full encoder pass before decoding. Reusing a
detected language for short phrases is therefore a latency optimisation here as
well as the accuracy one it was on the Mac, and pinning `--language ru` is worth
real milliseconds.

**Filtering.** Whisper invents confident text out of silence, so the library's
own `no_speech`/`logprob` gates are switched off and a stricter set applied in
`asr.py`: per-segment no-speech and logprob, a duration-weighted mean logprob
across the result, worst-segment compression ratio, plus a hallucination
blocklist and a repetition check. Every drop is logged with its reason, because
a silently eaten phrase looks exactly like a broken microphone.

## Troubleshooting

### CUDA libraries

The `ctranslate2` wheel ships only `ctranslate2.dll`, `libiomp5md.dll` and
`cudnn64_9.dll` — and that last one is merely cuDNN's *dispatcher*, which loads
`cudnn_ops64_9.dll` and friends lazily at the first convolution. `cublas64_12.dll`
is not in the wheel at all. So a plain install imports cleanly, builds the model
cleanly, and dies the first time it encodes audio. `cuda_dlls.py` exists to
prevent that, and runs as a startup preflight.

Three failures, each meaning something different:

- `Could not locate cudnn_ops64_9.dll. Please make sure it is in your library path!`
  — printed by cuDNN's dispatcher, which then **kills the process**. No Python
  traceback. Install `nvidia-cudnn-cu12`.
- `RuntimeError: Library cublas64_12.dll is not found or cannot be loaded` —
  install `nvidia-cublas-cu12`.
- `Invalid handle. Cannot load symbol cudnnCreateTensorDescriptor` — a cuDNN **8**
  is ahead of 9 on `PATH`, usually from an old CUDA Toolkit or another venv.

If you would rather use a system CUDA install, point `cudnn_dir` and `cublas_dir`
in `config.toml` at the directory holding the DLLs.

### Microphone

If nothing at all is printed while you speak — not even `dropped (…)` — run
`.\start.ps1 --dry-run -v`. It prints the microphone level and the peak VAD
score once a second. Speech should push `vad max` towards 1.0; a phrase opens
at 0.6.

Settings → Privacy & security → Microphone: both "Microphone access" and "Let
desktop apps access your microphone" must be on. A revoked grant does not raise
an error — it yields digital silence forever — so the daemon warns after 20
seconds of (near-)silence. A microphone muted in hardware looks identical.

**Poly / Plantronics headsets.** The Mute button changes meaning: while no
program has the microphone open it toggles *Open Mic* (hear-through) and the
headset says "Open mic on/off"; once a program opens the mic it toggles real
Mute ("Mute on/off"), and that state persists, e.g. from the last Teams call. A
muted headset sends exact zeros or a faint hiss, never an error. So start the
daemon first, then make sure you hear "Mute off".

`--list-devices` shows only WASAPI devices, which is deliberate: every
microphone appears once per host API, and PortAudio's Windows default is MME,
which truncates device names to 31 characters and will happily accept a 16 kHz
stream from a 48 kHz microphone by resampling it in the kernel mixer behind your
back. Pinning WASAPI is what makes the polyphase decimation in `audio_source.py`
actually run. Note that WASAPI only lists endpoints that are currently present,
so an unplugged microphone will not appear at all.

Unlike macOS, **Windows shows no always-on recording indicator** — only the
"recently accessed" list on the Privacy page. Stop the process before a
conversation you would rather not have transcribed.

### Disk and antivirus

Turning on Developer Mode (Settings → System → For developers) lets the Hugging
Face cache symlink its blobs instead of copying them, which is the difference
between ~1.7 GB and ~3.2 GB. Defender's real-time scan of the 1.6 GB `model.bin`
also adds several seconds to the very first load.

## What this cannot do that the iTerm2 version could

Stated plainly rather than papered over:

1. **There is no real focus tracking.** "The pane you last acted in" replaces
   "the pane you last focused", so clicking into a pane and typing nothing does
   not make it the target until you actually do something there.
2. **A hidden tab cannot be detected.** Windows Terminal is a single window with
   no public "which pane is visible" query, so there is no equivalent of
   iTerm2's skip-a-buried-pane rule. Recency is the proxy.
3. **Elevated panes cannot receive dictation.** An unelevated process cannot
   attach to an administrator shell's console, and running the daemon elevated
   to fix that is a bad trade.
4. **WSL panes are not supported.** A WSL shell knows only its Linux PID, and
   that number will collide with some unrelated Windows process — so the daemon
   refuses to address them rather than risk typing a command into the wrong one.
5. **Nothing in the OS gates this.** There is no Automation prompt to approve.
   The daemon is a process that can attach to your shells' consoles and
   synthesize input, and you should read `injector.py` before trusting it.

`delivery = "foreground"` exists for a single-pane setup and sends keystrokes to
whatever Windows Terminal currently has focused. It is never selected
automatically: mis-delivering a shell command to the wrong pane is worse than
dropping the phrase, which is the same judgement the macOS version made about
buried panes.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

169 of them, all hardware-free and model-free — no GPU, no microphone, no
Windows Terminal. They cover the parts where a bug is dangerous rather than
merely annoying: the keyword matcher and everything that could let a misheard
word execute something, the characters that must never reach a console input
buffer, the acceptance gate that decides whether a phrase is real, the key
records themselves, and the rules for choosing a pane.

Nothing leaves the machine except the one-time model download.
