"""Making CTranslate2 find its CUDA libraries on Windows.

This module exists because of one packaging gap. The ctranslate2 wheel ships
only three DLLs — `ctranslate2.dll`, `libiomp5md.dll` and `cudnn64_9.dll` — and
that last one is merely cuDNN's *dispatcher*: it loads `cudnn_graph64_9.dll`,
`cudnn_ops64_9.dll`, `cudnn_cnn64_9.dll` and the `cudnn_engines_*` set lazily, at
the first convolution. `cublas64_12.dll` is not in the wheel at all. So a plain
`pip install` produces a backend that imports cleanly, builds a WhisperModel
cleanly, and then dies the first time it encodes audio.

Two things make that failure nastier than it sounds:

* When the dispatcher cannot find a sub-library it prints
  `Could not locate cudnn_ops64_9.dll. Please make sure it is in your library
  path!` and **terminates the process**. There is no Python exception, so the
  daemon's usual "log it and carry on" posture cannot catch it. That is why
  `prepare()` is a startup preflight in the same fatal class as a config error,
  rather than something we discover on the first phrase.
* On Windows the pip CUDA wheels install into `site-packages/nvidia/*/bin`, not
  `/lib`, so the `LD_LIBRARY_PATH` / `nvidia.cudnn.lib` recipe from
  faster-whisper's README does not merely fail to help — it raises ImportError.

Three layers are applied, and each one covers a loader path the others miss.
"""

from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path

log = logging.getLogger("whisper_win")

# Kept forever: closing an add_dll_directory handle un-adds the directory, and
# these have to stay valid for as long as the process might load a CUDA library.
_DIRECTORY_HANDLES: list = []
_PREPARED: tuple[Path, Path] | None = None

# Loaded in dependency order, ahead of the first convolution. `cudnn64_9.dll`
# itself is deliberately not in this list — ctranslate2 bundles its own copy and
# is already linked against it; what it cannot find are the sub-libraries.
_CUBLAS_DLLS = ("cublas64_12.dll", "cublasLt64_12.dll")
_CUDNN_DLLS = (
    "cudnn_graph64_9.dll",
    "cudnn_ops64_9.dll",
    "cudnn_cnn64_9.dll",
    "cudnn_engines_precompiled64_9.dll",
    "cudnn_engines_runtime_compiled64_9.dll",
    "cudnn_heuristic64_9.dll",
)


def prepare(cfg=None) -> tuple[Path, Path]:
    """Put cuBLAS and cuDNN within reach, or raise ValueError saying how to fix it.

    Returns the two directories it settled on. Safe to call more than once.
    """
    global _PREPARED
    if _PREPARED is not None:
        return _PREPARED

    cublas_dir = _locate(
        "cublas", "cublas64_12.dll", getattr(cfg, "cublas_dir", None), "nvidia-cublas-cu12")
    cudnn_dir = _locate(
        "cudnn", "cudnn_ops64_9.dll", getattr(cfg, "cudnn_dir", None), "nvidia-cudnn-cu12")

    # nvrtc is optional: only the runtime-compiled cuDNN engines reach for it,
    # and a missing one degrades kernel choice rather than breaking the run.
    dirs = [cublas_dir, cudnn_dir]
    nvrtc_dir = _package_bin("cuda_nvrtc")
    if nvrtc_dir is not None:
        dirs.append(nvrtc_dir)

    # 1. Covers LoadLibraryEx calls made with LOAD_LIBRARY_SEARCH_USER_DIRS,
    #    which is how CPython loads an extension module and its link-time deps.
    for directory in dirs:
        _DIRECTORY_HANDLES.append(os.add_dll_directory(str(directory)))

    # 2. cuDNN's dispatcher opens its sub-libraries with a plain LoadLibrary that
    #    does not consult the add_dll_directory list at all. PATH is still part
    #    of the default search order, so it does reach this.
    os.environ["PATH"] = os.pathsep.join(
        [str(d) for d in dirs] + [os.environ.get("PATH", "")])

    # 3. The layer that actually holds. Once a module with a given base name is
    #    resident, the dispatcher's later LoadLibrary("cudnn_ops64_9.dll") is
    #    satisfied by the loader's already-loaded check and never searches.
    _preload(cublas_dir, _CUBLAS_DLLS)
    _preload(cudnn_dir, _CUDNN_DLLS)

    log.info("cuda libraries: cublas=%s cudnn=%s", cublas_dir, cudnn_dir)
    _PREPARED = (cublas_dir, cudnn_dir)
    return _PREPARED


# -- internals ---------------------------------------------------------------


def _locate(package: str, probe: str, explicit: str | None, pip_name: str) -> Path:
    """Find the directory holding `probe`, or explain how to install it."""
    if explicit:
        directory = Path(explicit).expanduser()
        if not (directory / probe).is_file():
            raise ValueError(f"{probe} is not in {directory} (from config)")
        return directory

    directory = _package_bin(package)
    if directory is not None and (directory / probe).is_file():
        return directory

    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path and (Path(cuda_path) / "bin" / probe).is_file():
        return Path(cuda_path) / "bin"

    raise ValueError(
        f"{probe} not found — CTranslate2 cannot run on the GPU without it. "
        f"Install it with `pip install {pip_name}`, or point cudnn_dir/cublas_dir "
        f"in config.toml at a directory that has it."
    )


def _package_bin(package: str) -> Path | None:
    """The `bin` directory inside an installed nvidia-* wheel, if there is one."""
    try:
        module = __import__(f"nvidia.{package}", fromlist=["__path__"])
    except ImportError:
        return None
    # These wheels ship pure namespace packages, so __file__ is None and only
    # __path__ says where they live.
    paths = list(getattr(module, "__path__", ()))
    if not paths:
        return None
    # `bin`, not `lib`: that is where these wheels put DLLs on Windows.
    directory = Path(paths[0]) / "bin"
    return directory if directory.is_dir() else None


def _preload(directory: Path, names: tuple[str, ...]) -> None:
    for name in names:
        path = directory / name
        if not path.is_file():
            # Not every cuDNN build ships every engine library. A genuinely
            # missing one shows up as the dispatcher's own fatal message, which
            # is more informative than anything we could raise here.
            log.debug("cuda library absent, skipping: %s", path)
            continue
        try:
            ctypes.WinDLL(str(path))
        except OSError as exc:
            raise ValueError(f"{name} is present but would not load: {exc}") from exc
