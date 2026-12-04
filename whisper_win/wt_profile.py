"""A "Whisper" Windows Terminal profile, installed as a settings fragment.

The profile gives the daemon's tab a microphone icon instead of the shell's, and
starts it through start.ps1. Windows Terminal reads every JSON file under
%LOCALAPPDATA%\\Microsoft\\Windows Terminal\\Fragments\\<app>\\ at start-up.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent
ICON_PATH = PACKAGE_DIR / "assets" / "whisper.png"
FRAGMENT_APP = "whisper-win"
# Fixed so that reinstalling updates the same profile instead of adding another.
PROFILE_GUID = "{" + str(uuid.uuid5(uuid.NAMESPACE_URL, "https://github.com/whisper-win/profile")) + "}"


def fragment_path() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return (Path(base) / "Microsoft" / "Windows Terminal" / "Fragments"
            / FRAGMENT_APP / f"{FRAGMENT_APP}.json")


def default_shell() -> str:
    return "pwsh.exe" if shutil.which("pwsh.exe") else "powershell.exe"


def profile_fragment(repo: Path = REPO_DIR, shell: str | None = None) -> dict:
    shell = shell or default_shell()
    start = repo / "start.ps1"
    return {
        "profiles": [{
            "guid": PROFILE_GUID,
            "name": "Whisper",
            "commandline": f'{shell} -NoLogo -ExecutionPolicy Bypass -File "{start}"',
            "startingDirectory": str(repo),
            "icon": str(repo / ICON_PATH.relative_to(REPO_DIR)),
            "tabTitle": "Whisper",
        }],
    }


def install_profile() -> int:
    path = fragment_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile_fragment(), indent=4), encoding="utf-8")
    print(f"installed the Whisper profile in {path}")
    print("Restart Windows Terminal, then open a new tab with the 'Whisper' profile.")
    return 0
