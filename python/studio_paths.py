"""Locate writable data independently of packaged Python modules and resources."""

import os
from pathlib import Path
import sys

RESOURCE_ROOT = Path(__file__).resolve().parents[1]


def state_root():
    override = os.environ.get("VISION_STUDIO_STATE_DIR")
    if override:
        return Path(override).absolute()
    if not (RESOURCE_ROOT / "release.json").is_file():
        return RESOURCE_ROOT
    home = Path.home()
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        return (Path(local) if local else home / "AppData" / "Local") / "Vision Studio"
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "Vision Studio"
    data = os.environ.get("XDG_DATA_HOME")
    if data and Path(data).is_absolute():
        return Path(data) / "vision-studio"
    return home / ".local" / "share" / "vision-studio"


STATE_ROOT = state_root()
