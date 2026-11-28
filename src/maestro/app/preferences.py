# Small settings of the app itself (new file): `app.json` in the user's config folder (the folder of feedback/settings.py), one JSON object.
import json
import os
import tempfile
from pathlib import Path

from maestro.feedback.settings import config_dir

SYNC_NUDGE_MS = "sync_nudge_ms"           # how far ahead of the video's reported time the charts and the skeleton are drawn, in milliseconds (can be negative)
LIMIT_MS = 400


def _path():
    return config_dir() / "app.json"


def load():
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def get(key, default=None):
    return load().get(key, default)


def set(key, value):
    data = {**load(), key: value}
    folder = config_dir()
    folder.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")           # write aside, then replace: never a half-written file
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, _path())
    finally:
        Path(tmp).unlink(missing_ok=True)


def sync_nudge():
    """The saved nudge in seconds, kept within +-LIMIT_MS."""
    value = get(SYNC_NUDGE_MS, 0)
    return max(-LIMIT_MS, min(LIMIT_MS, value if isinstance(value, (int, float)) else 0)) / 1000.0
