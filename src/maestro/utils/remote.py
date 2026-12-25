# Free hosted services (Hugging Face Spaces) used instead of local models. Each call returns None when the service is unreachable,
# busy or answers unexpectedly, so callers fall back to the local implementation. No keys: public Gradio 3.x REST endpoints.
# Everything sent leaves the machine (the audio itself), which is why this is opt-in via MAESTRO_REMOTE=0 to disable.
import base64
import io
import json
import os
import urllib.request
from urllib.error import URLError

import numpy as np
from scipy.io import wavfile

DEMUCS_SPACE = os.environ.get("MAESTRO_DEMUCS_SPACE", "https://nakas-demucs-playground.hf.space")
TIMEOUT_S = 600                    # a free CPU Space separates slowly (about 20 s per second of audio at the time of writing)


def _fetch(url, payload=None):
    """GET (or POST of `payload` as JSON) with the standard library only (no extra dependency, works in the phone build)."""
    req = urllib.request.Request(url, json.dumps(payload).encode() if payload else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as reply:
        return reply.read()


def enabled():
    return os.environ.get("MAESTRO_REMOTE", "1") != "0"


def demucs_other(y, sr):
    """The 'other' stem (violin + orchestra) of a Demucs run on a public Space, mono at `sr`; None if unavailable."""
    if not enabled():
        return None
    try:
        buf = io.BytesIO()
        wavfile.write(buf, sr, (np.clip(y, -1, 1) * 32767).astype("<i2"))
        data = "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()
        reply = json.loads(_fetch(f"{DEMUCS_SPACE}/run/predict", {"data": [{"name": "in.wav", "data": data}]}))
        stem = reply["data"][3]["name"]                        # outputs: vocals, bass, drums, other
        rate, out = wavfile.read(io.BytesIO(_fetch(f"{DEMUCS_SPACE}/file={stem}")))
    except (URLError, OSError, KeyError, IndexError, ValueError):
        return None
    out = out.astype("float32") / 32768
    out = out.mean(1) if out.ndim > 1 else out
    if rate != sr:                                              # resample by interpolation (the harmonic mask is not sensitive to it)
        out = np.interp(np.linspace(0, len(out) - 1, int(len(out) * sr / rate)), np.arange(len(out)), out)
    out = np.resize(out, len(y))
    return out * float(y.std() / (out.std() + 1e-8))
