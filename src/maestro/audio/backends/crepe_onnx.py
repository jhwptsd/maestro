"""Run torchcrepe's CREPE network through ONNX Runtime (new file; used by audio/backends/crepe.py).

Why: the network is nearly all of CREPE's run time, and ONNX Runtime runs it (a) on any GPU PyTorch cannot use: DirectML
covers every DirectX 12 GPU on Windows, which is how an AMD or Intel GPU is used there, plus CUDA, ROCm and CoreML providers,
and (b) about twice as fast as PyTorch on the CPU (measured: 512 frames, full model 5.2 s vs 9.6 s, tiny 0.29 s vs 0.59 s;
outputs equal to 2e-7). Only the network is replaced: torchcrepe still does the framing and Maestro's decoder the decoding.

The model is exported once per capacity ("tiny" / "full") to models/onnx/crepe-<capacity>.onnx (needs torch and `onnx`;
the full model takes ~10 s and ~90 MB) with a FIXED batch of BATCH frames, which GPU providers handle best; inputs are padded
to it. If the export, the session or a run fails, crepe.py falls back to PyTorch on the CPU with a warning.
"""
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from maestro.utils.paths import bundled_models, models_root

BATCH = 512                                  # frames per network call (fixed shape)
FRAME = 1024                                 # samples per CREPE frame
_sessions = {}
_lock = threading.Lock()


def model_path(capacity):
    """Where the exported model is (or will be exported to): the models folder."""
    return models_root() / "onnx" / f"crepe-{capacity}.onnx"


def find_model(capacity):
    """An existing exported model: in the models folder, else shipped with the installed app (src/assets/models), else None."""
    for path in (model_path(capacity), bundled_models() / f"crepe-{capacity}.onnx"):
        if path.is_file():
            return path
    return None


def export(capacity, path=None):
    """Export torchcrepe's `capacity` model to ONNX (once; an existing file is kept) -> path."""
    import torch
    import torchcrepe
    found = None if path else find_model(capacity)
    if found:                                                    # exported already, or shipped with the app (which has no torch to export with)
        return found
    path = path or model_path(capacity)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    torchcrepe.load.model("cpu", capacity)
    model = torchcrepe.core.infer.model.eval()
    partial = path.with_suffix(".onnx.part")
    torch.onnx.export(model, (torch.zeros(BATCH, FRAME),), str(partial), input_names=["frames"], output_names=["probabilities"],
                      opset_version=17, dynamo=False)
    partial.replace(path)
    return path


def session(capacity, provider, copy=0):
    """An InferenceSession of the exported model on `provider` (CPUExecutionProvider as the fallback), cached. `copy` numbers extra sessions of
    the same model: CPU batches run in parallel, each in its own session (sharing one measured 35% slower: its threads contend on one allocator)."""
    import onnxruntime as ort
    key = (capacity, provider, copy)
    with _lock:
        if key not in _sessions:
            options = ort.SessionOptions()
            if provider != "CPUExecutionProvider":              # recommended for the DirectML provider, harmless for the rest
                options.enable_mem_pattern = False
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            else:                                               # one thread per run: make_run runs one batch per core instead (scales better than
                options.intra_op_num_threads = 1                # splitting each batch across cores: 1.5x faster on 4 cores)
            providers = [provider] + (["CPUExecutionProvider"] if provider != "CPUExecutionProvider" else [])
            _sessions[key] = ort.InferenceSession(str(export(capacity)), options, providers=providers)
        return _sessions[key]


def make_run(capacity, provider):
    """The network as a numpy function: run(frames (N, 1024) float32) -> probabilities (N, 360). No PyTorch is involved. Builds the session now so that a
    problem shows up before the audio is processed."""
    # CPU: batches run concurrently, one per core (ONNX Runtime releases the GIL); a GPU takes them in order
    workers = (os.cpu_count() or 1) if provider == "CPUExecutionProvider" else 1
    sessions = [session(capacity, provider, k) for k in range(workers)]

    def one(job):
        k, batch = job
        if len(batch) < BATCH:                                    # pad the last batch to the exported shape
            batch = np.concatenate([batch, np.zeros((BATCH - len(batch), FRAME), np.float32)])
        return sessions[k % workers].run(None, {"frames": batch})[0]

    def run(frames):
        x = np.asarray(frames, dtype=np.float32)
        batches = [x[i:i + BATCH] for i in range(0, len(x), BATCH)]
        with ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(one, enumerate(batches)))
        return np.concatenate([r[:len(b)] for r, b in zip(results, batches)]) if results else np.empty((0, 360), np.float32)

    return run

