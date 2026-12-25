"""CREPE without PyTorch: framing, decoding and the network through ONNX Runtime, all in numpy (new file; used by audio/backends/crepe.py).

torchcrepe is a thin layer around the network: it frames the 16 kHz audio, normalises each frame, runs the network, masks the pitch bins outside the
allowed range and decodes. Maestro already replaced its decoder (a Viterbi path refined to sub-bin precision, no dither), and the network runs through ONNX
Runtime (crepe_onnx.py). This file does the rest in numpy, so a computer that has onnxruntime and the exported network needs neither PyTorch nor librosa (whose
Viterbi was the other dependency): the installed desktop app is hundreds of megabytes smaller.
The tests check it against torchcrepe frame by frame. Constants are torchcrepe's.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SAMPLE_RATE = 16000          # CREPE's input rate
WINDOW = 1024                # samples per frame
PITCH_BINS = 360
CENTS_PER_BIN = 20
CENTS_OFFSET = 1997.3794084376191        # cents of pitch bin 0
MAX_FMAX = 2006.0            # the highest pitch the network covers (Hz)
REFINE_BINS = 4              # bins either side of the Viterbi path used for the weighted average
CHUNK = 2048                 # frames normalised and sent to the network at a time (bounds memory)
_transition = None


def transition_matrix():
    """Viterbi transition matrix between the 360 bins: a triangle of width 12 bins, each row summing to 1 (torchcrepe's)."""
    global _transition
    if _transition is None:
        bins = np.arange(PITCH_BINS)
        t = np.maximum(12 - np.abs(bins[:, None] - bins[None, :]), 0).astype(float)
        _transition = t / t.sum(axis=1, keepdims=True)
    return _transition


def frame_count(n_samples, hop):
    return 1 + n_samples // hop


def frames(audio, hop, start=0, stop=None, index=None):
    """Normalised network input for frames start..stop (or exactly the frames in `index`) of `audio` (16 kHz mono): windows of 1024 samples every `hop`, the
    audio zero-padded by half a window at both ends, each window mean-centred and divided by its (unbiased) standard deviation, at least 1e-10, as torchcrepe does."""
    total = frame_count(len(audio), hop)
    stop = total if stop is None else min(stop, total)
    padded = np.pad(np.asarray(audio, np.float32), (WINDOW // 2, WINDOW // 2))
    windows = sliding_window_view(padded, WINDOW)[::hop]
    windows = windows[start:stop] if index is None else windows[index]
    windows = windows.astype(np.float32)                                                        # (frames, 1024), a copy
    windows -= windows.mean(axis=1, keepdims=True)
    windows /= np.maximum(1e-10, windows.std(axis=1, ddof=1, keepdims=True))
    return windows


def bin_range(fmin, fmax):
    """(first bin, one past the last bin) allowed for pitches fmin..fmax Hz."""
    def to_bin(f, rounding):
        return int(rounding((1200 * np.log2(f / 10.0) - CENTS_OFFSET) / CENTS_PER_BIN))
    return to_bin(fmin, np.floor), to_bin(fmax, np.ceil)


def viterbi(prob, transition):
    """Most likely state path through `prob` (states, frames) with `transition[i, j]` = P(j next | i now), uniform start: librosa.sequence.viterbi in numpy.
    CREPE's transitions only connect bins a few steps apart (a band around the diagonal), so each step looks at those few predecessors of every state instead of
    all of them (about 15 times less work than the dense version, with the same path: the predecessors left out have a probability of 1e-308)."""
    tiny = np.finfo(prob.dtype).tiny
    log_trans, log_prob = np.log(transition + tiny), np.log(prob + tiny)
    states, steps = prob.shape
    near = np.argwhere(transition > 0)
    half = int(np.abs(near[:, 0] - near[:, 1]).max())
    cols = np.arange(states)
    offsets = np.arange(-half, half + 1)[:, None]                            # predecessor of state j at offset d is j + d
    pred = cols[None, :] + offsets
    band = np.where((pred >= 0) & (pred < states), log_trans[pred.clip(0, states - 1), cols], -np.inf)        # (2 * half + 1, states)
    padded = np.full(states + 2 * half, -np.inf)
    window = sliding_window_view(padded, states)                              # window[k] is `value` shifted by k - half (a view of `padded`)
    padded[half:half + states] = log_prob[:, 0] - np.log(states)
    pointer = np.zeros((steps, states), dtype=np.int8)                       # which offset was the best predecessor
    for t in range(1, steps):
        scores = window + band
        best = scores.argmax(axis=0)
        pointer[t] = best
        padded[half:half + states] = log_prob[:, t] + scores[best, cols]
    path = np.empty(steps, dtype=np.int64)
    path[-1] = padded[half:half + states].argmax()
    for t in range(steps - 1, 0, -1):
        path[t - 1] = path[t] + pointer[t, path[t]] - half
    return path


def decode(probabilities, lowest, highest):
    """Network output (frames, 360) -> (bins, frequency in Hz, periodicity) per frame. Bins outside lowest..highest are ignored; the Viterbi path runs over the
    outputs normalised across bins, and each frame is refined to sub-bin precision by a weighted average of the bins around the path (no dither)."""
    probs = np.asarray(probabilities, dtype=np.float64)
    valid = np.zeros(PITCH_BINS, bool)
    valid[max(lowest, 0):min(highest, PITCH_BINS)] = True
    weights = np.where(valid, probs, 0.0).clip(min=0)
    emission = np.where(valid, weights + 1e-6, 0.0)
    emission /= np.maximum(emission.sum(axis=1, keepdims=True), 1e-12)
    bins = viterbi(emission.T, transition_matrix())
    pos = bins[:, None] + np.arange(-REFINE_BINS, REFINE_BINS + 1)
    inside = (pos >= 0) & (pos < PITCH_BINS)
    w = np.take_along_axis(weights, pos.clip(0, PITCH_BINS - 1), axis=1) * inside
    total = w.sum(axis=1)
    refined = np.where(total > 0, (w * pos).sum(axis=1) / np.maximum(total, 1e-9), bins.astype(float))
    frequency = 10 * 2 ** ((CENTS_PER_BIN * refined + CENTS_OFFSET) / 1200)
    return bins, frequency, probs[np.arange(len(bins)), bins]


def active_frames(audio, hop, floor_db):
    """Boolean mask over the CREPE frames: False where the window's RMS is more than `floor_db` below the loudest window (silence)."""
    total = frame_count(len(audio), hop)
    padded = np.pad(np.asarray(audio, np.float64), (WINDOW // 2, WINDOW // 2))
    c = np.concatenate([[0.0], np.cumsum(padded ** 2)])
    starts = np.arange(total) * hop
    rms = np.sqrt((c[starts + WINDOW] - c[starts]) / WINDOW)
    return rms > rms.max() * 10.0 ** (-floor_db / 20.0)


def predict(audio, hop, fmin, fmax, network, floor_db=None):
    """(f0 Hz, periodicity) per CREPE frame of 16 kHz mono `audio`. `network(frames (N, 1024)) -> (N, 360)` runs the model (crepe_onnx.make_run).
    floor_db: frames quieter than this below the loudest are not sent to the network (their output stays zero, a flat emission); this skips the
    rests of a piece, and the caller discards those frames anyway."""
    total = frame_count(len(audio), hop)
    out = np.zeros((total, 360), np.float32)
    keep = np.arange(total) if floor_db is None else np.flatnonzero(active_frames(audio, hop, floor_db))
    for i in range(0, len(keep), CHUNK):
        idx = keep[i:i + CHUNK]
        out[idx] = network(frames(audio, hop, index=idx))
    _, f0, periodicity = decode(out, *bin_range(fmin, fmax))
    return f0, periodicity
