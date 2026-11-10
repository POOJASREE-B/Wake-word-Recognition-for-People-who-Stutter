"""Frozen pretrained speech embedding (Google speech-embedding as shipped with openWakeWord, Apache-2.0).

wave -> 32-band mel (10 ms hop, ONNX) -> 76-frame windows -> 96-d embedding every `stride` mel frames.
The embeddings are the input of a small trainable head (EmbFrameModel) with the SAME interface as the CNN/CRNN
frame models, so the decoder, verifier, livesim and the page work unchanged."""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .config import CLASSES, SR
from .features import n_frames

WIN_MEL, EMB = 76, 96
_SESS = {}
_EMB_CACHE: "OrderedDict[int, np.ndarray]" = OrderedDict()   # window embeddings, least recently used dropped first
_EMB_CACHE_MAX = 20000                                    # about 8 MB
_EMB_LOCK = threading.Lock()
URL = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/{}.onnx"


def _path(name):
    for d in (os.environ.get("WW_PRETRAINED", ""), str(Path(__file__).resolve().parent.parent / "pretrained")):
        if d and (Path(d) / f"{name}.onnx").exists():
            return str(Path(d) / f"{name}.onnx")
    d = Path(__file__).resolve().parent.parent / "pretrained"
    d.mkdir(exist_ok=True)
    import urllib.request
    urllib.request.urlretrieve(URL.format(name), str(d / f"{name}.onnx"))
    return str(d / f"{name}.onnx")


def _sess(name):
    if name not in _SESS:
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = 2
        _SESS[name] = ort.InferenceSession(_path(name), o, providers=["CPUExecutionProvider"])
    return _SESS[name]


def mel(x: np.ndarray) -> np.ndarray:
    """(n,) float waveform in [-1, 1] -> (frames, 32) log-mel (the model's own scaling)."""
    s = _sess("melspectrogram")
    y = np.clip(np.asarray(x, np.float32), -1, 1) * 32767.0
    m = s.run(None, {"input": y[None]})[0]
    m = np.squeeze(m)
    return (m / 10.0 + 2.0).astype(np.float32)


def embed(x: np.ndarray, stride: int = 4) -> np.ndarray:
    """(n,) -> (K, 96): embedding for the window ending at mel frame 75 + k*stride (K may be 0 for short audio)."""
    x = np.asarray(x, np.float32)
    pad = np.zeros(SR // 2, np.float32)                    # half a second of context on both sides so short audio works
    m = mel(np.concatenate([pad, x, pad]))
    T = len(m)
    if T < WIN_MEL:
        return np.zeros((0, EMB), np.float32)
    starts = np.arange(0, T - WIN_MEL + 1, stride)
    w = np.stack([m[s:s + WIN_MEL] for s in starts])[..., None]
    # The live page sends the last few seconds of audio every 0.7 s, so most 76-frame windows are identical to ones
    # computed on the previous check. Each window's embedding is cached under the exact bytes of its mel input; only
    # windows never seen before are computed, so the output is bit-for-bit the same as without the cache.
    keys = [hash(wi.tobytes()) for wi in w]
    out = np.empty((len(w), EMB), np.float32)
    todo = []
    with _EMB_LOCK:
        for i, k in enumerate(keys):
            e = _EMB_CACHE.get(k)
            if e is None:
                todo.append(i)
            else:
                out[i] = e
                _EMB_CACHE.move_to_end(k)
    if todo:
        s = _sess("embedding_model")
        for j in range(0, len(todo), 32):        # batches of 32 windows: same output as larger batches, less memory
            idx = todo[j:j + 32]
            out[idx] = s.run(None, {"input_1": w[idx]})[0].reshape(-1, EMB)
        with _EMB_LOCK:
            for i in todo:
                _EMB_CACHE[keys[i]] = out[i].copy()
            while len(_EMB_CACHE) > _EMB_CACHE_MAX:
                _EMB_CACHE.popitem(last=False)
    return out


def centers(n_emb: int, stride: int = 4):
    """time (in 10 ms frames of the ORIGINAL audio) at the centre of each embedding window."""
    # window k covers padded mel frames [k*stride, k*stride+76); pad = 50 frames
    return np.arange(n_emb) * stride + WIN_MEL // 2 - 50
