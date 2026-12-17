"""Small synthetic-trained F0 ranker for harmonic mixtures. No singer identification."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .audio import RATE, WINDOW, HOP

FFT = 4096


def candidates(x):
    mag = abs(np.fft.rfft(x*np.hanning(WINDOW), FFT))
    peaks = (mag[:, 1:-1] > mag[:, :-2]) & (mag[:, 1:-1] >= mag[:, 2:])
    indices = np.argsort(-np.where(peaks[:, 23:340], mag[:, 24:341], 0))[:, :6]+24
    rows = np.arange(len(x))[:, None]
    a, b, c = [mag[rows, indices+k] for k in (-1, 0, 1)]
    bins = indices + np.clip(.5*(c-a)/np.maximum(2*b-a-c, 1e-10), -.5, .5)
    # Sample harmonic and interharmonic support relative to local and global peaks.
    offsets = np.arange(.5, 6.1, .5)
    sample = mag[rows[..., None], np.rint(bins[..., None]*offsets).astype(int)]
    peak = mag.max(axis=1)[:, None, None]+1e-8
    inputs = np.concatenate([sample/peak, sample/(sample+b[..., None]+1e-8),
                             bins[..., None]/340, b[..., None]/(mag.mean(axis=1)[:,None,None]*50+1e-8)], axis=2)
    return np.where((b>a) & (b>=c), bins*RATE/FFT, 0), inputs


@lru_cache(maxsize=1)
def weights():
    with np.load(Path(__file__).with_name("ranker.npz"), allow_pickle=False) as model:
        return [model[k] for k in ("w", "bias", "v", "out")]


def track(audio):
    w, bias, v, out = weights()
    frames = np.lib.stride_tricks.sliding_window_view(audio, WINDOW)[::HOP]
    gate = max(1e-5, .015*np.sqrt(np.mean(audio**2)))
    result = []
    for i in range(0, len(frames), 512):
        x = frames[i:i+512]
        hz, features = candidates(x)
        hidden = np.tanh(np.einsum("ijk,kl->ijl", features, w)+bias)
        logits = np.einsum("ijk,k->ij", hidden, v)+out
        logits[hz == 0] = -np.inf
        rows = np.arange(len(x))
        best = logits.argmax(axis=1)
        valid = (logits[rows,best] > 1.1) & (np.sqrt(np.mean(x*x, axis=1)) > gate)
        result.extend(np.where(valid, hz[rows,best], 0))
    return np.array(result)
