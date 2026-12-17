"""Decode local files and measure pitch and onset strength on a shared clock."""
from pathlib import Path
import subprocess

import numpy as np

RATE = 12000
HOP = 120
WINDOW = 960


def decode(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"File missing: {path}")
    try:
        proc = subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file",
            "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE),
            "-f", "f32le", "pipe:1"
        ], capture_output=True, check=True)
    except FileNotFoundError as exc:
        raise ValueError("Install FFmpeg and add it to PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError("Cannot decode audio: " + exc.stderr.decode(errors="replace")[:300]) from exc
    signal = np.frombuffer(proc.stdout, dtype="<f4")
    if signal.size < WINDOW or not np.isfinite(signal).all():
        raise ValueError("Need at least 80 ms of valid audio")
    return signal


def pitch(frames):
    # Normalized square difference function via zero-padded autocorrelation.
    x = frames - frames.mean(axis=1, keepdims=True)
    ac = np.fft.irfft(abs(np.fft.rfft(x, 2048)) ** 2)[:, :175]
    energy = np.pad(np.cumsum(x*x, axis=1), ((0, 0), (1, 0)))
    denom = energy[:, -1:] + energy[:, -1:-176:-1] - energy[:, :175]
    corr = 2 * ac / np.maximum(denom, 1e-10)
    peaks = (corr[:, 1:-1] > corr[:, :-2]) & (corr[:, 1:-1] >= corr[:, 2:])
    peaks[:, :10] = False
    scores = np.where(peaks, corr[:, 1:-1], 0)
    best = scores.max(axis=1)
    # Earliest strong peak limits octave drops.
    lag = 1 + (scores >= best[:, None] * .92).argmax(axis=1)
    rows = np.arange(len(x))
    a, b, c = (corr[rows, lag+i] for i in (-1, 0, 1))
    delta = .5 * (c-a) / np.maximum(2*b-a-c, 1e-10)
    hz = RATE / (lag + delta.clip(-.5, .5))
    return np.where((best >= .72) & (b >= .72) & (hz >= 69) & (hz <= 1100), hz, 0)


def features(signal, pitch_enabled=True):
    windows = np.lib.stride_tricks.sliding_window_view(signal, WINDOW)[::HOP]
    gate = max(1e-5, .015 * np.sqrt(np.mean(signal**2)))
    previous = None
    pitches, flux = [], []
    for offset in range(0, len(windows), 512):
        x = windows[offset:offset+512].astype(float)
        if pitch_enabled:
            hz = pitch(x)
            hz[np.sqrt(np.mean(x*x, axis=1)) < gate] = 0
            pitches.extend(hz)
        # Shorter, centered window for sharper transients.
        spec = np.log1p(10*abs(np.fft.rfft(x[:, 240:720]*np.hanning(480))))
        if previous is None:
            previous = spec[:1]
        flux.extend(np.maximum(0, np.diff(spec, axis=0, prepend=previous)).mean(axis=1))
        previous = spec[-1:]
    return np.array(pitches), np.array(flux)
