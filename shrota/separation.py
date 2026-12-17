"""Local time-frequency masking or explicit external vocal/drum separation."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .audio import decode, RATE, HOP


def split(signal):
    # Overlap-add soft masks. Compute the temporal neighborhood across batch edges.
    width = 480
    window = np.hanning(width)
    padded = np.pad(signal, width)
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::HOP]
    harmonic = np.zeros_like(padded)
    gain = np.zeros_like(padded)
    for i in range(0, len(frames), 512):
        start, end = max(0, i-6), min(len(frames), i+512)
        z = np.fft.rfft(frames[start:end+6]*window)
        mag = abs(z)
        if start == 0 or end+6 > len(frames):
            mag = np.pad(mag, ((6-(i-start), max(0,end+6-len(frames))), (0,0)), mode="edge")
        h = np.median(np.lib.stride_tricks.sliding_window_view(mag, 13, axis=0), axis=-1)
        p = np.median(np.lib.stride_tricks.sliding_window_view(
            np.pad(mag[6:-6], ((0,0),(5,5)), mode="edge"), 11, axis=1), axis=-1)
        mask = h**2 / (h**2+p**2+1e-16)
        filtered = np.fft.irfft(z[i-start:end-start]*mask)*window
        for k, row in enumerate(filtered, i):
            region = slice(k*HOP, k*HOP+width)
            harmonic[region] += row
            gain[region] += window**2
    harmonic = harmonic[width:-width]/gain[width:-width]
    return harmonic, signal-harmonic


def stems(path, audio, mode, directory, extras=None):
    if mode == "mix":
        return audio, audio
    if mode == "hpss":
        return split(audio)
    if mode == "demucs":
        with TemporaryDirectory() as tmp:
            try:
                subprocess.run([sys.executable, "-m", "shrota.demucs_runner",
                                "-n", "htdemucs", "--float32", "-o", tmp,
                                str(Path(path).resolve())], check=True, stdout=subprocess.DEVNULL)
            except (OSError, subprocess.CalledProcessError) as exc:
                raise ValueError("Demucs failed. Check the traceback above, model cache, "
                                 "and requirements-models.txt in this Python environment.") from exc
            return stems(path, audio, "stems", Path(tmp)/"htdemucs"/Path(path).stem, extras)
    if mode != "stems" or not directory:
        raise ValueError("Specify a stems directory with vocals.wav and drums.wav")
    tracks = []
    for name in ("vocals.wav", "drums.wav"):
        track = decode(Path(directory)/name)
        if abs(len(audio)-len(track)) > .05*RATE:
            raise ValueError(f"{name} length differs from the mix by more than 50 ms")
        tracks.append(np.pad(track[:len(audio)], (0, max(0, len(audio)-len(track)))))
    if extras is not None:
        for label in ("bass", "other"):
            source = Path(directory)/(label+".wav")
            if source.is_file():
                track = decode(source)
                if abs(len(audio)-len(track)) > .05*RATE:
                    raise ValueError(f"{source.name} length differs from the mix by more than 50 ms")
                extras[label] = np.pad(track[:len(audio)], (0,max(0,len(audio)-len(track))))
    return tuple(tracks)
