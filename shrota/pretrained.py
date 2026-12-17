"""Optional published CREPE model. No implicit dependency install."""
import numpy as np
from time import monotonic
from .audio import RATE, WINDOW, HOP


def crepe_track(audio, model="full", progress=None):
    if model not in ("full", "tiny"):
        raise ValueError("CREPE model must be full or tiny")
    try:
        import torch
        import torchcrepe
    except ImportError as exc:
        raise ValueError("CREPE unavailable: install requirements-models.txt") from exc
    # CREPE calls the decoder once per inference batch. Wrap its normal
    # decoder for progress without changing the model, windowing or decoding.
    total = len(audio)//HOP + 1
    processed = 0
    started = last = monotonic()

    def decoder(probabilities):
        nonlocal processed, last
        result = torchcrepe.decode.viterbi(probabilities)
        processed += probabilities.shape[-1]
        now = monotonic()
        if progress and (now-last >= 5 or processed >= total or processed == probabilities.shape[-1]):
            fraction = min(1., processed/total)
            elapsed = now-started
            remaining = elapsed*(1/fraction-1)
            progress(f"CREPE {model}: {fraction:.1%} ({min(processed,total):,}/{total:,} frames), "
                     f"elapsed {elapsed:.0f}s, estimated remaining {remaining:.0f}s")
            last = now
        return result

    if progress:
        progress(f"CREPE {model} on CPU: processing {total:,} frames (10 ms hop)")
    # CREPE resamples internally and pads to center each 10ms frame at t=0.
    with torch.inference_mode():
        hz, confidence = torchcrepe.predict(
            torch.tensor(audio.copy(), dtype=torch.float32)[None], RATE,
            HOP, 70, 1000, model=model, decoder=decoder, batch_size=256, device="cpu",
            return_periodicity=True, pad=True)
    count = (len(audio)-WINDOW)//HOP+1
    hz = hz.cpu().numpy().reshape(-1)[4:4+count]
    confidence = confidence.cpu().numpy().reshape(-1)[4:4+count]
    if len(hz) != count or len(confidence) != count:
        raise ValueError("CREPE returned an unexpected frame count")
    frames = np.lib.stride_tricks.sliding_window_view(audio, WINDOW)[::HOP]
    gate = max(1e-5, .015*np.sqrt(np.mean(audio**2)))
    valid = (confidence >= .5) & (np.sqrt(np.mean(frames**2, axis=1)) > gate)
    return np.where(valid & np.isfinite(hz), hz, 0)
