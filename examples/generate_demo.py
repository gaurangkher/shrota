"""Generate an original synthetic signal (not a performed raga or tabla theka)."""
import argparse
from pathlib import Path
import wave
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rate = 12000
    t = np.arange(rate * 24) / rate
    # Ascend/descend through a Yaman-compatible pitch set; no raga claim.
    steps = np.array([0, 2, 4, 6, 7, 9, 11, 12, 11, 9, 7, 6, 4, 2, 0, 0])
    f = 165 * 2 ** (steps[(t.astype(int) % len(steps))] / 12)
    phase = 2 * np.pi * np.cumsum(f) / rate
    envelope = np.minimum(1, np.minimum(t % 1, 1 - t % 1) / .04)
    beat = np.floor(t * 2).astype(int)
    click = np.exp(-60 * (t % .5)) * np.sin(2 * np.pi * 1100 * t)
    signal = .35 * envelope * (np.sin(phase) + .25 * np.sin(2 * phase)) + np.where(beat % 8 == 0, .3, .08) * click
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as target, wave.open(target, 'wb') as out:
        out.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        out.writeframes((np.clip(signal, -1, 1) * 32767).astype('<i2').tobytes())


if __name__ == '__main__':
    main()
