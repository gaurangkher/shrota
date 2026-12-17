"""Generate a 24-second synthetic test track with known pitch and accents."""
import sys
import wave

import numpy as np

from .test_engine import RATE, clicks, scale

if __name__ == "__main__":
    signal = .32*clicks([1]+[.2]*7, 120)
    signal += np.resize(scale(), len(signal))
    with open(sys.argv[1], "xb") as target, wave.open(target, "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", ""))
        out.writeframes((signal*32767).astype("<i2").tobytes())
