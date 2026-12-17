"""Exploratory equal-tempered chroma, key and triad estimates (not a transcription)."""
import numpy as np
from .audio import RATE
from .musical import PITCH_NAMES

MODES = {"major": (0,2,4,5,7,9,11), "natural_minor": (0,2,3,5,7,8,10)}
TRIADS = {"major": (0,4,7), "minor": (0,3,7), "diminished": (0,3,6)}

def harmony(signal, source="mix"):
    """One-second chroma estimates from spectral peaks, with conservative abstention."""
    window = RATE
    spectra = []
    freqs = np.fft.rfftfreq(16384, 1/RATE)
    region = np.where((freqs >= 55) & (freqs <= 2000))[0]
    for offset in range(0, len(signal)-window+1, window):
        x = signal[offset:offset+window]
        if np.sqrt(np.mean(x*x)) < 1e-5:
            spectra.append(np.zeros(12))
            continue
        mag = abs(np.fft.rfft(x*np.hanning(window), 16384))
        peaks = region[(mag[region] >= mag[region-1]) & (mag[region] > mag[region+1])]
        if len(peaks):
            peaks = peaks[mag[peaks] >= .05*mag[peaks].max()]
        chroma = np.zeros(12)
        for p in peaks:
            a,b,c = mag[p-1:p+2]
            delta = np.clip(.5*(c-a)/max(2*b-a-c,1e-10), -.5,.5)
            f = (p+delta)*RATE/16384
            midi = 69+12*np.log2(f/440)
            if abs(midi-round(midi)) <= .35:
                # Favor strong low-frequency peaks over harmonic-rich overtones.
                chroma[int(round(midi))%12] += b/(1+f/400)
        spectra.append(chroma/(chroma.sum() or 1))
    if not spectra or not np.any(spectra):
        return dict(source=source, method="spectral peak chroma", key_hypotheses=[], chord_windows=[])
    chroma = np.array(spectra)
    avg = chroma.sum(axis=0)
    avg /= avg.sum()
    keys = []
    for root in range(12):
        for mode, degrees in MODES.items():
            inside = sum(avg[(root+i)%12] for i in degrees)
            tonic_triad = sum(avg[(root+i)%12] for i in (0, 4 if mode=="major" else 3, 7))
            keys.append(dict(tonic=PITCH_NAMES[root], mode=mode, scale_fit=round(float(inside),4),
                             heuristic_score=round(float(.7*inside+.2*tonic_triad+.1*avg[root]),4)))
    keys.sort(key=lambda k:-k["heuristic_score"])
    triads = [(root, mode, np.array([(root+i)%12 for i in degrees]))
              for root in range(12) for mode,degrees in TRIADS.items()]
    chords = []
    for t,row in enumerate(chroma):
        scores = sorted([(float(row[inds].sum()),root,mode,inds) for root,mode,inds in triads],
                        key=lambda x:-x[0])
        score,root,mode,inds = scores[0]
        margin = score-scores[1][0]
        # All three notes must be evidenced; near-ties are withheld.
        accepted = score >= .65 and margin >= .07 and min(row[inds]) >= .075
        chords.append(dict(start_s=t, end_s=t+1,
                           chord=(PITCH_NAMES[root]+" "+mode) if accepted else None,
                           template_fit=round(score,3), margin=round(margin,3)))
    return dict(source=source, method="spectral peak chroma, diatonic/triad templates; uncalibrated",
                key_hypotheses=keys[:5], chroma={n:round(float(v),4) for n,v in zip(PITCH_NAMES,avg)},
                chord_windows=chords, accepted_chord_windows=sum(bool(x["chord"]) for x in chords),
                limitation="Overtones, overlapping sources and non-triad chords can cause false fits; not a verified progression.")
