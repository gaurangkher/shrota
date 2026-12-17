"""Independent tonal evidence and percussion periodicity across pulse levels."""
import numpy as np
from .audio import RATE, HOP
from .melody import tonic_candidates
from .rhythm import CYCLES


def tonal_sources(lead_hz, bass_hz=None, accompaniment_hz=None, proxy=False):
    result = {}
    for label, hz in (("melody", lead_hz), ("low_band_proxy" if proxy else "bass", bass_hz), ("upper_band_proxy" if proxy else "accompaniment", accompaniment_hz)):
        if hz is None:
            continue
        good = hz[np.isfinite(hz) & (hz>0)]
        result[label] = dict(coverage=round(len(good)/len(hz),4),
                             candidates=tonic_candidates(good) if len(good)>=100 else [])
    return result


def tonal_bands(signal):
    # Complementary zero-phase FIR bands; neither is an isolated instrument.
    t = np.arange(-240,241)
    kernel = 2*180/RATE*np.sinc(2*180/RATE*t)*np.hamming(len(t))
    kernel /= kernel.sum()
    low = np.convolve(signal,kernel,mode="full")[240:240+len(signal)]
    return low, signal-low


def band_onsets(signal):
    frames = np.lib.stride_tricks.sliding_window_view(signal, 960)[::HOP]
    freqs = np.fft.rfftfreq(480, 1/RATE)
    bands = [(25, 180), (180, 900), (900, 6001)]
    previous = None
    rows = []
    for i in range(0,len(frames),512):
        spec = np.log1p(10*abs(np.fft.rfft(frames[i:i+512,240:720]*np.hanning(480))))
        if previous is None:
            previous = spec[:1]
        delta = np.maximum(0,np.diff(spec,axis=0,prepend=previous))
        rows.append(np.stack([delta[:,(freqs>=lo)&(freqs<hi)].mean(axis=1)
                              for lo,hi in bands],axis=1))
        previous = spec[-1:]
    return np.concatenate(rows)


def cycle_evidence(bands, pulses):
    """Look for repeating spectral onset envelopes, with divisor rejection.
    An acoustic periodicity can support a cycle duration, not identify a taal.
    """
    result = []
    if len(bands)<400 or np.max(bands)<.01:
        return result
    x = np.maximum(0,bands-np.median(bands,axis=0))
    active = x.std(axis=0) > .001
    if not active.any():
        return result
    x = x[:,active]
    x = np.stack([np.convolve(y,[1,2,3,2,1],mode="same") for y in x.T], axis=1)
    x = (x-x.mean(axis=0))/np.maximum(x.std(axis=0),1e-8)
    n = len(x)
    size = 1 << (2*n-1).bit_length()
    ac = np.fft.irfft(abs(np.fft.rfft(x,size,axis=0))**2,axis=0)[:n//3+1]
    ac = ac.mean(axis=1)/(n-np.arange(len(ac)))
    for pulse in pulses:
        bpm = pulse["bpm"]
        period = 6000/bpm
        scores = {}
        for count in range(1,17):
            center = round(count*period)
            radius = max(2, round(period*.09))
            lo, hi = max(1,center-radius), min(len(ac),center+radius+1)
            if lo>=hi:
                continue
            lag = lo+int(ac[lo:hi].argmax())
            score = float(ac[lag])
            scores[count]=score
            if (count in CYCLES and score>=.48 and
                    all(score>v+.10 for k,v in scores.items() if k<count and count%k==0)):
                result.append(dict(pulse_bpm=bpm, pulses=count, period_s=round(lag/100,2),
                                   correlation=round(score,3), compatible_taals=CYCLES[count]))
    result = sorted(result,key=lambda r:-r["correlation"])[:12]
    for item in result:
        alternatives = []
        for pulse in pulses:
            beats = item["period_s"]*pulse["bpm"]/60
            count = round(beats)
            if count in CYCLES and abs(beats-count)<.18:
                alternatives.append(dict(pulse_bpm=pulse["bpm"], pulses=count,
                                         compatible_taals=CYCLES[count]))
        item["alternative_countings"] = alternatives
    return result


def transitions(sections):
    changes = []
    for a,b in zip(sections,sections[1:]):
        p,q = a["rhythm"]["bpm"],b["rhythm"]["bpm"]
        if p is None or q is None or abs(p/q-1)<.05:
            continue
        ratios = [1/2,2/3,3/4,4/3,3/2,2,1/3,3,3/8,8/3]
        ratio = q/p
        changes.append(dict(boundary_s=b["start_s"], from_bpm=p,to_bpm=q,
            ratio=round(ratio,3),
            interpretation="related pulse levels" if any(abs(ratio/r-1)<.035 for r in ratios)
            else "possible tempo or pulse change", confirmed_taal_change=False))
    return changes
