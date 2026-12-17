"""Estimate a pulse and test whether accent patterns repeat over longer cycles."""
import numpy as np

CYCLES = {6: ["Dadra"], 7: ["Rupak"], 8: ["Keharwa"], 10: ["Jhaptal"],
          12: ["Ektaal"], 14: ["Deepchandi", "Dhamar"], 16: ["Teentaal"]}


GROUPS = {"Dadra": [3,3], "Rupak": [3,2,2], "Keharwa": [4,4],
          "Jhaptal": [2,3,2,3], "Ektaal": [2]*6, "Deepchandi": [3,4,3,4],
          "Dhamar": [5,2,3,4], "Teentaal": [4]*4}


def grouping(y, n):
    profile = np.array([y[i::n].mean() for i in range(n)])
    if profile.std() < 1e-8:
        return []
    observed = (profile-profile.mean())/profile.std()
    fits = []
    for name in CYCLES[n]:
        template = np.zeros(n)
        template[np.cumsum([0]+GROUPS[name][:-1])] = 1
        template = (template-template.mean())/template.std()
        score = max(float(np.mean(observed*np.roll(template, k))) for k in range(n))
        fits.append(dict(name=name, vibhag=GROUPS[name], boundary_fit=round(score,3)))
    return sorted(fits, key=lambda f: -f["boundary_fit"])


def refine(ac, lag):
    a, b, c = ac[lag-1:lag+2]
    return lag + float(np.clip(.5*(c-a)/max(2*b-a-c, 1e-9), -.5, .5))


def rhythm(flux):
    result = dict(bpm=None, laya=None, pulse_correlation=None, cycle_candidates=[], pulse_candidates=[])
    if len(flux) < 400 or flux.max() < .01:
        return result
    x = np.maximum(0, flux - np.median(flux))
    x = np.convolve(x, [1, 2, 3, 2, 1], mode="same")
    x -= x.mean()
    if np.dot(x, x) < 1e-8:
        return result
    size = 1 << (2*len(x)-1).bit_length()
    ac = np.fft.irfft(abs(np.fft.rfft(x, size))**2)[:301]
    ac /= ac[0]
    lags = np.arange(30, 151)
    scores = ac[lags] + .35*ac[2*lags]
    peaks = (ac[lags] >= ac[lags-1]) & (ac[lags] >= ac[lags+1])
    choices = lags[peaks & (scores >= .92*scores.max())]
    lag = int(choices[0] if len(choices) else lags[np.argmax(scores)])
    result["pulse_correlation"] = round(float(ac[lag]), 3)
    if ac[lag] < .28 or len(x) < 6*lag:
        return result
    # Refine period between adjacent 10 ms bins.
    period = refine(ac, lag)
    for k in sorted(lags[peaks], key=lambda k: -ac[k]):
        if ac[k] < max(.25, .65*ac[lag]):
            continue
        interval = refine(ac, k)
        result["pulse_candidates"].append(dict(bpm=round(6000/interval,1),
            correlation=round(float(ac[k]),3), ratio=round(period/interval,3)))
        if len(result["pulse_candidates"]) >= 5:
            break
    bpm = round(6000/period, 1)
    result.update(bpm=round(bpm, 1), laya="Vilambit" if bpm < 60 else
                  "Madhya" if bpm < 120 else "Drut")
    # Follow local onset maxima to avoid accumulating rounding drift.
    start = np.argmax([x[i::lag].sum() for i in range(lag)])
    accents = []
    pos = float(start)
    radius = int(period*.19)
    while pos < len(x):
        i = round(pos)
        lo = max(0, i-radius)
        peak = lo + int(x[lo:i+radius+1].argmax())
        accents.append(x[peak])
        pos += period + (.5*(peak-pos) if x[peak] > 0 else 0)
    y = np.array(accents)
    if y.std() < .06 * max(y.max(), 1e-8):
        return result
    repeats = {}
    for n in range(1, min(16, len(y)//3)+1):
        left, right = y[:-n], y[n:]
        if min(left.std(), right.std()) < 1e-8:
            continue
        r = float(np.corrcoef(left, right)[0, 1])
        repeats[n] = r
        if n in CYCLES and r >= .6 and all(v < r-.12 for k, v in repeats.items()
                                          if k < n and n % k == 0):
            result["cycle_candidates"].append(dict(beats=n, possible_taals=CYCLES[n],
                                                   grouping_fits=grouping(y,n),
                                                   accent_correlation=round(r, 3)))
    result["cycle_candidates"].sort(key=lambda c: -c["accent_correlation"])
    return result


def interpret_pulse(r):
    """Keep the measured pulse and expose alternative counting conventions."""
    candidates = r.get("pulse_candidates", [])
    primary = r.get("bpm")
    # Choose a conventional moderate pulse only when near-equally supported.
    # This is a display prior, not evidence of the actual matra.
    strongest = max((p["correlation"] for p in candidates), default=0)
    comparable = [p for p in candidates if p["correlation"] >= .95*strongest]
    moderate = [p for p in comparable if 90 <= p["bpm"] <= 140]
    preferred = max(moderate, key=lambda p:p["correlation"])["bpm"] if moderate else primary
    alternatives = []
    if preferred:
        for p in candidates:
            ratio = p["bpm"]/preferred
            relation = min([(1/2,"half"),(2/3,"two-thirds"),(3/4,"three-quarters"),
                            (1,"same"),(4/3,"four-thirds"),(3/2,"three-halves"),(2,"double")],
                           key=lambda x:abs(ratio/x[0]-1))
            alternatives.append(dict(bpm=p["bpm"], correlation=p["correlation"],
                                     ratio=round(ratio,3), relation=relation[1]
                                     if abs(ratio/relation[0]-1)<.035 else "other"))
    laya = None if preferred is None else "Vilambit" if preferred<60 else "Madhya" if preferred<120 else "Drut"
    r["pulse_interpretation"] = dict(measured_bpm=primary, preferred_bpm=preferred,
        basis="moderate pulse prior among near-equal correlations" if moderate else "measured autocorrelation pulse",
        alternative_levels=alternatives, laya_hypothesis=laya,
        laya_confirmed=False, matra_unit_confirmed=False)
    periods = []
    for item in r.get("spectral_cycle_evidence", []):
        if any(abs(x["period_s"]-item["period_s"]) < .05 for x in periods):
            continue
        counts = item.get("alternative_countings", [])
        beat_count = item["period_s"]*preferred/60 if preferred else None
        bars = None
        if beat_count is not None and abs(beat_count/4-round(beat_count/4)) < .045:
            bars = round(beat_count/4)
        periods.append(dict(period_s=item["period_s"], correlation=item["correlation"],
                            compatible_countings=counts, four_beat_bars_at_preferred_pulse=bars,
                            confirmed_taal=False))
    r["recurrence_hypotheses"] = periods
    r["taal_status"] = "unconfirmed"
    return r
