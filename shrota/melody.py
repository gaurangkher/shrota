"""Relative pitch measurements and deliberately limited scale compatibility."""
from itertools import groupby
from . import raga_catalog

import numpy as np

NOTES = "S r R g G m M P d D n N".split()
SCALES = {
    "Yaman": "SRGMPDN", "Bhairav": "SrGmPdN", "Bhairavi": "SrgmPdn",
    "Kafi": "SRgmPDn", "Khamaj": "SRGmPDnN", 
    "Durga": "SRmPD", "Malkauns": "Sgmdn", "Bilawal": "SRGmPDN",
    "Ahir Bhairav": "SrGmPDn", "Bageshri": "SRgmPDn",
    "Bihag": "SRGmMPDN", "Darbari Kanada": "SRgmPdn",
    "Desh": "SRGmPDnN", "Asavari": "SRgmPdn", "Jaunpuri": "SRgmPdn",
    "Adana": "SRgmPdn", "Dhani": "SgmPn",
}

SCALES.update(raga_catalog.SCALES)

def tonic_candidates(hz):
    # Rank persistent pitch classes, octave folded into [110, 220) Hz.
    cents = 1200*np.log2(hz/110)
    hist = np.bincount(np.rint(cents/10).astype(int) % 120, minlength=120)
    smooth = sum(np.roll(hist, i)*np.exp(-i*i/8) for i in range(-6, 7))
    scores = smooth + .38*np.roll(smooth, -70) + .18*np.roll(smooth, -50)
    ranked = []
    maximum = scores.max()
    for _ in range(4):
        top = int(scores.argmax())
        if scores[top] < .12*maximum:
            break
        ranked.append(dict(hz=round(110*2**(top/120), 3),
                           relative_support=round(float(scores[top]/maximum), 3)))
        scores[np.minimum((np.arange(120)-top)%120, (top-np.arange(120))%120) < 8] = 0
    return ranked


# Semitone offsets from Sa. Require interval direction and a consistent register.
PHRASES = {
    "Yaman": [(-1,2,4), (-1,2,6,4), (6,9,7,11,9,7,6,2,4,2)],
    "Bhairavi": [(3,0,1,0), (8,5,8,10,12), (13,12,8,7,3,5,1,0)],
    "Malkauns": [(-4,-2,0,3,5), (3,5,10,8,5), (15,12,10,8)],
    "Durga": [(5,2,-3,0)],
    "Bhairav": [(4,5,8,7), (4,5,1,0)],
    "Khamaj": [(7,12,11,12), (5,7,5,4), (12,10,9,7)],
    "Kafi": [(5,7,9,7), (9,10,12)],
    "Bageshri": [(-2,0,5), (5,9,10,9), (5,3,2,0)],
    "Bihag": [(-1,0,4), (7,6,7,4,5,4), (7,6,4,5,4,2,0)],
    "Darbari Kanada": [(5,7,8,7,8,10,7), (12,10,8,10,7), (3,5,2,0)],
    "Desh": [(2,5,7,11), (12,14,10,9,7)],
    "Ahir Bhairav": [(10,9,7,5,4,5), (4,5,7,5,1,0)],
    "Bhoopali": [(12,9,7,4), (7,4,2,4)],
    "Deshkar": [(12,9,7,4), (7,4,2,4)],
    "Asavari": [(0,2,5,7,8,12), (12,10,8,7,5,3,2,0)],
    "Jaunpuri": [(0,2,5,7,8,10,12), (5,7,10,8,7), (8,5,7,3,2,0)],
    "Adana": [(5,7,8,10,12), (12,8,10,12), (12,8,10,7), (3,5,2,0)],
    "Dhani": [(0,3,5,7,3), (10,7,3,0)],
}

PHRASES.update(raga_catalog.PHRASES)
# Common Yaman-family motifs are not exclusive to either form.
PHRASES["Yaman Kalyan"] += PHRASES["Yaman"]

def phrase_hits(notes, name):
    hits = []
    steps = [12*n["octave"]+NOTES.index(n["swara"]) for n in notes]
    for pattern in PHRASES.get(name, []):
        for i in range(len(notes)-len(pattern)+1):
            if (steps[i]-pattern[0]) % 12:
                continue
            if any(steps[i+k]-steps[i] != p-pattern[0] for k,p in enumerate(pattern)):
                continue
            group = notes[i:i+len(pattern)]
            if all(b["start_s"]-a["end_s"] <= .16 for a,b in zip(group, group[1:])):
                hits.append(dict(start_s=group[0]["start_s"], end_s=group[-1]["end_s"],
                                 pattern=" ".join(n["swara"] for n in group)))
    return sorted(hits, key=lambda h: h["start_s"])


def compatibility(hist):
    present = {s for s, fraction in hist.items() if fraction >= .025}
    if len(present) < 5 or "S" not in present:
        return []
    matches = []
    for name, scale in SCALES.items():
        outside = sorted(present.difference(scale))
        missing = sorted(set(scale)-present)
        overlap = len(present.intersection(scale)) / len(present.union(scale))
        if overlap >= .8:
            matches.append(dict(name=name, overlap=round(overlap, 3),
                                missing=missing, outside=outside))
    return sorted(matches, key=lambda item: -item["overlap"])


def melody(hz, sa, origin=0, *, match_ragas=True):
    voiced = hz[hz > 0]
    result = dict(sa_hz=sa, sa_source="manual" if sa else "unknown",
                  alternative_sa_hz=None, tonic_candidates=[], pitched_fraction=round(len(voiced)/len(hz), 4),
                  swara_fraction={}, raga_candidates=[], notes=[])
    if not sa:
        if len(voiced) < max(100, .08*len(hz)):
            return result
        ranked = tonic_candidates(voiced)
        sa = ranked[0]["hz"]
        alt = ranked[1]["hz"] if len(ranked)>1 else None
        result["tonic_candidates"] = ranked
        result.update(sa_hz=sa, sa_source="estimated", alternative_sa_hz=alt)
    steps = 12*np.log2(np.where(hz > 0, hz, sa)/sa)
    nearest = np.rint(steps).astype(int)
    valid = (hz > 0) & (abs(steps-nearest) <= .35)
    counts = np.zeros(12)
    offset = 0
    for note, frames in groupby(np.where(valid, nearest, -999)):
        length = sum(1 for _ in frames)
        if note != -999 and length >= 8:
            counts[note % 12] += length
            result["notes"].append(dict(
                start_s=round(origin+.04+offset*.01, 2), end_s=round(origin+.04+(offset+length)*.01, 2),
                swara=NOTES[note % 12], octave=int(note//12),
                median_hz=round(float(np.median(hz[offset:offset+length])), 2)))
        offset += length
    if counts.sum():
        hist = {s: round(float(n/counts.sum()), 4) for s, n in zip(NOTES, counts) if n}
        result["swara_fraction"] = hist
        if match_ragas and counts.sum() >= 200:
            result["phrase_observations"] = [
                dict(name=name, hits=hits) for name in PHRASES
                if (hits := phrase_hits(result["notes"], name))
            ]
            result["raga_candidates"] = compatibility(hist)
            for candidate in result["raga_candidates"]:
                hits = phrase_hits(result["notes"], candidate["name"])
                candidate.update(phrase_hits=hits, phrase_rules_available=candidate["name"] in PHRASES)
            result["raga_candidates"].sort(key=lambda c: (bool(c["phrase_hits"]), c["overlap"]), reverse=True)
    return result
