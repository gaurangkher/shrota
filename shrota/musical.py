"""Interpretable melodic hypotheses; measurements, not calibrated raga labels."""
from collections import Counter
from itertools import groupby

import numpy as np

from .melody import NOTES, SCALES, PHRASES, melody, phrase_hits
from .grammar import dtw_phrase_hits
from .raga_catalog import SOURCES as CATALOG_SOURCES

PITCH_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
THAATS = {"Asavari": "SRgmPdn", "Kafi": "SRgmPDn", "Bhairavi": "SrgmPdn",
          "Bilawal": "SRGmPDN", "Kalyan": "SRGMPDN", "Bhairav": "SrGmPdN",
          "Khamaj": "SRGmPDn", "Marwa": "SrGMPDN", "Purvi": "SrGMPdN",
          "Todi": "SrgMPdN"}
SOURCES = {
    "Darbari Kanada": "https://tanarang.com/raag-darbari-kanada/",
    "Adana": "https://tanarang.com/raag-adana-2/",
    "Jaunpuri": "https://tanarang.com/raag-jaunpuri/",
    "Asavari": "https://www.ragaatlas.com/raga/asavari",
    "Dhani": "https://tanarang.com/raag-dhani/",
}

SOURCES.update(CATALOG_SOURCES)

def note_name(hz):
    midi = round(69 + 12*np.log2(hz/440))
    return PITCH_NAMES[midi % 12]


def scale_metrics(hist, scale):
    # Complementary measures: observed note duration explained, and continuous
    # evidence for the expected degrees. Neither is an identity probability.
    mass = sum(hist.values()) or 1
    degrees = set(scale)
    inside = sum(hist.get(s, 0) for s in degrees)/mass
    completeness = sum(min(1, hist.get(s, 0)/.025) for s in degrees)/len(degrees)
    return dict(duration_fit=round(inside, 4), degree_support=round(completeness, 4),
                outside_fraction=round(1-inside, 4))


def approximate_phrases(notes, name):
    """Match pitch anchors with at most one short insertion or repeated note.

    No pitch substitutions, transpositions relative to Sa or long gaps allowed.
    Report relaxed hits separately; not a validated pakad recognizer.
    """
    steps = [12*n["octave"]+NOTES.index(n["swara"]) for n in notes]
    hits = []
    for template in PHRASES.get(name, []):
        if len(template) < 4:
            continue
        label = " ".join(NOTES[p % 12] for p in template)
        for i, first in enumerate(steps):
            if (first-template[0]) % 12:
                continue
            offset = first-template[0]
            j, k, skipped = i+1, 1, 0
            while j < len(notes) and k < len(template):
                if notes[j]["start_s"]-notes[j-1]["end_s"] > .20:
                    break
                if steps[j] == template[k]+offset:
                    k += 1
                elif not skipped and (steps[j] == steps[j-1] or
                                      notes[j]["end_s"]-notes[j]["start_s"] <= .12):
                    skipped += 1
                else:
                    break
                j += 1
            if k == len(template) and skipped:
                hits.append(dict(start_s=notes[i]["start_s"], end_s=notes[j-1]["end_s"],
                                 pattern=label, inserted_notes=skipped))
    return sorted(hits, key=lambda h: h["start_s"])


def pitch_gestures(hz, sa, origin=0):
    """Conservative geometric contour cues, not semantic ornament labels."""
    glides, oscillations = [], []
    offset = 0
    for voiced, frames in groupby(hz > 0):
        n = sum(1 for _ in frames)
        if voiced and n >= 12:
            cents = 1200*np.log2(hz[offset:offset+n]/sa)
            smooth = np.convolve(np.pad(cents, (2, 2), mode="edge"),
                                 np.ones(5)/5, mode="valid")
            # Disjoint 200ms probes; monotonic changes must not contain octave jumps.
            for a in range(0, n-19, 20):
                x = smooth[a:a+20]
                delta = np.diff(x)
                distance = float(x[-1]-x[0])
                path = float(np.abs(delta).sum())
                if 70 <= abs(distance) <= 500 and path and abs(distance)/path >= .85 and np.max(abs(delta)) < 80:
                    glides.append(dict(start_s=round(origin+.04+(offset+a)*.01, 2),
                                      end_s=round(origin+.04+(offset+a+19)*.01, 2),
                                      change_cents=round(distance, 1)))
            # Broad, recurring reversals about a center (not necessarily andolan).
            for a in range(0, n-49, 50):
                x = smooth[a:a+50]
                delta = np.diff(x)
                span = float(np.ptp(x))
                signs = np.sign(delta[abs(delta) > 2])
                reversals = int(np.count_nonzero(np.diff(signs)))
                if 35 <= span <= 180 and reversals >= 2 and abs(x[-1]-x[0]) < .6*span:
                    center = int(round(np.median(x)/100))
                    oscillations.append(dict(start_s=round(origin+.04+(offset+a)*.01, 2),
                                             end_s=round(origin+.04+(offset+a+49)*.01, 2),
                                             swara=NOTES[center % 12], span_cents=round(span, 1),
                                             reversals=reversals))
        offset += n
    return dict(method="heuristic contour geometry; not confirmed meend, gamak or andolan",
                glide_like_count=len(glides), oscillation_like_count=len(oscillations),
                oscillations_by_swara=dict(Counter(x["swara"] for x in oscillations)),
                glide_examples=glides[:20], oscillation_examples=oscillations[:20])


def hypotheses(m, *, fast=False):
    hist, notes = m["swara_fraction"], m["notes"]
    if not hist:
        return []
    exact = {name: phrase_hits(notes, name) for name in SCALES}
    owners = Counter(label for patterns in PHRASES.values()
                     for label in {" ".join(NOTES[p % 12] for p in pattern) for pattern in patterns})
    ranks = []
    for name, scale in SCALES.items():
        metrics = scale_metrics(hist, scale)
        relaxed = [] if fast else approximate_phrases(notes, name)
        warped = [] if fast else dtw_phrase_hits(notes, name)
        exact_hits = exact[name]
        # Distinct templates matter more than many repetitions of one common phrase.
        unique = {h["pattern"] for h in exact_hits}
        distinctive = sorted(p for p in unique if owners[p] == 1)
        shared = sorted(p for p in unique if owners[p] > 1)
        relaxed_patterns = {h["pattern"] for h in relaxed} - unique
        # Bound the grammar contribution and don't promote incompatible scales.
        grammar = min(1., (.7*len(distinctive)+.25*len(shared)+
                           .1*len(relaxed_patterns))/2)
        score = .65*metrics["duration_fit"]+.25*metrics["degree_support"]+.1*grammar
        ranks.append(dict(name=name, scale=metrics, phrase_evidence=dict(
            exact_count=len(exact_hits), exact_distinct_patterns=sorted(unique),
            distinctive_in_catalog=distinctive, shared_in_catalog=shared,
            relaxed_count=len(relaxed), exact_examples=exact_hits[:12],
            relaxed_examples=relaxed[:12], dtw_count=len(warped), dtw_examples=warped[:12],
            dtw_full_anchor_count=sum(h["ordered_anchor_coverage"]==1 for h in warped),
            dtw_method="Sa-anchored note-event DTW; distances only, not included in rank score",
            templates_available=len(PHRASES.get(name, []))),
            heuristic_rank_score=round(score, 4), source=SOURCES.get(name)))
    return sorted(ranks, key=lambda c: -c["heuristic_rank_score"])


def pitch_passages(hz, origin=0):
    """Group tracked-pitch activity across gaps shorter than 750ms.

    A gap may be instrumental, silence, unvoiced singing, or tracking failure.
    This is not singer diarization or a vocal-activity ground truth.
    """
    active = np.flatnonzero(hz > 0)
    if not len(active):
        return []
    groups = np.split(active, np.flatnonzero(np.diff(active)>75)+1)
    return [dict(start_s=round(origin+.04+g[0]*.01,2),
                 end_s=round(origin+.04+(g[-1]+1)*.01,2),
                 tracked_seconds=round(len(g)*.01,2),
                 coverage=round(len(g)/(g[-1]-g[0]+1),4),
                 median_hz=round(float(np.median(hz[g])),2))
            for g in groups if len(g)>=20]


def enrich_melody(m, hz, origin=0, *, alternatives=False):
    """Attach evidence even if the legacy quality gate later withholds candidates."""
    hist = m["swara_fraction"]
    m["raga_hypotheses"] = hypotheses(m)
    m["raga_catalogue"] = dict(scope="Hindustani", profiles=len(SCALES), phrase_profiles=len(PHRASES), exhaustive=False)
    m["raga_evidence_note"] = ("Heuristic ranking, not probability or identity. "
                               "Shared patterns and incomplete catalog limit specificity.")
    m["tonal_framework"] = dict(tonic_pitch_class=note_name(m["sa_hz"]) if m["sa_hz"] else None,
                               thaat_hypotheses=sorted(
                                   [dict(name=n, **scale_metrics(hist, s)) for n,s in THAATS.items()],
                                   key=lambda c: (-c["duration_fit"], -c["degree_support"]))[:4] if hist else [])
    if m["sa_hz"]:
        m["pitch_gestures"] = pitch_gestures(hz, m["sa_hz"], origin)
    if alternatives and m["sa_hz"]:
        m["pitch_activity_passages"] = pitch_passages(hz, origin)
        # Re-anchor the same measurements rather than treating a rotated scale as proof.
        results = []
        for item in m["tonic_candidates"]:
            alt = item["hz"]
            if abs(alt-m["sa_hz"]) < .01:
                other = m
            else:
                other = melody(hz, alt)
            fits = sorted([dict(name=n, **scale_metrics(other["swara_fraction"], s))
                           for n,s in SCALES.items()],
                          key=lambda c:(-c["duration_fit"], -c["degree_support"]))
            results.append(dict(sa_hz=alt, pitch_class=note_name(alt),
                                relative_support=item["relative_support"], scale_hypotheses=fits[:4]))
        m["alternative_tonic_scale_evidence"] = results
    return m


def mark_hypotheses(m, blockers):
    for c in m.get("raga_hypotheses", []):
        local = list(blockers)
        if c["scale"]["duration_fit"] < .8 or c["scale"]["degree_support"] < .7:
            local.append("Weak scale evidence")
        c["quality_blockers"] = local
        p = c["phrase_evidence"]
        c["evidence_status"] = ("quality_limited" if local else
            "phrase_supported_hypothesis" if p["exact_count"] else "scale_only")
