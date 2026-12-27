"""Learn Saraga's annotated swara-pattern classes from local pitch features.

Artist-balanced class prototypes; no audio or individual training contours in the
model. Oracle-boundary evaluation is distinct from exploratory window search.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .corpus_manager import identity, DEFAULT_ALIASES, pitch_fingerprint
from .melody import NOTES
from . import saraga

VERSION = 1
BASE_DIM = 12 + 60 + 24 + 12
ALIGN_BINS = 24
DIM = BASE_DIM + ALIGN_BINS*12
MIN_ARTISTS = 2
MIN_VOICED = .40
MIN_DURATION = .65
MAX_DURATION = 20.
LIMITATION = (
    "Local Saraga research model; learned swara-pattern classes are not unique pakads. "
    "Tonic is derived/estimated, oracle-boundary benchmark is not localization accuracy, "
    "and soundtrack/fusion generalization is unverified. Scores are distances, not probabilities."
)


def pattern_label(value):
    # Preserve komal/tivra case; do not guess meaning of undocumented symbols.
    return value if isinstance(value, str) and 2 <= len(value) <= 32 and all(c in NOTES for c in value) else None


def _distribution(p):
    return np.bincount(p, minlength=12) / max(1, len(p))


def features(times, hz, sa, start, end):
    """Fixed-length, octave- and transposition-invariant pitch-class features."""
    if not np.isfinite(sa) or not 50 <= sa <= 1000 or not MIN_DURATION <= end-start <= MAX_DURATION:
        return None
    a, b = np.searchsorted(times, [start, end])
    t, h = times[a:b], hz[a:b]
    if len(h) < 20 or (h > 0).mean() < MIN_VOICED:
        return None
    # Native Saraga and report clocks differ; pool to normalized phase bins.
    v = h > 0
    rel = 12 * np.log2(h[v] / sa)
    p = np.rint(rel).astype(int) % 12
    phase = np.clip((t[v] - start) / (end-start), 0, .999999)
    hist = _distribution(p)
    bins = [_distribution(p[(phase >= i/5) & (phase < (i+1)/5)]) for i in range(5)]
    first = _distribution(p[phase < .20])
    last = _distribution(p[phase >= .80])
    # Motion transitions only within adjacent voiced observations, not across silence.
    indices = np.flatnonzero(v)
    adjacent = (np.diff(indices) == 1) & (np.diff(t[v]) <= .04)
    # Use valid voiced pairs and do not interpolate across gaps.
    pair = np.flatnonzero(adjacent & (np.diff(p) != 0))
    motion = _distribution((p[pair+1] - p[pair]) % 12)
    ordered = [_distribution(p[(phase >= i/ALIGN_BINS) & (phase < (i+1)/ALIGN_BINS)]) for i in range(ALIGN_BINS)]
    return np.sqrt(np.concatenate([hist, np.concatenate(bins), first, last, motion, np.concatenate(ordered)]))


def collect(manifest):
    path = Path(manifest).resolve()
    data = json.loads(path.read_text())
    if data.get("source") != saraga.SOURCE or data.get("license") != saraga.LICENSE or not data.get("complete"):
        raise ValueError("Expected a complete native Saraga research manifest")
    rows, excluded, seen_ids, seen_fp = [], Counter(), set(), set()
    artist_ids = {}
    for r in data["recordings"]:
        phrases = r.get("annotations", {}).get("phrases", [])
        if not phrases:
            continue
        artist = identity(r.get("artist", ""), DEFAULT_ALIASES)
        sa = r.get("sa_hz")
        if not artist or not sa or r.get("sa_source") not in ("derived_saraga", "supplied_reference"):
            excluded["missing_artist_or_sa"] += len(phrases)
            continue
        artist_mbid = r.get("artist_mbid")
        if artist_mbid:
            previous = artist_ids.setdefault(artist_mbid, artist)
            if previous != artist:
                raise ValueError("Artist MBID maps to different names; review corpus aliases")
        file = (path.parent / r["file"]).resolve()
        if not file.is_relative_to(path.parent):
            raise ValueError("Feature path escapes corpus")
        with np.load(file, allow_pickle=False) as raw:
            t, h = raw["times"], raw["hz"]
        fp = pitch_fingerprint(t, h)
        if fp != r.get("normalized_pitch_sha256") or fp in seen_fp or r["id"] in seen_ids:
            raise ValueError("Duplicate recording or invalid feature fingerprint")
        seen_fp.add(fp); seen_ids.add(r["id"])
        seen_intervals = set()
        for p in phrases:
            if p.get("source_flag") not in (0, 1, 2):
                excluded["unsupported_annotation_flag"] += 1
                continue
            label = pattern_label(p.get("notes"))
            a, b = float(p["start_s"]), float(p["end_s"])
            if not label:
                excluded["unsupported_symbolic_label"] += 1
                continue
            if not (np.isfinite(a) and np.isfinite(b) and t[0]-.03 <= a < b <= t[-1]+.03):
                excluded["outside_contour_clock"] += 1
                continue
            key = (a, b)
            if key in seen_intervals:
                excluded["duplicate_interval"] += 1
                continue
            seen_intervals.add(key)
            x = features(t, h, float(sa), a, b)
            if x is None:
                excluded["duration_or_pitch_coverage"] += 1
                continue
            rows.append(dict(artist=artist, recording=r["id"], label=label,
                             flag=int(p["source_flag"]), x=x))
    if not rows:
        raise ValueError("No eligible annotated phrases")
    return rows, excluded


def fit(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[r["label"]][r["artist"]].append(r["x"])
    labels, centroids, support = [], [], []
    for label, artists in sorted(grouped.items()):
        if len(artists) < MIN_ARTISTS:
            continue
        labels.append(label)
        centroids.append(np.mean([np.mean(xs, axis=0) for xs in artists.values()], axis=0))
        support.append(dict(artists=len(artists), phrases=sum(map(len, artists.values()))))
    return dict(labels=labels, centroids=np.asarray(centroids).reshape(-1, DIM), support=support)


def distances(model, x, baseline=False):
    # Equal-weight distribution groups, rather than allowing the 60-dimensional
    # temporal block to dominate the histogram by number of coordinates.
    delta = (model["centroids"] - x) ** 2
    hist = delta[:, :12].sum(axis=1)
    if baseline:
        return hist
    return (.25*hist + .45*delta[:, 12:72].sum(axis=1)/5
            + .20*delta[:, 72:96].sum(axis=1)/2 + .10*delta[:, 96:BASE_DIM].sum(axis=1))


def alignment_costs(xs, labels):
    """Monotonic dynamic alignment of observed pitch-class mass to known labels.

    This is a symbolic comparison against existing annotation vocabulary, not
    generated melody. Skipped labels and extra observations incur a penalty.
    """
    mass = np.asarray(xs)[:, BASE_DIM:].reshape(-1, ALIGN_BINS, 12)**2
    n = len(mass)
    result = np.empty((n, len(labels)))
    for col, label in enumerate(labels):
        target = [NOTES.index(c) for c in label]
        prev = np.full((n, len(target)+1), np.inf)
        prev[:,0] = 0
        for j in range(1,len(target)+1):
            prev[:,j] = .65*j
        for i in range(ALIGN_BINS):
            cur = np.full_like(prev, np.inf)
            cur[:,0] = prev[:,0] + .65
            for j, note in enumerate(target,1):
                cost = 1-mass[:,i,note]
                cur[:,j] = np.minimum(np.minimum(prev[:,j]+.65, cur[:,j-1]+.65),
                                      np.minimum(prev[:,j-1]+cost, prev[:,j]+cost))
            prev=cur
        result[:,col]=prev[:,-1]/ALIGN_BINS
    return result


def predict(model, x, method="hybrid", alignment=None):
    d = distances(model, x, method=="histogram")
    if len(d) < 2:
        return [], 0.
    if method=="hybrid":
        a = np.asarray([alignment[k] for k in model["labels"]]) if alignment is not None else alignment_costs([x],model["labels"])[0]
        d = .35*d + .65*a
    ix = np.argsort(d, kind="stable")
    gap = float(1 - d[ix[0]]/max(d[ix[1]], 1e-12)) if d[ix[1]] > 1e-12 else 0.
    return [(model["labels"][i], float(d[i])) for i in ix[:3]], gap


def crossfit(rows, method="hybrid"):
    """Each prediction uses different artists for fitting and evaluation."""
    result = []
    for artist in sorted({r["artist"] for r in rows}):
        model = fit([r for r in rows if r["artist"] != artist])
        available = set(model["labels"])
        for r in rows:
            if r["artist"] != artist:
                continue
            rank, gap = predict(model, r["x"], method, r.get("alignment"))
            names = [label for label, _ in rank]
            result.append(dict(artist=artist, recording=r["recording"], flag=r["flag"],
                               supported=r["label"] in available and len(available)>=2,
                               correct=bool(names and r["label"] == names[0]),
                               top3=r["label"] in names, margin=gap, ranked=bool(rank)))
    return result


def metrics(predictions):
    n = len(predictions)
    supported = [p for p in predictions if p["supported"]]
    return dict(total=n, supported=len(supported), top1=sum(p["correct"] for p in predictions),
                top3=sum(p["top3"] for p in predictions),
                supported_top1=sum(p["correct"] for p in supported),
                supported_top3=sum(p["top3"] for p in supported))


def choose_gate(predictions):
    # Include unknown classes as failures. High precision target is a heuristic
    # selection rule, not a statistical guarantee; no threshold if data fails.
    for threshold in np.arange(0., 1., .025):
        accepted = [p for p in predictions if p["ranked"] and p["margin"] >= threshold]
        if len(accepted) >= 20 and sum(p["correct"] for p in accepted)/len(accepted) >= .75:
            return float(round(threshold, 3))
    return None


def benchmark(rows):
    # Cache deterministic label comparisons; each fold still scores only classes
    # supported by its own training artists. No held-out pitch enters fitting.
    vocabulary = fit(rows)["labels"]
    aligned = alignment_costs([r["x"] for r in rows], vocabulary)
    for r, row in zip(rows, aligned):
        r["alignment"] = dict(zip(vocabulary, row))
    baseline, prototype, enhanced = crossfit(rows, "histogram"), crossfit(rows, "prototype"), crossfit(rows)
    # Nested artist-disjoint selection: outer held artist never selects threshold.
    selective = []
    selection_thresholds = {}
    for artist in sorted({r["artist"] for r in rows}):
        threshold = choose_gate(crossfit([r for r in rows if r["artist"] != artist]))
        selection_thresholds[artist] = threshold
        for p in enhanced:
            if p["artist"] == artist:
                selective.append(dict(p, accepted=threshold is not None and p["ranked"] and p["margin"]>=threshold))
    accepted = [p for p in selective if p["accepted"]]
    return dict(method="leave_one_artist_out; nested artist-disjoint margin selection",
                baseline=metrics(baseline), ordered_prototype=metrics(prototype), enhanced=metrics(enhanced),
                representative_flag2=metrics([p for p in enhanced if p["flag"]==2]),
                per_artist={a:metrics([p for p in enhanced if p["artist"]==a]) for a in sorted({p["artist"] for p in enhanced})},
                selective=dict(accepted=len(accepted), correct=sum(p["correct"] for p in accepted), total=len(selective),
                               per_outer_artist_threshold=selection_thresholds),
                limitation=LIMITATION), choose_gate(enhanced)


def train(manifest, model_path, benchmark_path):
    mp, bp = Path(model_path), Path(benchmark_path)
    if mp.resolve() == bp.resolve() or mp.exists() or bp.exists():
        raise ValueError("Model and benchmark require distinct new paths")
    rows, excluded = collect(manifest)
    if len({r["artist"] for r in rows}) < 3:
        raise ValueError("Need at least three artists for grouped evaluation")
    result, threshold = benchmark(rows)
    model = fit(rows)
    if len(model["labels"]) < 2:
        raise ValueError("Insufficient cross-artist pattern classes")
    result.update(excluded=dict(excluded), artists=len({r["artist"] for r in rows}),
                  recordings=len({r["recording"] for r in rows}), model_classes=len(model["labels"]),
                  eligible_flags=dict(Counter(r["flag"] for r in rows)), deployment_margin_threshold=threshold)
    obj = dict(version=VERSION, method="artist_balanced_ordered_chroma_prototypes_and_symbolic_alignment",
               source=saraga.SOURCE, doi=saraga.DOI, license=saraga.LICENSE, research_only=True,
               manifest_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
               labels=model["labels"], centroids=model["centroids"].tolist(), support=model["support"],
               margin_threshold=threshold, limitation=LIMITATION)
    for p, data in [(mp,obj),(bp,result)]:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
    return result


def load(path):
    obj = json.loads(Path(path).read_text())
    x = np.asarray(obj["centroids"], dtype=float)
    if obj.get("version") != VERSION or not obj.get("research_only") or obj.get("license") != saraga.LICENSE:
        raise ValueError("Unsupported phrase model or missing research license")
    if x.shape != (len(obj["labels"]), DIM) or not np.isfinite(x).all() or len(x)<2 or (x<0).any() or (x>1).any():
        raise ValueError("Invalid phrase model centroids")
    if len(set(obj["labels"])) != len(x) or not all(pattern_label(v) for v in obj["labels"]):
        raise ValueError("Invalid pattern labels")
    threshold=obj.get("margin_threshold")
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("Invalid phrase margin threshold")
    obj["centroids"] = x
    return obj


def apply_model(report, path):
    """Attach local hypotheses without modifying Sa, raga ranking, or confirmation."""
    model = load(path)
    m = report["melody"]
    out = dict(status="insufficient_evidence", confirmed=False, model=Path(path).name,
               model_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
               license=model["license"], research_only=True, trained_patterns=len(model["labels"]),
               margin_threshold=model["margin_threshold"], limitation=LIMITATION,
               windows=[], accepted_windows=0)
    m["learned_phrases"] = out
    contour, sa = m.get("contour"), m.get("sa_hz")
    if not contour or not sa:
        return out
    hz = np.asarray([v or 0. for v in contour["hz"]], dtype=float)
    first, hop = float(contour["first_s"]), float(contour["hop_s"])
    if not np.isfinite(first) or not np.isfinite(hop) or first<0 or not 0 < hop <= .1:
        raise ValueError("Invalid report contour clock")
    t = first + np.arange(len(hz))*hop
    if not len(t) or not np.isfinite(hz).all() or (hz<0).any() or len(t)*hop>14400:
        raise ValueError("Invalid report contour")
    # Search multiple durations; this is explicitly NOT a validated boundary detector.
    pending = []
    for length in (2., 4., 6.):
        for a in np.arange(t[0], t[-1]-length, length/2):
            x = features(t,hz,float(sa),a,a+length)
            if x is None:
                continue
            pending.append((a,length,x))
    if pending:
        aligned = alignment_costs([x for _,_,x in pending],model["labels"])
        for (a,length,x), row in zip(pending, aligned):
            rank, margin = predict(model,x,alignment=dict(zip(model["labels"],row)))
            if not rank:
                continue
            accepted = model["margin_threshold"] is not None and margin>=model["margin_threshold"]
            out["windows"].append(dict(start_s=round(float(a),3),end_s=round(float(a+length),3),
                                       candidates=[dict(pattern=k,distance=round(v,6)) for k,v in rank],
                                       margin=round(margin,6), accepted=accepted, confirmed=False))
    out.update(status="exploratory_window_hypotheses" if out["windows"] else "insufficient_evidence",
               search="overlapping_2_4_6_second_windows; boundaries not validated",
               accepted_windows=sum(w["accepted"] for w in out["windows"]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", help="Native Saraga manifest, or saved report with --apply-report")
    p.add_argument("--model",required=True)
    p.add_argument("--benchmark")
    p.add_argument("--apply-report",action="store_true",help="Attach phrase results to an existing contour report without recomputing other analysis")
    p.add_argument("-o","--output",help="New report path for --apply-report")
    p.add_argument("--allow-research-only",action="store_true",help="Acknowledge Saraga CC BY-NC-SA research restrictions")
    a = p.parse_args()
    if not a.allow_research_only:
        p.error("Saraga use requires --allow-research-only")
    try:
        if a.apply_report:
            if not a.output or a.benchmark:
                raise ValueError("--apply-report requires --output instead of --benchmark")
            out=Path(a.output)
            if out.exists():
                raise ValueError("Output already exists")
            report=json.loads(Path(a.input).read_text())
            result=apply_model(report,a.model)
            out.parent.mkdir(parents=True,exist_ok=True)
            with out.open("x") as f:
                json.dump(report,f,indent=2,allow_nan=False)
            print(json.dumps({k:v for k,v in result.items() if k!="windows"},indent=2))
        else:
            if not a.benchmark or a.output:
                raise ValueError("Training requires --benchmark and no --output")
            result=train(a.input,a.model,a.benchmark)
            print(json.dumps({k:v for k,v in result.items() if k!="per_artist"},indent=2))
    except (ValueError,OSError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
