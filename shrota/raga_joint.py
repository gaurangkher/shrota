"""Learned joint Sa and raga ranking from one pitch contour.

Every (Sa, raga) pair is a class in a single softmax. A wrong Sa competes with
the right one during training, so the raga evidence helps to choose the Sa.
Input features are rotated for each of the 12 candidate Sa pitch classes.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .raga_model import DIM as SEQ_DIM, HOP, recording_features, resample
from .tonic import cents_distance
from .tonic_model import DIM_V2, features_v2

VERSION = 2         # version 1 (V25) has no phrase features and is still readable
LAGS = (5, 15, 35)  # 0.1, 0.3 and 0.7 s at the 20 ms clock
BINS = 60           # 20-cent bins in one octave
REGISTER_DIM = 60
BASE_DIM = len(LAGS)*(BINS//2)**2 + SEQ_DIM
SKIPS = (2, 3, 4)   # note pairs this many notes apart
PHRASE_DIM = 12**3 + len(SKIPS)*144
MELODY_DIM = BASE_DIM + PHRASE_DIM
HELD_FRAMES = 8     # 0.16 s: shorter notes count as ornament
TONIC_DIM = DIM_V2 + REGISTER_DIM
COMPONENTS = 400
EXCERPTS = 3        # each training recording also contributes its thirds
CLIPS, CLIP_FRAMES = 5, 3000  # and five 60 s clips, so short inputs are recognised better
# Selected with artist-disjoint cross-validation on HMD train + validation.
BASE_WEIGHT, HELD_WEIGHT, SKIP_WEIGHT = 1.8, 1.6, 1.
MELODY_PENALTY = 1e-4
TONIC_PENALTY = 1e-2
LIMITATION = ("Closed set of trained ragas and predominant pitch from classical vocal recordings. "
              "Scores are uncalibrated and never confirm a raga or Sa.")


def _unit(x):
    return x/np.maximum(np.linalg.norm(x), 1e-9)


def _smooth(x):
    """Circular Gaussian smoothing with a one-bin standard deviation."""
    offsets = np.arange(-4, 5)
    kernel = np.exp(-.5*offsets**2)
    kernel /= kernel.sum()
    for axis in (0, 1):
        x = sum(w*np.roll(x, o, axis) for w, o in zip(kernel, offsets))
    return x


def _register(pitch, tonic):
    """Octave-aware pitch range around the candidate Sa just below the median."""
    counts = np.bincount(np.clip(np.rint((pitch-24)*5).astype(int), 0, 359), minlength=360)
    share = counts/counts.sum()
    median = (np.cumsum(share) >= .5).argmax()/5+24
    sa = tonic+12*np.floor((median-tonic)/12)
    start = int((sa-36)*5)-2
    window = np.pad(share, (120, 240))[start+120:start+360].reshape(48, 5).sum(1)
    octave = np.zeros(12)
    octave[int((sa-36)//2) % 12] = .3
    return np.concatenate([np.sqrt(window), octave])


def _notes(pitch, voiced):
    """Steady notes as (semitone, start, end) frames, joined over short breaks."""
    rounded = np.rint(pitch).astype(int)
    steps = np.where(voiced & (abs(pitch-rounded) <= .4), rounded, -999)
    edges = np.r_[0, np.flatnonzero(np.diff(steps))+1, len(steps)]
    notes = []
    for a, b in zip(edges[:-1], edges[1:]):
        if steps[a] == -999 or b-a < 3:
            continue
        if notes and notes[-1][0] == steps[a] and a-notes[-1][2] <= 7:
            notes[-1][2] = b
        else:
            notes.append([steps[a], a, b])
    return np.array(notes, dtype=int).reshape(-1, 3)


def _phrases(pitch, voiced):
    """Counts of three held notes in a row, and of note pairs several notes apart."""
    notes = _notes(pitch, voiced)
    pc = notes[:, 0] % 12
    held = np.zeros((12, 12, 12))
    long = np.flatnonzero(notes[:, 2]-notes[:, 1] >= HELD_FRAMES)
    for a, b, c in zip(long[:-2], long[1:-1], long[2:]):
        if notes[c, 1]-notes[a, 2] < 150:
            held[pc[a], pc[b], pc[c]] += 1
    joined = notes[1:, 1]-notes[:-1, 2] <= 25
    skips = []
    for skip in SKIPS:
        pairs = np.zeros((12, 12))
        for i in range(skip, len(notes)):
            if joined[i-skip:i].all():
                pairs[pc[i-skip], pc[i]] += 1
        skips.append(pairs)
    return [np.sqrt(x/max(x.sum(), 1)) for x in (held, *skips)]


def features(hz, version=VERSION):
    """Melody and tonic features for 12 candidate Sa on the 20 ms pitch clock."""
    hz = np.asarray(hz, dtype=float)
    tonal = features_v2(hz)  # validates the contour
    voiced = hz > 0
    if tonal is None or np.count_nonzero(voiced[:-LAGS[-1]] & voiced[LAGS[-1]:]) < 50:
        return None
    midi = np.zeros(len(hz))
    midi[voiced] = 69+12*np.log2(hz[voiced]/440)
    tuning = float(np.angle(np.mean(np.exp(2j*np.pi*midi[voiced])))/(2*np.pi))
    pitch = midi-tuning
    bins = np.rint(pitch*BINS/12).astype(int) % BINS
    surfaces = []
    for lag in LAGS:
        both = voiced[:-lag] & voiced[lag:]
        joint = np.bincount(bins[:-lag][both]*BINS+bins[lag:][both], minlength=BINS**2).reshape(BINS, BINS)
        surfaces.append(np.sqrt(_smooth(joint/joint.sum())))
    phrases = _phrases(pitch, voiced) if version > 1 else None
    times = np.arange(len(hz))*HOP
    melody, tonic, frequencies = [], [], []
    for pc in range(12):
        sa = float(110*2**(((pc-9+tuning) % 12)/12))
        sequence, _ = recording_features(times, hz, sa)
        if sequence is None:
            return None
        shift = pc*BINS//12
        rolled = [_unit(np.roll(s, (-shift, -shift), (0, 1))[::2, ::2].ravel()) for s in surfaces]
        base = np.concatenate([np.concatenate(rolled)/np.sqrt(len(LAGS)), _unit(sequence)])/np.sqrt(2)
        if phrases:
            held, *skips = [np.roll(c, (-pc,)*c.ndim, tuple(range(c.ndim))).ravel() for c in phrases]
            base = np.concatenate([BASE_WEIGHT*base, HELD_WEIGHT*_unit(held), SKIP_WEIGHT*_unit(np.concatenate(skips))])
        melody.append(base)
        tonic.append(np.concatenate([tonal[pc], _register(pitch[voiced], pc)]))
        frequencies.append(sa)
    return np.array(melody), np.array(tonic), np.array(frequencies)


def _objective(p, x, t, sa, raga, classes, weight=None):
    n, _, d = x.shape
    weight = np.full(n, 1/n) if weight is None else weight
    w = p[:d*classes].reshape(d, classes)
    u = p[d*classes:d*classes+t.shape[2]]
    s = (x@w+(t@u)[:, :, None]+p[d*classes+t.shape[2]:]).reshape(n, -1)
    s -= s.max(1, keepdims=True)
    q = np.exp(s)
    q /= q.sum(1, keepdims=True)
    target = (np.arange(n), sa*classes+raga)
    loss = -(weight*np.log(np.maximum(q[target], 1e-300))).sum()+.5*MELODY_PENALTY*(w**2).sum()+.5*TONIC_PENALTY*(u**2).sum()
    q[target] -= 1
    q = (q*weight[:, None]).reshape(n, 12, classes)
    grad = np.concatenate([(np.einsum("nkd,nkc->dc", x, q, optimize=True)+MELODY_PENALTY*w).ravel(),
                           np.einsum("nkd,nk->d", t, q.sum(2))+TONIC_PENALTY*u, q.sum((0, 1))])
    return loss, grad


def fit(x, t, sa, raga, classes, weight=None):
    """Joint softmax over Sa and raga. Returns weights in the original feature space."""
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise ValueError("Training needs scipy: pip install -e '.[research]'") from exc
    n, _, d = x.shape
    center = x[np.arange(n), sa].mean(0)
    # Randomized range finder: an orthonormal basis for the leading directions.
    # Batches keep the memory use near the size of the features themselves.
    batches = [slice(a, a+200) for a in range(0, n, 200)]
    projection = np.random.default_rng(0).standard_normal((d, min(COMPONENTS, 12*n, d))).astype(np.float32)
    for _ in range(3):
        total = np.zeros_like(projection)
        for part in batches:
            flat = (x[part].reshape(-1, d)-center).astype(np.float32)
            total += flat.T@(flat@projection)
        projection, _ = np.linalg.qr(total)
    z = np.concatenate([(x[part]-center)@projection for part in batches]).astype(float)
    k = z.shape[2]
    p = minimize(_objective, np.zeros(k*classes+t.shape[2]+classes), args=(z, t, sa, raga, classes, weight),
                 jac=True, method="L-BFGS-B", options=dict(maxiter=120)).x
    melody = projection@p[:k*classes].reshape(k, classes)
    return dict(melody=melody, tonic=p[k*classes:k*classes+t.shape[2]],
                bias=p[k*classes+t.shape[2]:]-center@melody)


def scores(x, t, weights):
    """Joint probabilities, shape (12 candidate Sa, ragas)."""
    s = x@weights["melody"]+(t@weights["tonic"])[:, None]+weights["bias"]
    s = np.exp(s-s.max())
    return s/s.sum()


def load(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        weights = {k: data[k].astype(float) for k in ("melody", "tonic", "bias")}
    n = len(meta["labels"])
    dim = {1: BASE_DIM, 2: MELODY_DIM}.get(meta.get("version"))
    if (dim is None or weights["melody"].shape != (dim, n)
            or weights["tonic"].shape != (TONIC_DIM,) or weights["bias"].shape != (n,)
            or not all(np.isfinite(w).all() for w in weights.values())):
        raise ValueError("Invalid joint Sa and raga model")
    return meta, weights


def rank(times, hz, loaded):
    """Rank Sa and raga together. None when there is too little pitch."""
    meta, weights = loaded
    found = features(resample(times, hz), meta["version"])
    if found is None:
        return None
    x, t, frequencies = found
    p = scores(x, t, weights)
    best = np.argsort(-p, axis=None, kind="stable")[:5]
    pairs = [dict(sa_hz=round(float(frequencies[i//p.shape[1]]), 3), raga=meta["labels"][i % p.shape[1]],
                  score=round(float(p.flat[i]), 6)) for i in best]
    by_raga, by_sa = p.max(0), p.max(1)
    return dict(sa_hz=pairs[0]["sa_hz"], raga=pairs[0]["raga"], candidates=pairs,
                ragas=[meta["labels"][i] for i in np.argsort(-by_raga, kind="stable")],
                sa_ranking_hz=[round(float(frequencies[i]), 3) for i in np.argsort(-by_sa, kind="stable")])


def _corpus(manifest):
    path = Path(manifest)
    data = json.loads(path.read_text())
    if not data.get("complete"):
        raise ValueError("Incomplete corpus")
    ids, hashes, artists = set(), set(), {}
    for r in data["recordings"]:
        if r.get("sa_source", "supplied_reference") != "supplied_reference":
            raise ValueError("Estimated Sa cannot be used as tonic ground truth")
        if r["id"] in ids or r["feature_sha256"] in hashes:
            raise ValueError("Duplicate recording")
        if r["split"] not in ("train", "validation", "test") or not r["artist"]:
            raise ValueError("Invalid split or artist")
        if artists.setdefault(r["artist"], r["split"]) != r["split"]:
            raise ValueError("Artist leakage")
        ids.add(r["id"])
        hashes.add(r["feature_sha256"])
    return path, data


def _contour(path, recording):
    with np.load(path.parent/recording["file"], allow_pickle=False) as z:
        return z["times"], z["hz"]


def _balance(recordings, ragas):
    """Equal total weight for each raga, then for each recording and each of its excerpts."""
    share = {}
    for r, name in zip(recordings, ragas):
        share.setdefault(name, {}).setdefault(r, 0)
        share[name][r] += 1
    w = np.array([1/(len(share[name])*share[name][r]) for r, name in zip(recordings, ragas)])
    return w/w.sum()


def _extra(manifest, data, new_ragas=False):
    """Extra training recordings, kept apart from every test recording and artist."""
    path = Path(manifest)
    extra = json.loads(path.read_text())
    if not extra.get("complete"):
        raise ValueError("Incomplete extra corpus")
    test_artists = {r["artist"].casefold() for r in data["recordings"] if r["split"] == "test"}
    ids = {r["id"] for r in data["recordings"]}
    hashes = {r["feature_sha256"] for r in data["recordings"]}
    ragas = {r["raga"] for r in data["recordings"]}
    for r in extra["recordings"]:
        if r["split"] != "train" or not r["artist"] or not r.get("sa_source") or not r.get("license"):
            raise ValueError(f"{r['id']}: extra recordings need a train split, artist, Sa source and licence")
        if r["artist"].casefold() in test_artists:
            raise ValueError(f"{r['id']}: artist is in the test fold")
        if r["raga"] not in ragas and not new_ragas:
            raise ValueError(f"{r['id']}: raga is not in the main corpus")
        if r["id"] in ids or r["feature_sha256"] in hashes:
            raise ValueError(f"{r['id']}: duplicate recording")
        ids.add(r["id"])
        hashes.add(r["feature_sha256"])
    return path, extra["recordings"]


def train(manifest, output, splits=("train", "validation"), extra=(), new_ragas=False):
    """Fit on the named folds plus extra manifests. `new_ragas` lets extras add ragas. The test fold is always refused."""
    output = Path(output)
    if output.suffix != ".npz":
        raise ValueError("Model output must end in .npz")
    if output.exists():
        raise ValueError("Output already exists")
    if not splits or not set(splits) <= {"train", "validation"}:
        raise ValueError("Train only on the train and validation folds")
    path, data = _corpus(manifest)
    rows, x, t, sa, raga_names, owner = [], [], [], [], [], []
    chosen = [(path, r) for r in data["recordings"] if r["split"] in splits]
    known = dict(data, recordings=list(data["recordings"]))
    for name in extra:
        source, added = _extra(name, known, new_ragas)
        chosen += [(source, r) for r in added]
        known["recordings"] += added
    for source, r in chosen:
        hz = resample(*_contour(source, r))
        cuts = [len(hz)*i//EXCERPTS for i in range(EXCERPTS+1)]
        parts = [hz]+[hz[a:b] for a, b in zip(cuts, cuts[1:])]
        if len(hz) > 1.2*CLIP_FRAMES:
            parts += [hz[a:a+CLIP_FRAMES] for a in np.linspace(.1*len(hz), .95*len(hz)-CLIP_FRAMES, CLIPS).astype(int) if a >= 0]
        found = [f for f in map(features, parts) if f is not None]
        if not found:
            continue
        rows.append(r)
        for melody, tonic, frequencies in found:
            x.append(melody.astype(np.float32))
            t.append(tonic)
            sa.append(int(np.argmin([cents_distance(f, r["sa_hz"]) for f in frequencies])))
            raga_names.append(r["raga"])
            owner.append(r["id"])
    labels = sorted(set(raga_names))
    if len(labels) < 2:
        raise ValueError("Need at least two ragas")
    raga = np.array([labels.index(name) for name in raga_names])
    weights = fit(np.stack(x), np.stack(t), np.array(sa), raga, len(labels), _balance(owner, raga_names))
    meta = dict(version=VERSION, labels=labels, source=data.get("source"), splits=sorted(splits),
                manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                extra_manifest_sha256=[hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in extra],
                licenses=sorted({r.get("license") or r.get("corpus_license") or "see source" for r in rows}),
                training_ids=[r["id"] for r in rows], training_artists=sorted({r["artist"] for r in rows}),
                training_feature_sha256=[r["feature_sha256"] for r in rows], limitation=LIMITATION)
    with output.open("xb") as f:
        np.savez_compressed(f, meta=json.dumps(meta), **{k: v.astype(np.float32) for k, v in weights.items()})
    return dict(recordings=len(rows), examples=len(x), ragas=len(labels), splits=meta["splits"])


def benchmark(manifest, model):
    """Score automatic-Sa raga recognition on the held-out test fold."""
    path, data = _corpus(manifest)
    loaded = load(model)
    meta, weights = loaded
    rows, p_supplied, truth = [], [], []
    for r in data["recordings"]:
        if r["split"] != "test":
            continue
        if (r["id"] in meta["training_ids"] or r["feature_sha256"] in meta["training_feature_sha256"]
                or r["artist"] in meta["training_artists"]):
            raise ValueError("Test recording or artist was used for training")
        times, hz = _contour(path, r)
        out = rank(times, hz, loaded)
        row = dict(id=r["id"], raga=r["raga"], actual_sa=r["sa_hz"], joint_sa=None, joint_raga=None, supplied_sa_raga=None,
                   sa_correct=False, sa_top3=False, raga_top3=False)
        if out:
            x, t, frequencies = features(resample(times, hz), meta["version"])
            near = int(np.argmin([cents_distance(f, r["sa_hz"]) for f in frequencies]))
            given = scores(x, t, weights)[near]
            row.update(joint_sa=out["sa_hz"], joint_raga=out["raga"], supplied_sa_raga=meta["labels"][int(given.argmax())],
                       sa_correct=cents_distance(out["sa_hz"], r["sa_hz"]) <= 50,
                       sa_top3=any(cents_distance(f, r["sa_hz"]) <= 50 for f in out["sa_ranking_hz"][:3]),
                       raga_top3=r["raga"] in out["ragas"][:3])
        rows.append(row)
    if not rows:
        raise ValueError("No held-out recordings")
    counts = dict(raga=sum(r["joint_raga"] == r["raga"] for r in rows), sa=sum(r["sa_correct"] for r in rows),
                  sa_and_raga=sum(r["sa_correct"] and r["joint_raga"] == r["raga"] for r in rows),
                  raga_top3=sum(r["raga_top3"] for r in rows), sa_top3=sum(r["sa_top3"] for r in rows),
                  raga_supplied_sa=sum(r["supplied_sa_raga"] == r["raga"] for r in rows))
    return dict(recordings=len(rows), counts=counts, training_splits=meta["splits"], limitation=LIMITATION
                + " The HMD test fold has been reused across project versions, so it is not a blind test.", details=rows)


def apply_model(report, path):
    """Attach the joint result beside the existing Sa and raga evidence."""
    path = Path(path)
    loaded = load(path)
    m = report["melody"]
    contour = m.get("contour")
    result = dict(status="insufficient_pitch", confirmed=False, model=path.name,
                  model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), limitation=LIMITATION)
    m["joint_sa_raga"] = result
    if not contour or len(contour["hz"]) < 2:
        return report
    hz = np.array([v or 0 for v in contour["hz"]], dtype=float)
    out = rank(contour["first_s"]+np.arange(len(hz))*contour["hop_s"], hz, loaded)
    if out:
        sa = m.get("sa_hz")
        result.update(status="closed_set_hypotheses", **out,
                      agrees_with_report_sa=bool(cents_distance(out["sa_hz"], sa) <= 50) if sa else None)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("train")
    p.add_argument("manifest", type=Path)
    p.add_argument("--model", required=True, type=Path, help="New .npz model file")
    p.add_argument("--splits", nargs="+", default=["train", "validation"], choices=["train", "validation"])
    p.add_argument("--extra", nargs="+", default=[], type=Path, help="Extra training manifests, e.g. from shrota.open_corpus")
    p.add_argument("--new-ragas", action="store_true", help="Let extra manifests add ragas the main corpus lacks")
    p = commands.add_parser("benchmark")
    p.add_argument("manifest", type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("-o", "--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "train":
            print(json.dumps(train(args.manifest, args.model, args.splits, args.extra, args.new_ragas)))
        else:
            if args.output.exists():
                raise ValueError("Output already exists")
            result = benchmark(args.manifest, args.model)
            with args.output.open("x") as f:
                json.dump(result, f, indent=2, allow_nan=False)
            print(json.dumps(result["counts"]))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
