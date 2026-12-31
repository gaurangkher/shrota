"""Matras per cycle from 60 seconds of drum onsets, by matching learned cycle shapes.

Each annotated training section gives one template: its average six-band onset
pattern over one cycle. A new window is compared with every template at many
tempos and phases. A linear classifier turns the match scores into a count.
Input is `onset_flux` from the Hindustani `rhythm_corpus` features (100 Hz).
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .provenance import sha256_file

VERSION = 1
FRAMES = 6000          # 60 s at 100 Hz
RATE = 25              # template matching clock
STEPS = 24             # template positions per matra
CHUNK = 500            # 20 s: short cycles are matched per chunk so the tempo may drift
SHORT_CYCLE = 9.       # seconds
REGIMES = ((-np.inf, -1.2), (-1.2, .6), (.6, np.inf))  # log2 matra seconds: fast, medium, slow
PENALTY = 10.          # inverse of the usual C
# The most common name for a count. Other taals share these counts.
CONVENTIONAL = {6: "Dadra", 7: "Rupak", 8: "Keharwa", 10: "Jhaptal", 12: "Ektaal", 14: "Jhoomra", 16: "Teentaal"}
LIMITATION = ("Research estimate from separated Hindustani drums. Scores are uncalibrated, counts with few "
              "training sections are unreliable, and the named taal is only the usual name for the count.")


def _normalize(flux):
    y = np.log1p(flux/np.maximum(np.median(flux, 0)*4+1e-6, 1e-6))
    return y/np.maximum(np.quantile(y, .98, 0), 1e-3)


def _downsample(z):
    x = z[:len(z)//4*4].reshape(-1, 4, 6).max(1)
    kernel = [.25, .5, 1, .5, .25]
    return np.stack([np.convolve(band, kernel, "same") for band in x.T], 1)


def _window(flux):
    x = np.asarray(flux, dtype=float)
    if x.ndim != 2 or x.shape[1] != 6 or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Expected finite, non-negative six-band drum onsets")
    if len(x) < FRAMES-100:
        raise ValueError("Expected 60 seconds of drum onsets")
    x = x[:FRAMES]
    return np.pad(x, ((0, FRAMES-len(x)), (0, 0)))


def statistics(flux):
    """Onset density and gap distribution of one window."""
    z = _normalize(flux)
    m = z.mean(1)
    onsets = np.flatnonzero((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]) & (m[1:-1] > .25))
    gaps = np.diff(onsets) if len(onsets) > 2 else np.array([600])
    spread = np.histogram(np.log(gaps), np.linspace(np.log(5), np.log(600), 16))[0]/len(gaps)
    return np.concatenate([spread, [len(onsets)/60, np.log(np.median(gaps))], np.quantile(m, [.5, .8, .95]),
                           (z > .5).mean(0), z.mean(0)])


def template(flux, times, sams, section):
    """Average onset pattern over the annotated cycles of one section, or None."""
    count, period = int(section["matras_per_cycle"]), 60*section["matras_per_cycle"]/section["matras_per_minute"]
    a, b = np.searchsorted(times, [section["start_s"], section["end_s"]])
    y = _downsample(_normalize(flux[a:b]))
    clock, position = np.arange(len(y))/RATE, np.arange(count*STEPS)/(count*STEPS)
    cycles = [[np.interp(position*(v-u)+u-times[a], clock, band) for band in y.T]
              for u, v in zip(sams[:-1], sams[1:])
              if u >= section["start_s"] and v <= section["end_s"] and abs((v-u)/period-1) <= .25]
    return np.mean(cycles, 0).astype(np.float32) if len(cycles) >= 3 else None


class Matcher:
    """Best normalized correlation of a window with each template over tempo and phase."""

    def __init__(self, templates, periods):
        self.size = len(templates)
        self.banks = {}
        entries = {True: [], False: []}
        for i, period in enumerate(periods):
            step = .015 if period < 12 else .03
            for factor in np.exp(np.arange(np.log(.8), np.log(1.25), step)):
                entries[period*factor < SHORT_CYCLE].append((i, period*factor))
        for short, rows in entries.items():
            n = 1024 if short else 4096
            if rows:
                self.banks[short] = (np.array([i for i, _ in rows]), np.array([p for _, p in rows]),
                                     np.stack([self._spectrum(templates[i], p, n) for i, p in rows]))

    @staticmethod
    def _spectrum(pattern, period, n):
        steps = pattern.shape[1]
        phase = (np.arange(n)/RATE/period % 1)*steps
        k = phase.astype(int)
        wrapped = np.c_[pattern, pattern[:, :1]]
        wave = wrapped[:, k]*(1-(phase-k))+wrapped[:, k+1]*(phase-k)
        wave = wave-wave.mean(1, keepdims=True)
        return np.conj(np.fft.rfft(wave/max(np.linalg.norm(wave), 1e-9), n)).astype(np.complex64)

    def __call__(self, flux):
        """Score and period in seconds for each template."""
        y = _downsample(_normalize(flux))
        y = y-y.mean(0)
        best, period = np.zeros(self.size), np.ones(self.size)
        for short, (index, periods, spectra) in self.banks.items():
            n, length = (1024, CHUNK) if short else (4096, len(y))
            total = np.zeros(len(index))
            chunks = y.reshape(-1, length, 6)
            for c in chunks:
                x = np.fft.rfft((c/max(np.linalg.norm(c), 1e-6)).T, n).astype(np.complex64)
                match = np.fft.irfft(np.conj((x[None]*spectra).sum(1)), n)[:, :n-length]
                total += match.max(1)*np.sqrt(n/length)/len(chunks)
            for i, p, value in zip(index, periods, total):
                if value > best[i]:
                    best[i], period[i] = value, p
        return best, period


def summary(score, period, counts, classes, allowed=None):
    """Fixed-length description of the match scores. `allowed` masks templates."""
    allowed = np.ones(len(counts), bool) if allowed is None else allowed
    score = np.where(allowed, score, 0)
    pace = np.log2(np.maximum(period/counts, .05))
    out = []
    for c in classes:
        for low, high in REGIMES:
            s = -np.sort(-np.where((counts == c) & (pace >= low) & (pace < high), score, 0))
            out += [s[0], s[:3].mean()]
    out, top = np.array(out), score.max()
    votes = np.exp((score-top)/.02)*allowed
    votes /= votes.sum()
    return np.concatenate([out, out-top, [votes[counts == c].sum() for c in classes],
                           [(votes*pace).sum(), pace[score.argmax()], np.log(period[score.argmax()])]])


def _fit(x, y, weight, classes):
    """L2-regularized multinomial logistic regression on standardized features."""
    from scipy.optimize import minimize
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    z, n = (x-mean)/scale, len(classes)
    target = np.eye(n)[np.searchsorted(classes, y)]

    def loss(p):
        w, b = p[:-n].reshape(-1, n), p[-n:]
        s = z@w+b
        s -= s.max(1, keepdims=True)
        q = np.exp(s)
        q /= q.sum(1, keepdims=True)
        d = weight[:, None]*(q-target)
        value = -(weight*np.log(np.maximum((q*target).sum(1), 1e-300))).sum()+.5*PENALTY*(w**2).sum()
        return value, np.r_[(z.T@d+PENALTY*w).ravel(), d.sum(0)]
    p = minimize(loss, np.zeros((z.shape[1]+1)*n), jac=True, method="L-BFGS-B", options=dict(maxiter=400)).x
    return mean, scale, p[:-n].reshape(-1, n), p[-n:]


def _probabilities(x, fitted):
    mean, scale, w, b = fitted
    s = (x-mean)/scale@w+b
    s = np.exp(s-s.max(-1, keepdims=True))
    return s/s.sum(-1, keepdims=True)


def _performers(manifest):
    if manifest is None:
        return {}
    return {r["mbid"]: r["artist"] for r in json.loads(Path(manifest).read_text())["recordings"] if r.get("artist")}


def examples(root, splits, performers=None, windows=4):
    """Templates and 60 s windows from the annotated sections of a rhythm corpus."""
    root, names = Path(root), _performers(performers)
    data = json.loads((root/"manifest.json").read_text())
    if not data.get("complete") or data["clock"]["hop_s"] != .01:
        raise ValueError("Expected a complete 100 Hz rhythm corpus")
    patterns, rows = [], []
    for r in data["recordings"]:
        if r["split"] not in splits:
            continue
        if r["culture"] != "hindustani" or r["source"] != "demucs_drums":
            raise ValueError("Expected Hindustani isolated drum features")
        path = root/r["feature_file"]
        if sha256_file(path) != r["feature_sha256"]:
            raise ValueError("Feature checksum mismatch")
        with np.load(path, allow_pickle=False) as z:
            flux, times, sams = z["onset_flux"], z["time_s"], z["sam_reference_s"]
        who = names.get(r["mbid"], r["mbid"])
        for number, section in enumerate(r["tempo_segments"]):
            if not section["matras_per_cycle"] or not section["matras_per_minute"]:
                continue
            info = dict(id=r["mbid"], who=who, section=number, count=int(section["matras_per_cycle"]),
                        rate=float(section["matras_per_minute"]))
            pattern = template(flux, times, sams, section)
            if pattern is not None:
                patterns.append(dict(info, pattern=pattern, period=60*info["count"]/info["rate"]))
            a, b = np.searchsorted(times, [section["start_s"], section["end_s"]])
            if b-a < FRAMES:
                continue
            middle = (a+b-FRAMES)//2
            for k in sorted({middle, *np.linspace(a, b-FRAMES, min(windows, 1+(b-a-FRAMES)//1500)).astype(int)}):
                if flux[k:k+FRAMES].max() > 0:
                    rows.append(dict(info, flux=flux[k:k+FRAMES], middle=k == middle))
    return patterns, rows, sorted({r["license"] for r in [data]})


def _matrix(rows, patterns, scores, classes, without=None):
    """Features that never use a template by the window's own performer, nor by `without`."""
    who, counts = np.array([p["who"] for p in patterns]), np.array([p["count"] for p in patterns])
    return np.stack([np.r_[summary(s, p, counts, classes, (who != r["who"]) & (who != without)), r["statistics"]]
                     for r, (s, p) in zip(rows, scores)])


def _prepare(root, splits, performers):
    patterns, rows, licenses = examples(root, splits, performers)
    classes = sorted({r["count"] for r in rows})
    if len(classes) < 2 or len({r["who"] for r in rows}) < 2:
        raise ValueError("Need at least two counts and two performers")
    matcher = Matcher([p["pattern"] for p in patterns], [p["period"] for p in patterns])
    scores = []
    for r in rows:
        scores.append(matcher(r["flux"]))
        r["statistics"] = statistics(r.pop("flux"))
    sizes = Counter((r["id"], r["section"]) for r in rows)
    weight = np.array([1/sizes[r["id"], r["section"]] for r in rows])
    return patterns, rows, licenses, classes, scores, weight


def _evaluate(rows, patterns, scores, classes, weight):
    """Leave one performer out: neither templates nor windows by that performer are used."""
    y, who = np.array([r["count"] for r in rows]), np.array([r["who"] for r in rows])
    middle = np.array([r["middle"] for r in rows])
    counts = np.array([p["count"] for p in patterns])
    pairs, tempo = [], 0
    for name in sorted(set(who)):
        test = np.flatnonzero((who == name) & middle)
        if not len(test) or len(set(y[who != name])) < 2:
            continue
        x = _matrix(rows, patterns, scores, classes, name)
        fitted = _fit(x[who != name], y[who != name], weight[who != name], classes)
        allowed = np.array([p["who"] != name for p in patterns])
        for i in test:
            count = classes[int(_probabilities(x[i], fitted).argmax())]
            pairs.append((int(y[i]), count))
            tempo += abs(_rate(*scores[i], counts, count, allowed)/rows[i]["rate"]-1) <= .04
    return dict(sections=len(pairs), correct=sum(a == b for a, b in pairs), tempo_within_4_percent=int(tempo),
                by_count={str(c): f"{sum(a == b == c for a, b in pairs)}/{sum(a == c for a, _ in pairs)}" for c in classes},
                majority=max(Counter(a for a, _ in pairs).values()))


def _rate(score, period, counts, count, allowed=None):
    s = np.where((counts == count) & (True if allowed is None else allowed), score, -1)
    i = int(s.argmax())
    return 60*count/period[i]


def train(root, output, performers=None, splits=("train",)):
    output = Path(output)
    if output.suffix != ".npz" or output.exists():
        raise ValueError("Output must be a new .npz file")
    patterns, rows, licenses, classes, scores, weight = _prepare(root, splits, performers)
    check = _evaluate(rows, patterns, scores, classes, weight)
    x, y = _matrix(rows, patterns, scores, classes), np.array([r["count"] for r in rows])
    mean, scale, w, b = _fit(x, y, weight, classes)
    meta = dict(version=VERSION, classes=classes, counts=[p["count"] for p in patterns], licenses=licenses,
                periods=[p["period"] for p in patterns], training_ids=sorted({r["id"] for r in rows}),
                manifest_sha256=sha256_file(Path(root)/"manifest.json"), splits=sorted(splits),
                leave_one_performer_out=check, limitation=LIMITATION)
    with output.open("xb") as f:
        np.savez_compressed(f, meta=json.dumps(meta), mean=mean, scale=scale, weights=w, bias=b,
                            patterns=np.concatenate([p["pattern"] for p in patterns], 1))
    return check


def load(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in ("mean", "scale", "weights", "bias", "patterns")}
    counts = np.array(meta.get("counts", []), dtype=int)
    if (meta.get("version") != VERSION or not len(counts) or len(meta["periods"]) != len(counts)
            or arrays["patterns"].shape != (6, counts.sum()*STEPS) or arrays["weights"].shape[1] != len(meta["classes"])
            or not all(np.isfinite(a).all() for a in arrays.values())):
        raise ValueError("Invalid cycle count model")
    patterns = np.split(arrays["patterns"], np.cumsum(counts*STEPS)[:-1], axis=1)
    fitted = tuple(arrays[k] for k in ("mean", "scale", "weights", "bias"))
    return dict(meta=meta, counts=counts, matcher=Matcher(patterns, meta["periods"]), fitted=fitted)


def infer(flux, model):
    """Ranked cycle counts for one 60 s window. None when there are no drum onsets."""
    flux = _window(flux)
    if flux.max() <= 0:
        return None
    classes, counts = model["meta"]["classes"], model["counts"]
    score, period = model["matcher"](flux)
    p = _probabilities(np.r_[summary(score, period, counts, classes), statistics(flux)], model["fitted"])
    order = np.argsort(-p, kind="stable")
    count = classes[order[0]]
    return dict(count=count, matras_per_minute=round(float(_rate(score, period, counts, count)), 2),
                conventional_taal=CONVENTIONAL.get(count), confirmed=False, limitation=LIMITATION,
                candidates=[dict(count=classes[i], score=round(float(p[i]), 5)) for i in order])


def timeline(flux, model, hop_s=30):
    """Counts for overlapping 60 s windows across a whole recording."""
    flux = np.asarray(flux)
    starts = range(0, max(len(flux)-FRAMES, 0)+1, int(hop_s*100))
    return [dict(start_s=a/100, end_s=(a+FRAMES)/100, **out) for a in starts
            if (out := infer(flux[a:a+FRAMES], model)) is not None]


def pool(windows, start_s, end_s):
    """Count with the best mean log score over windows centred between two times."""
    inside = [w for w in windows if start_s <= (w["start_s"]+w["end_s"])/2 <= end_s]
    if not inside:
        return None
    totals = Counter()
    for w in inside:
        for c in w["candidates"]:
            totals[c["count"]] += np.log(c["score"]+1e-6)
    return max(totals, key=totals.get)


def benchmark(root, path, splits):
    """Score the middle window of each annotated section in held-out folds."""
    model = load(path)
    _, rows, _ = examples(root, splits, windows=1)
    if {r["id"] for r in rows} & set(model["meta"]["training_ids"]):
        raise ValueError("Held-out recording was used for training")
    details = []
    for r in rows:
        if r["middle"]:
            out = infer(r["flux"], model)
            details.append(dict(id=r["id"], section=r["section"], count=r["count"], predicted=out["count"],
                                rate=r["rate"], predicted_rate=out["matras_per_minute"]))
    return dict(sections=len(details), correct=sum(d["count"] == d["predicted"] for d in details), details=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("train")
    p.add_argument("corpus", type=Path, help="Folder written by shrota-rhythm-corpus")
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--performers", type=Path, help="Manifest naming the artist of each recording")
    p = commands.add_parser("benchmark")
    p.add_argument("corpus", type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--split", required=True, choices=["validation", "development_test"])
    args = parser.parse_args()
    try:
        if args.command == "train":
            print(json.dumps(train(args.corpus, args.model, args.performers)))
        else:
            print(json.dumps(benchmark(args.corpus, args.model, (args.split,)), indent=1))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
