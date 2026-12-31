"""Class-balanced Hindustani count and matra-rate estimation on 60 s drum onsets."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import sam_model
from .provenance import sha256_file

FRAMES = 6000
LAGS = np.geomspace(12, 2400, 72)  # 10 ms frames
RATES = np.arange(10, 301)


def correlations(flux):
    x = np.asarray(flux)
    if x.shape != (FRAMES, 6) or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Expected one 60-second window of finite six-band drum onsets")
    z = sam_model.normalize(x)
    signals = np.stack([z[:, :2].mean(1), z[:, 2:].mean(1), z.mean(1)])
    signals -= signals.mean(1, keepdims=True)
    if np.max(np.std(signals, axis=1)) < 1e-5:
        return None
    spectrum = np.fft.rfft(signals, n=16384)
    ac = np.fft.irfft(abs(spectrum)**2)[:, :FRAMES//2]
    return ac / np.maximum(ac[:, :1], 1e-9)


def profile(ac):
    # Local maxima allow small tempo variation without equating different pulse levels.
    return np.concatenate([ac[:, int(lag*.96):int(lag*1.04)+1].max(axis=1) for lag in LAGS])


def rate_features(ac, count):
    period = 6000. / RATES
    lags = np.arange(ac.shape[1])
    features = np.stack([np.interp(period * factor, lags, band, right=0.)
                         for band in ac for factor in (.5, 1, 2, 3, count/2, count)], axis=1)
    return (features-features.mean(0)) / np.maximum(features.std(0), .01)


def fit(rows):
    x = np.stack([r["x"] for r in rows])
    y = np.array([r["count"] for r in rows])
    ids = np.array([r["id"] for r in rows])
    classes = sorted(set(y.tolist()))
    # Equal total weight per count, then per recording within that count.
    w = np.zeros(len(rows))
    for c in classes:
        recordings = np.unique(ids[y == c])
        for rid in recordings:
            mask = (ids == rid) & (y == c)
            w[mask] = 1 / (len(classes)*len(recordings)*mask.sum())
    mean = np.average(x, axis=0, weights=w)
    scale = np.maximum(np.sqrt(np.average((x-mean)**2, axis=0, weights=w)), .02)
    x = (x-mean)/scale
    # Ridge discriminant with uniform class prior. Solve in sample space.
    targets = np.eye(len(classes))[np.searchsorted(classes, y)]
    a = x*np.sqrt(w[:, None])
    gram = np.einsum("ik,jk->ij", a, a)
    dual = np.linalg.solve(gram + np.eye(len(rows)), targets*np.sqrt(w[:, None]))
    coef = np.einsum("ij,ik->jk", a, dual)
    rate_gram = np.eye(rows[0]["rate_gram"].shape[0]) * .1
    rate_rhs = np.zeros(len(rate_gram))
    for mass, row in zip(w, rows):
        rate_gram += mass * row["rate_gram"]
        rate_rhs += mass * row["rate_rhs"]
    return dict(classes=classes, mean=mean.tolist(), scale=scale.tolist(), weights=coef.tolist(),
                rate_weights=np.linalg.solve(rate_gram, rate_rhs).tolist())


def rank_profile(x, model):
    scores = np.einsum("i,ij->j", (x-model["mean"])/model["scale"], model["weights"])
    return [(model["classes"][i], float(scores[i])) for i in np.argsort(-scores, kind="stable")]


def infer(flux, model):
    if model["version"] != 1 or model["source"] != "demucs_drums" or model["culture"] != "hindustani":
        raise ValueError("Incompatible rhythm window model")
    ac = correlations(flux)
    if ac is None:
        return None
    ranked = rank_profile(profile(ac), model)
    if len(ranked) < 2 or np.isclose(ranked[0][1], ranked[1][1]):
        return None
    count = ranked[0][0]
    scores = np.einsum("ij,j->i", rate_features(ac, count), model["rate_weights"])
    return dict(count=count, matras_per_minute=int(RATES[scores.argmax()]),
                count_scores=[dict(count=c, score=round(s, 5)) for c,s in ranked])


def train(root):
    recordings, hashes = sam_model.corpus([root], "hindustani")
    rows = []
    for record in recordings:
        if record["split"] != "train":
            continue
        if record["source"] != "demucs_drums":
            raise ValueError("Expected isolated drum features")
        path = root / record["feature_file"]
        if sha256_file(path) != record["feature_sha256"]:
            raise ValueError("Feature checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            flux, time = data["onset_flux"], data["time_s"]
        for section in record["tempo_segments"]:
            count, bpm = section["matras_per_cycle"], section["matras_per_minute"]
            if not count or not bpm or not RATES[0] <= bpm <= RATES[-1]:
                continue
            left, right = np.searchsorted(time, [section["start_s"],section["end_s"]])
            if right-left < FRAMES:
                continue
            start = (left+right-FRAMES)//2
            ac = correlations(flux[start:start+FRAMES])
            if ac is None:
                continue
            f = rate_features(ac, count)
            positive = abs(RATES/bpm-1) <= .04
            if not np.any(positive):
                continue
            weights = np.where(positive,.5/positive.sum(),.5/(~positive).sum())
            rows.append(dict(id=record["mbid"], count=int(count), bpm=bpm, x=profile(ac),
                             rate_gram=np.einsum("ni,nj,n->ij", f, f, weights),
                             rate_rhs=np.einsum("ni,n->i", f, weights*np.where(positive,1.,-1.))))
    if len(set(r["count"] for r in rows)) < 2:
        raise ValueError("Training requires multiple annotated counts")
    predictions = []
    ids = sorted({r["id"] for r in rows})
    for rid in ids:
        fold = fit([r for r in rows if r["id"] != rid])
        for r in rows:
            if r["id"] == rid:
                predictions.append((r["count"], rank_profile(r["x"],fold)[0][0]))
    model = fit(rows)
    model.update(version=1, source="demucs_drums", culture="hindustani", research_only=True,
                 license=sam_model.LICENSE, manifest_sha256=hashes[0], training_ids=ids,
                 train_support=dict(Counter(r["count"] for r in rows)),
                 training_recording_holdout=dict(total=len(predictions), correct=sum(y==p for y,p in predictions),
                                                 confusion=dict(Counter(f"{y}->{p}" for y,p in predictions))))
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = train(args.corpus)
    with args.output.open("x") as f:
        json.dump(model, f, allow_nan=False)
    print(model["train_support"], model["training_recording_holdout"])
