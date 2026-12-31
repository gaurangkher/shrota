"""Nearest-neighbour baselines: melody surfaces (Gulati et al. 2016) and pitch distributions
(after Chordia and Senturk 2013), with Sa supplied or found jointly over all 120 rotations.

python research/raga_paper/baselines.py CACHE_DIR -o OUT.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ablation import folds

EPS = 1e-12


def distances(q, r, kind):
    """All pairwise distances between rows of q and rows of r."""
    if kind == "frobenius":
        return (q**2).sum(1)[:, None]+(r**2).sum(1)[None]-2*q@r.T
    if kind == "bhattacharyya":
        return -np.log(np.maximum(np.sqrt(q)@np.sqrt(r).T, EPS))
    q, r = q+EPS, r+EPS
    lq, lr = np.log(q), np.log(r)
    return (q*lq).sum(1)[:, None]+(r*lr).sum(1)[None]-q@lr.T-lq@r.T


def rotations(v, step=1):
    n = v.shape[0]
    axes = tuple(range(v.ndim))
    return np.stack([np.roll(v, (-k,)*v.ndim, axes).ravel() for k in range(0, n, step)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("-o", "--output", required=True, type=Path)
    a = p.parse_args()
    rows = json.loads((a.cache/"rows.json").read_text())
    keep = [i for i, r in enumerate(rows) if r["split"] != "extra"]
    rows = [rows[i] for i in keep]
    n = len(rows)
    raga = np.array([r["raga"] for r in rows])
    artist = np.array([r["artist"].casefold() for r in rows])
    split = np.array([r["split"] for r in rows])
    masks = {"leave_one_out": ~np.eye(n, dtype=bool),
             "leave_one_artist_out": artist[:, None] != artist[None],
             "fixed_split": np.repeat((split != "test")[None], n, 0)}
    # The same artist-grouped folds as ablation.py, on the development recordings and on all of them.
    for pool, k, seeds in (("development", 5, range(4)), ("all", 10, range(2))):
        inside = np.flatnonzero(split != "test") if pool == "development" else np.arange(n)
        for seed in seeds:
            f = np.full(n, -1)
            f[inside] = folds([artist[i] for i in inside], k, seed)
            masks[f"{pool}_seed{seed}"] = (f[:, None] != f[None]) & (f >= 0)[None]
    out = {}
    for feature, kinds in (("surfaces", ("frobenius", "kl", "bhattacharyya")), ("distributions", ("bhattacharyya",))):
        v = np.load(a.cache/f"{feature}.npy")[keep]
        ref = v.reshape(n, -1)
        for kind in kinds:
            # near[i, j, k]: distance from query i, read as if Sa were k*10 cents higher, to reference j
            near = np.stack([distances(rotations(q), ref, kind).T for q in v])
            for protocol, mask in masks.items():
                use = np.flatnonzero(split == "test") if protocol == "fixed_split" else (
                    np.flatnonzero(split != "test") if protocol.startswith("development") else np.arange(n))
                if not len(use):
                    continue
                sup = np.where(mask, near[:, :, 0], np.inf)[use].argmin(1)
                auto = np.where(mask[:, :, None], near, np.inf)[use].reshape(len(use), -1).argmin(1)
                j, k = np.divmod(auto, near.shape[2])
                cents = np.minimum(k, 120-k)*10
                hit = raga[j] == raga[use]
                out[f"{feature}/{kind}/{protocol}"] = dict(
                    n=len(use), raga_supplied_sa=int((raga[sup] == raga[use]).sum()), raga=int(hit.sum()),
                    sa=int((cents <= 50).sum()), both=int((hit & (cents <= 50)).sum()),
                    hits={rows[i]["id"]: bool(h) for i, h in zip(use, hit)},
                    hits_supplied={rows[i]["id"]: bool(raga[s] == raga[i]) for i, s in zip(use, sup)})
                print(feature, kind, protocol, {k: v for k, v in list(out[f"{feature}/{kind}/{protocol}"].items())[:5]}, flush=True)
    a.output.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
