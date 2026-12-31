"""Cache joint-model features and melody surfaces for the raga paper experiments.

python research/raga_paper/cache_features.py MANIFEST CACHE_DIR [--extra MANIFEST ...]
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from shrota import raga_joint as rj
from shrota.raga_model import resample
from shrota.tonic import cents_distance

ETA, SIGMA, ALPHA, TAU = 120, 2, .75, .3  # defaults of Gulati et al. (2016)


def smooth(x, sigma, axes):
    offsets = np.arange(-9, 10)
    kernel = np.exp(-.5*(offsets/sigma)**2)
    kernel /= kernel.sum()
    for axis in axes:
        x = sum(w*np.roll(x, o, axis) for w, o in zip(kernel, offsets))
    return x


def surface(times, hz, reference):
    """Time-delayed melody surface and smoothed pitch distribution at 10-cent bins."""
    hop = float(np.median(np.diff(times)))
    lag = round(TAU/hop)
    voiced = hz > 0
    bins = np.zeros(len(hz), int)
    bins[voiced] = np.rint(ETA*np.log2(hz[voiced]/reference)).astype(int) % ETA
    both = voiced[:-lag] & voiced[lag:]
    s = np.bincount(bins[:-lag][both]*ETA+bins[lag:][both], minlength=ETA**2).reshape(ETA, ETA).astype(float)
    s = smooth((s/s.max())**ALPHA, SIGMA, (0, 1))
    d = smooth(np.bincount(bins[voiced], minlength=ETA).astype(float), SIGMA, (0,))
    return (s/s.sum()).astype(np.float32), (d/d.sum()).astype(np.float32)


def one(job):
    root, r = job
    with np.load(Path(root)/r["file"], allow_pickle=False) as z:
        times, hz = z["times"], z["hz"].astype(float)
    grid = resample(times, hz)
    cuts = [len(grid)*i//rj.EXCERPTS for i in range(rj.EXCERPTS+1)]
    parts = []
    for k, part in enumerate([grid]+[grid[a:b] for a, b in zip(cuts, cuts[1:])]):
        f = rj.features(part)
        if f is not None:
            sa = int(np.argmin([cents_distance(v, r["sa_hz"]) for v in f[2]]))
            parts.append((k, f[0].astype(np.float32), f[1].astype(np.float32), f[2], sa))
    return r, parts, surface(times, hz, r["sa_hz"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--extra", nargs="*", default=[], type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.cache.mkdir(parents=True)
    jobs = [(a.manifest.parent, r) for r in json.loads(a.manifest.read_text())["recordings"]]
    for m in a.extra:
        jobs += [(m.parent, dict(r, split="extra")) for r in json.loads(m.read_text())["recordings"]]
    rows, x, t, f, meta, s, d = [], [], [], [], [], [], []
    with Pool(a.workers) as pool:
        for i, (r, parts, (surf, dist)) in enumerate(pool.imap(one, jobs)):
            rows.append({k: r[k] for k in ("id", "raga", "artist", "split", "sa_hz")})
            s.append(surf)
            d.append(dist)
            for k, melody, tonic, hz, sa in parts:
                x.append(melody)
                t.append(tonic)
                f.append(hz)
                meta.append((i, k, sa))
    for name, v in dict(x=x, t=t, f=f, meta=meta, surfaces=s, distributions=d).items():
        np.save(a.cache/f"{name}.npy", np.array(v))
    (a.cache/"rows.json").write_text(json.dumps(rows))
    print(len(rows), "recordings", len(x), "examples")


if __name__ == "__main__":
    main()
