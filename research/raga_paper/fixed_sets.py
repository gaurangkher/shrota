"""Repeat the scores on the 85 HMD test recordings and on the recordings from other sources.

python research/raga_paper/fixed_sets.py CACHE_DIR -o OUT.json
This repeats published scores with fixed settings. It is not a new evaluation and must not be used to choose settings.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import ablation
from baselines import distances, rotations

FIRST = "stronger penalty, no phrases (V25)"
ablation.CONFIGS["first version"] = dict(ablation.CONFIGS[FIRST], excerpts=False)


def nearest(v, raga, train, test, kind):
    """Raga of the closest reference over all rotations, with Sa unknown."""
    ref = v[train].reshape(len(train), -1)
    return [raga[train[np.argmin(distances(rotations(v[i]), ref, kind).min(0))]] for i in test]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("-o", "--output", required=True, type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    rows = json.loads((a.cache/"rows.json").read_text())
    ablation.C.update(rows=rows, meta=np.load(a.cache/"meta.npy"), x=np.load(a.cache/"x.npy", mmap_mode="r"),
                      t=np.load(a.cache/"t.npy"))
    split = np.array([r["split"] for r in rows])
    raga = [r["raga"] for r in rows]
    small, test, extra = (list(np.flatnonzero(split == s)) for s in ("train", "test", "extra"))
    development = list(np.flatnonzero((split == "train") | (split == "validation")))
    outside = [i for i in extra if not rows[i]["id"].startswith("saraga:")]  # first two sources only
    jobs = {"test: joint, first version, 142": ("first version", small, test),
            "test: joint, first version, 215": ("first version", development, test),
            "test: joint, with excerpts, 215": (FIRST, development, test),
            "test: joint, final, 215 + 33": ("full", development+extra, test),
            "other sources: joint, with excerpts": (FIRST, development, outside),
            "other sources: joint, final": ("full", development, outside)}
    with Pool(a.workers) as pool:
        found = pool.map(ablation.run, [(c, 0, 0, train, use) for c, train, use in jobs.values()], chunksize=1)
    out = dict(zip(jobs, found))
    for feature, kind, name in (("surfaces", "kl", "melody surfaces, KL"), ("distributions", "bhattacharyya", "pitch distribution")):
        v = np.load(a.cache/f"{feature}.npy")
        for label, train, use in (("test: %s, 215", development, test), ("test: %s, 215 + 33", development+extra, test),
                                  ("other sources: %s", development, outside)):
            guess = nearest(v, raga, train, use, kind)
            out[label % name] = [dict(id=rows[i]["id"], raga=raga[i], predicted=g) for i, g in zip(use, guess)]
    for name, r in out.items():
        line = f"{name:42s} raga={sum(v['raga'] == v['predicted'] for v in r)}/{len(r)}"
        if "sa" in r[0]:
            line += f" sa={sum(v['sa'] for v in r)} supplied={sum(v['raga'] == v['predicted_supplied'] for v in r)}"
        print(line, "ncert", sum(v["raga"] == v["predicted"] for v in r if v["id"].startswith("ncert")))
    a.output.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
