"""Paired comparisons with an artist-cluster bootstrap, from the outputs of ablation.py and baselines.py.

python research/raga_paper/compare.py CACHE_DIR ABLATION.json BASELINES.json --pool development|all
"""
import argparse
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("cache", type=Path)
p.add_argument("ablation", type=Path)
p.add_argument("baselines", type=Path)
p.add_argument("--pool", choices=["development", "all"], required=True)
p.add_argument("--reference", default="full")
a = p.parse_args()
artist = {r["id"]: r["artist"].casefold() for r in json.loads((a.cache/"rows.json").read_text())}
hits = {}  # system -> recording -> share of repeats that are correct
for r in json.loads(a.ablation.read_text()):
    hits.setdefault(r["config"], {}).setdefault(r["id"], []).append(r["raga"] == r["predicted"])
for name, v in json.loads(a.baselines.read_text()).items():
    if f"/{a.pool}_seed" in name:
        for i, h in v["hits"].items():
            hits.setdefault(name.rsplit("/", 1)[0], {}).setdefault(i, []).append(h)
ids = sorted(hits[a.reference])
groups = sorted({artist[i] for i in ids})
member = np.array([[artist[i] == g for i in ids] for g in groups], float)
draws = np.random.default_rng(0).multinomial(len(groups), [1/len(groups)]*len(groups), size=10000)@member
score = {k: np.array([np.mean(v[i]) for i in ids]) for k, v in hits.items() if set(v) == set(ids)}
for k, v in score.items():
    d = score[a.reference]-v
    low, high = np.percentile(draws@d/draws.sum(1), [2.5, 97.5])*100
    s = np.percentile(draws@v/draws.sum(1), [2.5, 97.5])*100
    print(f"{k:38s} {100*v.mean():5.1f}% [{s[0]:.1f}, {s[1]:.1f}]  {a.reference} minus this: {100*d.mean():+5.1f} [{low:+.1f}, {high:+.1f}]")
