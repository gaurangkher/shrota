"""Summarise theory_experiment.py: python research/raga_paper/theory_summary.py CACHE_DIR OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np

artist = {r["id"]: r["artist"].casefold() for r in json.loads((Path(sys.argv[1])/"rows.json").read_text())}
data = {}
for name, _, i, kind, ok, _, loss, *_ in json.loads(Path(sys.argv[2]).read_text()):
    data.setdefault(kind, {}).setdefault(name, {}).setdefault(i, []).append((ok, np.nan if loss is None else loss))
for kind, systems in data.items():
    ids = sorted(systems["base"])
    groups = sorted({artist[i] for i in ids})
    member = np.array([[artist[i] == g for i in ids] for g in groups], float)
    draws = np.random.default_rng(0).multinomial(len(groups), [1/len(groups)]*len(groups), size=10000)@member
    score = {k: np.array([np.mean(v[i], 0) for i in ids]) for k, v in systems.items()}
    total = sum(len(v) for v in systems["base"].values())
    print(f"\n{kind}, {total} predictions")
    for k, s in score.items():
        d = s-score["base"]
        lo, hi = np.percentile(draws@d/draws.sum(1)[:, None], [2.5, 97.5], axis=0)
        right = sum(o for v in systems[k].values() for o, _ in v)
        print(f"{k:22s} {right:5d} {100*s[:, 0].mean():5.1f}%  change {100*d[:, 0].mean():+5.1f} [{100*lo[0]:+.1f}, {100*hi[0]:+.1f}]"
              f"   log loss {s[:, 1].mean():.3f} {d[:, 1].mean():+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]")
