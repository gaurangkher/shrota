"""Artist-grouped cross-validation of the joint model and its ablations.

python research/raga_paper/ablation.py CACHE_DIR -o OUT.json [--pool development|all] [--seeds 0 1]
Every configuration uses the settings shipped in shrota.raga_joint. Nothing is tuned here.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from shrota import raga_joint as rj

N_SURFACE = len(rj.LAGS)*(rj.BINS//2)**2
HELD = rj.BASE_DIM+12**3
BLOCKS = dict(surfaces=slice(0, N_SURFACE), sequence=slice(N_SURFACE, rj.BASE_DIM),
              held=slice(rj.BASE_DIM, HELD), skips=slice(HELD, rj.MELODY_DIM))
CONFIGS = {
    "full": {},
    "no held-note triples": dict(drop=["held"]),
    "no skip pairs": dict(drop=["skips"]),
    "no phrase features": dict(drop=["held", "skips"]),
    "no surfaces": dict(drop=["surfaces"]),
    "no note sequences": dict(drop=["sequence"]),
    "no tonic features": dict(tonic=False),
    "no excerpts": dict(excerpts=False),
    "stronger penalty, no phrases (V25)": dict(drop=["held", "skips"], base=1/rj.BASE_WEIGHT),
    "plus extra recordings": dict(extra=True),
    "Sa first, then raga": dict(sequential=True),
}
C = {}


def folds(groups, k, seed):
    """Assign whole groups to k folds, largest first, always to the smallest fold."""
    names = sorted(set(groups))
    order = np.random.default_rng(seed).permutation(len(names))
    size = {g: groups.count(g) for g in names}
    load, where = [0]*k, {}
    for g in sorted((names[i] for i in order), key=lambda g: -size[g]):
        j = int(np.argmin(load))
        where[g] = j
        load[j] += size[g]
    return np.array([where[g] for g in groups])


def run(job):
    name, seed, fold, train, test = job
    cfg, rows, meta = CONFIGS[name], C["rows"], C["meta"]
    owner, part, sa = meta.T
    pick = np.isin(owner, train) & ((part == 0) | cfg.get("excerpts", True))
    ev = np.flatnonzero(np.isin(owner, test) & (part == 0))
    labels = sorted({rows[i]["raga"] for i in train})
    known = {r: i for i, r in enumerate(labels)}
    y = np.array([known[rows[i]["raga"]] for i in owner[pick]])

    def melody(index):
        x = C["x"][index].copy()
        x[:, :, :rj.BASE_DIM] *= cfg.get("base", 1)
        for b in cfg.get("drop", []):
            x[:, :, BLOCKS[b]] = 0
        return x
    x, t = melody(np.flatnonzero(pick)), C["t"][pick]*cfg.get("tonic", True)
    xe, te = melody(ev), C["t"][ev]*cfg.get("tonic", True)
    if cfg.get("sequential"):
        # Two separate stages: Sa from the tonic features, raga from the melody read at the reference Sa.
        flat = np.zeros((len(t), 12, 1), np.float32)
        first = rj.fit(flat, t, sa[pick], np.zeros(len(t), int), 1)
        weights = second_stage(x[np.arange(len(x)), sa[pick]], y, len(labels))
        guess = (te@first["tonic"]).argmax(1)
        s = np.stack([m@weights[0]+weights[1] for m in xe])
        raga, given = s[np.arange(len(ev)), guess].argmax(1), s[np.arange(len(ev)), sa[ev]].argmax(1)
    else:
        w = rj.fit(x, t, sa[pick], y, len(labels))
        p = np.stack([rj.scores(a, b, w) for a, b in zip(xe, te)])
        guess, raga = np.divmod(p.reshape(len(ev), -1).argmax(1), len(labels))
        given = p[np.arange(len(ev)), sa[ev]].argmax(1)
    return [dict(config=name, seed=seed, id=rows[owner[e]]["id"], raga=rows[owner[e]]["raga"], predicted=labels[r],
                 predicted_supplied=labels[g], sa=bool(k == sa[e])) for e, r, g, k in zip(ev, raga, given, guess)]


def second_stage(x, y, classes):
    """Raga softmax at a known Sa, with the same projection size and penalty as the joint model."""
    from scipy.optimize import minimize
    center = x.mean(0)
    _, _, v = np.linalg.svd(x-center, full_matrices=False)
    basis = v[:rj.COMPONENTS].T
    z = ((x-center)@basis).astype(float)
    n, k = z.shape

    def objective(p):
        w, b = p[:k*classes].reshape(k, classes), p[k*classes:]
        s = z@w+b
        s -= s.max(1)[:, None]
        q = np.exp(s)
        q /= q.sum(1)[:, None]
        loss = -np.log(np.maximum(q[np.arange(n), y], 1e-300)).mean()+.5*rj.MELODY_PENALTY*(w**2).sum()
        q[np.arange(n), y] -= 1
        return loss, np.concatenate([(z.T@q/n+rj.MELODY_PENALTY*w).ravel(), q.mean(0)])
    p = minimize(objective, np.zeros((k+1)*classes), jac=True, method="L-BFGS-B", options=dict(maxiter=120)).x
    w = basis@p[:k*classes].reshape(k, classes)
    return w, p[k*classes:]-center@w


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("-o", "--output", required=True, type=Path)
    p.add_argument("--pool", choices=["development", "all"], default="development")
    p.add_argument("--group", choices=["artist", "recording"], default="artist")
    p.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    rows = json.loads((a.cache/"rows.json").read_text())
    C.update(rows=rows, meta=np.load(a.cache/"meta.npy"), x=np.load(a.cache/"x.npy", mmap_mode="r"), t=np.load(a.cache/"t.npy"))
    main_rows = [i for i, r in enumerate(rows) if r["split"] != "extra" and (a.pool == "all" or r["split"] != "test")]
    extra = [i for i, r in enumerate(rows) if r["split"] == "extra"]
    jobs = []
    for seed in a.seeds:
        groups = [rows[i]["artist"].casefold() if a.group == "artist" else rows[i]["id"] for i in main_rows]
        f = folds(groups, a.folds, seed)
        for name in a.configs:
            for k in range(a.folds):
                test = [i for i, j in zip(main_rows, f) if j == k]
                held = {rows[i]["artist"].casefold() for i in test}
                train = [i for i, j in zip(main_rows, f) if j != k]
                if CONFIGS[name].get("extra"):
                    train += [i for i in extra if rows[i]["artist"].casefold() not in held]
                jobs.append((name, seed, k, train, test))
    out = []
    with Pool(a.workers) as pool:
        for part in pool.imap_unordered(run, jobs):
            out += part
    for name in a.configs:
        r = [v for v in out if v["config"] == name]
        print(f"{name:38s} n={len(r)} raga={sum(v['raga'] == v['predicted'] for v in r)} sa={sum(v['sa'] for v in r)} "
              f"supplied={sum(v['raga'] == v['predicted_supplied'] for v in r)}", flush=True)
    a.output.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
