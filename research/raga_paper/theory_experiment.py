"""Test written raga knowledge, ornaments, families and elimination on top of the joint model.

python research/raga_paper/theory_experiment.py CACHE_DIR -o OUT.json [--per-raga N] [--seeds 0 1 2 3]
The base model's settings are those of shrota.raga_joint. Nothing is tuned here.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from ablation import folds
from cache_theory import LABELS
from shrota import raga_joint as rj
from theory import RAGAS

ANGA = np.unique([RAGAS[r][4] for r in LABELS], return_inverse=True)[1]
THAATS = np.unique([RAGAS[r][3] for r in LABELS], return_inverse=True)[1]
C = len(LABELS)
PHRASES, DIRECTION, SCALE = [0, 1], [2, 3], [4, 5, 6]  # columns of the cached rule scores
LEARNED = {  # name: (ornaments, rule columns, sharing)
    "base": (False, [], None),
    "pakad phrases": (False, PHRASES, None),
    "aroha/avaroha": (False, DIRECTION, None),
    "jati/thaat, soft": (False, SCALE, None),
    "ornaments": (True, [], None),
    "anga sharing": (False, [], ANGA),
    "thaat sharing": (False, [], THAATS),
    "all learned": (True, PHRASES+DIRECTION+SCALE, ANGA),
}
D = {}


def project(x, sa):
    """The randomised projection of raga_joint.fit."""
    n, _, d = x.shape
    center = x[np.arange(n), sa].mean(0)
    q = np.random.default_rng(0).standard_normal((d, min(rj.COMPONENTS, 12*n, d))).astype(np.float32)
    flat = (x-center).reshape(-1, d)
    for _ in range(3):
        q, _ = np.linalg.qr(flat.T@(flat@q))
    return center, q


def fit(z, t, g, sa, y, classes, share=None):
    """Softmax over (Sa, class) with optional rule scores g and weights shared within groups."""
    n, s, k = z.shape
    a = 0 if share is None else share.max()+1
    member = np.eye(a)[share] if a else None  # class x group
    f = g.shape[3]
    cut = np.cumsum([k*classes, k*a, t.shape[2], f])
    rows = np.arange(n)

    def objective(p):
        w, u, tonic, v, b = np.split(p, cut)
        w, u = w.reshape(k, classes), u.reshape(k, a)
        total = w+u@member.T if a else w
        e = z@total+(t@tonic)[:, :, None]+b
        if f:
            e = e+g@v
        e = e.reshape(n, -1)
        e -= e.max(1)[:, None]
        q = np.exp(e)
        q /= q.sum(1)[:, None]
        target = sa*classes+y
        loss = -np.log(np.maximum(q[rows, target], 1e-300)).mean()+.5*rj.MELODY_PENALTY*((w**2).sum()+(u**2).sum())
        loss += .5*rj.TONIC_PENALTY*((tonic**2).sum()+(v**2).sum())
        q[rows, target] -= 1
        q = q.reshape(n, s, classes)/n
        gw = np.tensordot(z, q, ((0, 1), (0, 1)))
        return loss, np.concatenate([
            (gw+rj.MELODY_PENALTY*w).ravel(), (gw@member+rj.MELODY_PENALTY*u).ravel() if a else [],
            np.tensordot(t, q.sum(2), ((0, 1), (0, 1)))+rj.TONIC_PENALTY*tonic,
            np.tensordot(g, q, ((0, 1, 2), (0, 1, 2)))+rj.TONIC_PENALTY*v, q.sum((0, 1))])
    p = minimize(objective, np.zeros(cut[-1]+classes), jac=True, method="L-BFGS-B", options=dict(maxiter=120)).x
    w, u, tonic, v, b = np.split(p, cut)
    return (w.reshape(k, classes)+(u.reshape(k, a)@member.T if a else 0), tonic, v, b)


def predict(z, t, g, model):
    w, tonic, v, b = model
    e = z@w+(t@tonic)[:, :, None]+b
    if g.shape[3]:
        e = e+g@v
    e = e.reshape(len(z), -1)
    q = np.exp(e-e.max(1)[:, None])
    return (q/q.sum(1)[:, None]).reshape(len(z), z.shape[1], -1)


def run(job):
    seed, _, train, test = job
    owner, part, sa = D["meta"].T
    raga = D["raga"]
    fitted = np.flatnonzero(np.isin(owner, train) & ((part < 4) | D["clips"]))
    ev = np.flatnonzero(np.isin(owner, test) & ((part == 0) | (part >= 4)))
    y, truth = raga[owner[fitted]], raga[owner[ev]]
    t, te = D["t"][fitted].astype(float), D["t"][ev].astype(float)
    rules, rules_e = D["rules"][fitted].astype(float), D["rules"][ev].astype(float)
    mean, std = rules.mean((0, 1, 2)), rules.std((0, 1, 2))+1e-9
    outside = rules_e[..., 4]
    rules, rules_e = (rules-mean)/std, (rules_e-mean)/std
    z, ze = {}, {}
    for orn in (False, True):
        x, xe = D["x"][fitted], D["x"][ev]
        if orn:
            x, xe = np.concatenate([x, D["ornaments"][fitted]], 2), np.concatenate([xe, D["ornaments"][ev]], 2)
        center, q = project(x, sa[fitted])
        z[orn], ze[orn] = ((x-center)@q).astype(float), ((xe-center)@q).astype(float)
    out = []

    def record(name, best_sa, best_raga, probability=None):
        for j, e in enumerate(ev):
            out.append((name, seed, D["rows"][owner[e]]["id"], "full" if part[e] == 0 else "clip", bool(best_raga[j] == truth[j]),
                        bool(best_sa[j] == sa[e]), None if probability is None else float(-np.log(max(probability[j, truth[j]], 1e-6))),
                        LABELS[truth[j]], LABELS[best_raga[j]]))
    for name, (orn, columns, share) in LEARNED.items():
        model = fit(z[orn], t, rules[..., columns], sa[fitted], y, C, share)
        p = predict(ze[orn], te, rules_e[..., columns], model)
        k, r = np.divmod(p.reshape(len(ev), -1).argmax(1), C)
        record(name, k, r, p.sum(1))
        if name == "base":
            base = p
    for limit in (.05, .1, .2):
        keep = np.where(outside <= limit, base, 0)
        none = keep.reshape(len(ev), -1).max(1) == 0
        keep[none] = base[none]
        record(f"jati/thaat, hard {round(100*limit)}%", *np.divmod(keep.reshape(len(ev), -1).argmax(1), C))
    family = base.sum(1)@np.eye(ANGA.max()+1)[ANGA]
    inside = np.where(ANGA[None] == family.argmax(1)[:, None], 1, 0)[:, None]*base
    k, r = np.divmod(inside.reshape(len(ev), -1).argmax(1), C)
    record("anga first", k, r)
    special = r.copy()
    for a in range(ANGA.max()+1):
        members = np.flatnonzero(ANGA == a)
        use, asked = np.flatnonzero(np.isin(y, members)), np.flatnonzero(family.argmax(1) == a)
        if len(np.unique(y[use])) < 2 or not len(asked):
            continue
        none = np.zeros((1, 1, 1, 0))
        one = z[False][use, sa[fitted][use]][:, None]
        blank = np.zeros((len(use), 1, 1))
        m = fit(one, blank, np.broadcast_to(none, (len(use), 1, len(members), 0)), np.zeros(len(use), int),
                np.searchsorted(members, y[use]), len(members))
        q = predict(ze[False][asked, k[asked]][:, None], np.zeros((len(asked), 1, 1)),
                    np.broadcast_to(none, (len(asked), 1, len(members), 0)), m)
        special[asked] = members[q[:, 0].argmax(1)]
    record("anga specialist", k, special)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("-o", "--output", required=True, type=Path)
    p.add_argument("--per-raga", type=int, help="Keep only this many training recordings of each raga")
    p.add_argument("--train-clips", action="store_true", help="Also train on three 60 s clips of each training recording")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    rows = json.loads((a.cache/"rows.json").read_text())
    D.update(rows=rows, clips=a.train_clips, raga=np.array([LABELS.index(r["raga"]) for r in rows]), meta=np.load(a.cache/"meta.npy"),
             **{k: np.load(a.cache/f"{k}.npy", mmap_mode="r") for k in ("x", "t", "rules", "ornaments")})
    jobs = []
    for seed in a.seeds:
        f = folds([r["artist"].casefold() for r in rows], a.folds, seed)
        for k in range(a.folds):
            train = np.flatnonzero(f != k)
            if a.per_raga:
                order = np.random.default_rng([seed, k]).permutation(train)
                train = np.concatenate([[i for i in order if D["raga"][i] == r][:a.per_raga] for r in range(C)]).astype(int)
            jobs.append((seed, k, train, np.flatnonzero(f == k)))
    out = []
    with Pool(a.workers) as pool:
        for i, part in enumerate(pool.imap_unordered(run, jobs)):
            out += part
            print(i+1, "of", len(jobs), flush=True)
    a.output.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
