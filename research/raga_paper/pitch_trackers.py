"""Score whole recordings with the pitch contour from different trackers.

python research/raga_paper/pitch_trackers.py INDEX.csv CACHE_DIR --audio DIR --crepe DIR --work NEW_DIR
INDEX.csv is an open_corpus index with one file per recording. CACHE_DIR comes from cache_features.py.
The model is fitted on the HMD development recordings only. --crepe holds the contours from shrota.open_corpus.
pYIN needs librosa.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from baselines import distances, rotations
from cache_features import surface
from shrota import raga_joint as rj
from shrota.audio import HOP, RATE, WINDOW, decode, pitch
from shrota.open_corpus import read_index
from shrota.raga_model import resample
from shrota.tonic import cents_distance


def extract(job):
    path, name, output = job
    signal = decode(path)
    if name == "autocorrelation":
        frames = np.lib.stride_tricks.sliding_window_view(signal, WINDOW)[::HOP]
        hz = np.concatenate([pitch(frames[i:i+512].astype(float)) for i in range(0, len(frames), 512)])
        times = .5*WINDOW/RATE+np.arange(len(hz))*HOP/RATE
    else:
        import librosa
        parts = []
        for start in range(0, len(signal), 60*RATE):  # one-minute blocks limit the memory use
            block = signal[start:start+60*RATE]
            if len(block) < 2048:
                continue
            f0, voiced, _ = librosa.pyin(block, sr=RATE, fmin=70, fmax=1000, frame_length=1024, hop_length=HOP)
            parts.append(np.where(voiced & np.isfinite(f0), f0, 0.)[:len(block)//HOP])
        hz = np.concatenate(parts)
        times = np.arange(len(hz))*HOP/RATE
    np.savez(output, times=times, hz=hz)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("cache", type=Path)
    for name in ("audio", "crepe", "work"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.work.mkdir(parents=True)
    index = read_index(a.index)
    with Pool(a.workers) as pool:
        pool.map(extract, [(a.audio/r["files"], k, a.work/f"{r['id']}-{k}.npz")
                           for k in ("autocorrelation", "pyin") for r in index], chunksize=1)
    rows = json.loads((a.cache/"rows.json").read_text())
    owner, _, sa = np.load(a.cache/"meta.npy").T
    development = [i for i, r in enumerate(rows) if r["split"] in ("train", "validation")]
    labels = sorted({rows[i]["raga"] for i in development})
    pick = np.flatnonzero(np.isin(owner, development))
    weights = rj.fit(np.load(a.cache/"x.npy", mmap_mode="r")[pick], np.load(a.cache/"t.npy")[pick], sa[pick],
                     np.array([labels.index(rows[i]["raga"]) for i in owner[pick]]), len(labels))
    surfaces = np.load(a.cache/"surfaces.npy")[development].reshape(len(development), -1)
    out = []
    for name in ("crepe-tiny", "pyin", "autocorrelation"):
        for r in index:
            with np.load(a.crepe/f"{r['id']}.npz" if name == "crepe-tiny" else a.work/f"{r['id']}-{name}.npz") as z:
                times, hz = z["times"], z["hz"].astype(float)
            row = dict(tracker=name, id=r["id"], raga=r["raga"], joint=None, sa=False, voiced=float((hz > 0).mean()))
            found = rj.features(resample(times, hz))
            if found:
                k, c = divmod(int(rj.scores(found[0], found[1], weights).argmax()), len(labels))
                row.update(joint=labels[c], sa=bool(cents_distance(found[2][k], float(r["sa_hz"])) <= 50))
            near = distances(rotations(surface(times, hz, 130.)[0]), surfaces, "kl").min(0).argmin()
            row["surfaces"] = rows[development[near]]["raga"]
            out.append(row)
        v = [r for r in out if r["tracker"] == name]
        print(f"{name:16s} joint={sum(r['joint'] == r['raga'] for r in v)}/{len(v)} sa={sum(r['sa'] for r in v)} "
              f"surfaces={sum(r['surfaces'] == r['raga'] for r in v)} voiced={np.mean([r['voiced'] for r in v]):.2f}")
    (a.work/"scores.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
