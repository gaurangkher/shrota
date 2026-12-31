"""Cache rule-based and ornament features for whole recordings, thirds and three 60 s clips.

python research/raga_paper/cache_theory.py MANIFEST CACHE_DIR
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from shrota import raga_joint as rj
from shrota.raga_model import resample
from shrota.tonic import cents_distance
from theory import RAGAS, THAAT, pcs

LABELS = sorted(RAGAS)
RULES = ("phrase_rate", "phrase_coverage", "up_fit", "down_fit", "outside_scale", "unused_notes", "outside_thaat")
CLIP = 3000


def unit(x):
    return x/max(np.linalg.norm(x), 1e-9)


def hits(sequence, phrase):
    n = len(phrase)
    if len(sequence) < n:
        return 0
    windows = np.lib.stride_tricks.sliding_window_view(sequence, n)
    return int((windows == phrase).all(1).sum())


def describe(hz):
    """Rule scores (12 Sa, raga, rule) and ornament features (12 Sa, dim) for one contour."""
    voiced = hz > 0
    midi = np.zeros(len(hz))
    midi[voiced] = 69+12*np.log2(hz[voiced]/440)
    tuning = float(np.angle(np.mean(np.exp(2j*np.pi*midi[voiced])))/(2*np.pi))
    pitch = midi-tuning
    notes = rj._notes(pitch, voiced)
    pc, length = notes[:, 0] % 12, notes[:, 2]-notes[:, 1]
    # Notes of at least 0.1 s, with repeats merged and a break (-1) at pauses over 0.5 s.
    main = np.flatnonzero(length >= 5)
    sequence, steps = [], []
    for j, i in enumerate(main):
        if j and notes[i, 1]-notes[main[j-1], 2] > 25:
            sequence.append(-1)
        if not sequence or sequence[-1] != pc[i]:
            if sequence and sequence[-1] >= 0:
                steps.append((sequence[-1], pc[i], np.sign(notes[i, 0]-notes[main[j-1], 0])))
            sequence.append(pc[i])
    sequence, steps = np.array(sequence, int), np.array(steps, int).reshape(-1, 3)
    share = np.bincount(pc, weights=length, minlength=12)/max(length.sum(), 1)
    rules = np.zeros((12, len(LABELS), len(RULES)))
    for k in range(12):
        relative = np.where(sequence < 0, -1, (sequence-k) % 12)
        target, up = (steps[:, 1]-k) % 12, steps[:, 2] > 0
        duration = np.roll(share, -k)
        for r, name in enumerate(LABELS):
            scale, rise, fall, thaat, _, phrases = RAGAS[name]
            found = np.array([hits(relative, pcs(p)) for p in phrases.split()])
            inside = np.isin(np.arange(12), pcs(scale))
            rules[k, r] = (np.sqrt(found/max(len(sequence), 1)).mean(), (found > 0).mean(),
                           np.isin(target[up], pcs(rise)).mean() if up.any() else 0,
                           np.isin(target[~up], pcs(fall)).mean() if (~up).any() else 0,
                           duration[~inside].sum(), (duration[inside] < .01).mean(),
                           duration[~np.isin(np.arange(12), pcs(THAAT[thaat]))].sum())
    # Ornaments: 0.3 s local movement and intonation by nearest swara.
    n = 15
    pad = np.pad(np.where(voiced, pitch, np.nan), n//2, constant_values=np.nan)
    w = np.lib.stride_tricks.sliding_window_view(pad, n)
    full = ~np.isnan(w).any(1)
    mean, spread = w[full].mean(1), w[full].std(1)
    near = np.rint(mean).astype(int)
    treatment = np.zeros((12, 3))
    np.add.at(treatment, (near % 12, np.digitize(spread, (.15, .5))), 1)
    steady = spread < .15
    intonation = np.zeros((12, 5))
    np.add.at(intonation, (near[steady] % 12, np.clip(((mean-near)[steady]+.5)*5, 0, 4).astype(int)), 1)
    glide, touch = np.zeros((12, 12)), np.zeros((12, 12))
    held = np.flatnonzero(length >= rj.HELD_FRAMES)
    for a, b in zip(held[:-1], held[1:]):
        gap = notes[b, 1]-notes[a, 2]
        if 5 <= gap <= 50 and pc[a] != pc[b] and voiced[notes[a, 2]:notes[b, 1]].all():
            glide[pc[a], pc[b]] += 1
    for b in held:
        if b and length[b-1] < 5 and notes[b, 1]-notes[b-1, 2] <= 3:
            touch[pc[b-1], pc[b]] += 1
    ornaments = []
    for k in range(12):
        ornaments.append(np.concatenate([
            unit(np.sqrt(np.roll(treatment, -k, 0)/max(treatment.sum(), 1)).ravel()),
            unit(np.sqrt(np.roll(intonation, -k, 0)/max(intonation.sum(), 1)).ravel()),
            unit(np.sqrt(np.roll(glide, (-k, -k), (0, 1))).ravel()), unit(np.sqrt(np.roll(touch, (-k, -k), (0, 1))).ravel())]))
    return rules, np.array(ornaments)


def one(job):
    root, r = job
    with np.load(Path(root)/r["file"], allow_pickle=False) as z:
        grid = resample(z["times"], z["hz"].astype(float))
    cuts = [len(grid)*i//3 for i in range(4)]
    parts = [grid]+[grid[a:b] for a, b in zip(cuts, cuts[1:])]
    if len(grid) > 1.2*CLIP:
        parts += [grid[a:a+CLIP] for a in (np.array([.25, .5, .75])*(len(grid)-CLIP)).astype(int)]
    out = []
    for part, hz in enumerate(parts):
        f = rj.features(hz)
        if f is not None:
            rules, ornaments = describe(hz)
            sa = int(np.argmin([cents_distance(v, r["sa_hz"]) for v in f[2]]))
            out.append((part, sa, f[0].astype(np.float32), f[1].astype(np.float32), rules.astype(np.float32), ornaments.astype(np.float32)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    manifest, cache = args.manifest, args.cache
    recordings = json.loads(manifest.read_text())["recordings"]
    cache.mkdir(parents=True)
    meta, blocks = [], [[], [], [], []]
    with Pool(4) as pool:
        for i, parts in enumerate(pool.imap(one, [(manifest.parent, r) for r in recordings])):
            for part, sa, *arrays in parts:
                meta.append((i, part, sa))
                for block, a in zip(blocks, arrays):
                    block.append(a)
    np.save(cache/"meta.npy", np.array(meta))
    for name, block in zip(("x", "t", "rules", "ornaments"), blocks):
        np.save(cache/f"{name}.npy", np.stack(block))
    (cache/"rows.json").write_text(json.dumps([{k: r[k] for k in ("id", "raga", "artist", "split")} for r in recordings]))
    print(len(recordings), "recordings", len(meta), "examples")


if __name__ == "__main__":
    main()
