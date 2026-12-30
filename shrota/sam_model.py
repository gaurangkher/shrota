"""V19.2/19.2a: local supervised sam detection and frozen event evaluation."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .percussion_v19 import BANDS, CLOCK, FIRST, discover_window
from .provenance import sha256_file
from .rhythm_corpus import LICENSE, SPLITS, local, read

TOLERANCES = (.07, .25)
THRESHOLDS = (.1, .2, .3, .4, .5, .6, .7, .8, .9)
DILATIONS = (1, 4, 16, 64, 256)
RADIUS = sum(DILATIONS)
MIN_GAP = 50  # 500 ms refractory period, not a musical cycle assertion
LIMITATION = ("Saraga development-only evaluation; sparse stable-cycle labels and "
              "limited performer groups. Scores are not calibrated probabilities or "
              "verification of sam in other recordings. No named taal inference.")


def corpus(paths, culture):
    """Verify provenance and group/audio isolation before selecting a cohort."""
    rows, fingerprints, seen = [], [], {}
    mbids = set()
    inventory = None
    for path in paths:
        root = Path(path).resolve()
        manifest = root / "manifest.json"
        d = read(manifest)
        if (d.get("version") != 1 or d.get("license") != LICENSE or
                d.get("research_only") is not True or d.get("complete", True) is not True or
                d.get("clock") != dict(first_s=FIRST, hop_s=CLOCK, bands_hz=[list(b) for b in BANDS]) or
                d.get("target_encoding") != dict(unknown=-1, negative=0, positive=1)):
            raise ValueError("Expected completed V19.1b research features at V19 clock")
        if not d.get("inventory_sha256") or (inventory and inventory != d["inventory_sha256"]):
            raise ValueError("All inputs must use the same group-split inventory")
        inventory = d["inventory_sha256"]
        fingerprints.append(sha256_file(manifest))
        for r in d["recordings"]:
            if r["mbid"] in mbids:
                raise ValueError("Duplicate recording across supplied manifests")
            mbids.add(r["mbid"])
            if r["split"] not in SPLITS or not r["group"]:
                raise ValueError("Invalid split/group")
            for key in ("group:" + r["group"], "audio:" + r["recording_sha256"]):
                if key in seen and seen[key] != r["split"]:
                    raise ValueError("Group or audio split leakage")
                seen[key] = r["split"]
            if r["culture"] == culture:
                rows.append(dict(r, root=root))
    if len({r["source"] for r in rows}) != 1 or {r["split"] for r in rows} != set(SPLITS):
        raise ValueError("Select one culture/source cohort with all three splits")
    return sorted(rows, key=lambda r: r["mbid"]), sorted(fingerprints)


def arrays(row):
    p = local(row["root"], row["feature_file"])
    if sha256_file(p) != row["feature_sha256"]:
        raise ValueError("Feature checksum mismatch")
    with np.load(p, allow_pickle=False) as z:
        x, y, t, ref = (z[k] for k in ("onset_flux", "sam_target", "time_s", "sam_reference_s"))
    n = row["frames"]
    if (x.shape != (n, 6) or y.shape != (n,) or t.shape != (n,) or
            ref.shape != (row["reference_sam_count"],) or
            not np.isfinite(x).all() or np.any(x < 0) or not np.isin(y, [-1, 0, 1]).all() or
            not np.allclose(t, FIRST + np.arange(n)*CLOCK, rtol=0, atol=1e-6) or
            not np.isfinite(ref).all() or np.any(np.diff(ref) <= 0) or
            [(y == v).sum() for v in (1, 0, -1)] != [row[k] for k in ("positive", "negative", "unknown")]):
        raise ValueError("Invalid feature data or target counts")
    positive = t[y == 1]
    if len(positive) != len(ref) or not np.allclose(positive, ref, rtol=0, atol=CLOCK+1e-8):
        raise ValueError("Reference events do not align with positive frames")
    return x.astype(np.float32), y, t, ref


def normalize(x):
    scale = np.maximum(np.percentile(x, 98, axis=0), .05*x.max(axis=0))
    return np.log1p(np.clip(x/np.maximum(scale, 1e-8), 0, 8)).astype(np.float32)


def network():
    """Small noncausal dilated residual temporal CNN; optional PyTorch."""
    import torch
    from torch import nn

    class SamNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Conv1d(6, 12, 1)
            self.blocks = nn.ModuleList(nn.Conv1d(12, 12, 3, padding=d, dilation=d) for d in DILATIONS)
            self.output = nn.Conv1d(12, 1, 1)

        def forward(self, x):
            x = self.input(x)
            for block in self.blocks:
                x = x + torch.relu(block(x))
            return self.output(x).squeeze(1)

    return SamNet()


def patch(x, start, count):
    a, b = start - RADIUS, start + count + RADIUS
    return np.pad(x[max(0, a):min(len(x), b)], ((max(0, -a), max(0, b-len(x))), (0, 0)))


def predict(model, x, device="cpu", chunk=8192):
    import torch
    scores = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(x), chunk):
            n = min(chunk, len(x)-start)
            v = torch.from_numpy(patch(x, start, n).T.copy())[None].to(device)
            scores.append(torch.sigmoid(model(v)[0, RADIUS:RADIUS+n]).cpu().numpy())
    return np.concatenate(scores)


def peaks(scores, threshold):
    """Label-blind local maxima with score-ordered refractory suppression."""
    if not len(scores):
        return np.empty(0, dtype=int)
    left = np.r_[-np.inf, scores[:-1]]
    right = np.r_[scores[1:], -np.inf]
    candidates = np.flatnonzero((scores >= threshold) & (scores > left) & (scores >= right))
    blocked = np.zeros(len(scores), dtype=bool)
    result = []
    for i in candidates[np.argsort(-scores[candidates], kind="stable")]:
        if not blocked[i]:
            result.append(i)
            blocked[max(0, i-MIN_GAP+1):i+MIN_GAP] = True
    return np.array(sorted(result), dtype=int)


def evaluation_mask(y, t, ref):
    # Stable negatives and reference collars are scored; remaining unknown
    # regions are excluded, not counted as true negatives or false positives.
    mask = y >= 0
    for a, b in zip(np.searchsorted(t, ref-max(TOLERANCES)),
                    np.searchsorted(t, ref+max(TOLERANCES), side="right")):
        mask[a:b] = True
    return mask


def event_counts(predicted, reference, tolerance):
    """Maximum-cardinality chronological one-to-one matching within tolerance."""
    a, b = np.sort(predicted), np.sort(reference)
    i = j = tp = 0
    while i < len(a) and j < len(b):
        if a[i] < b[j]-tolerance-1e-9:
            i += 1
        elif a[i] > b[j]+tolerance+1e-9:
            j += 1
        else:
            tp += 1
            i += 1
            j += 1
    return np.array([tp, len(a)-tp, len(b)-tp], dtype=int)


def metrics(count):
    tp, fp, fn = map(int, count)
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/max(1,tp+fp),
                recall=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn))


def evaluate_indices(indices, y, t, ref):
    mask = evaluation_mask(y, t, ref)
    valid = indices[mask[indices]]
    return dict(counts=[event_counts(t[valid], ref, tol) for tol in TOLERANCES],
                ignored=int(len(indices)-len(valid)), predictions=len(indices),
                scored_frames=int(mask.sum()), frames=len(t))


def accent_scores(x):
    # Unsupervised, normalized per-record acoustic accent comparator.
    a = normalize(x).mean(axis=1)
    return a/max(float(a.max()), 1e-8)


def recurrence_indices(x):
    """V19 acoustic cycle proxy: strongest folded accent, not verified sam."""
    result = []
    for start in range(0, len(x), 4500):
        segment = x[start:start+4500]
        _, cycles, _ = discover_window(segment)
        if not cycles:
            continue
        c = cycles[0]
        profile = c["accent_profile"]
        period = c["period_s"]/CLOCK
        offset = profile["grid_offset_s"]/CLOCK + np.argmax(profile["relative_accent_profile"])*period/c["pulse_count_hypothesis"]
        local_indices = np.rint(np.arange(offset % period, len(segment), period)).astype(int)
        result.extend(start+local_indices[local_indices < len(segment)])
    return np.asarray(sorted(set(i for i in result if i < len(x))), dtype=int)


def aggregate(records):
    return dict(by_tolerance_ms={str(round(tol*1000)): {
        "micro": metrics(sum((r["counts"][i] for r in records), np.zeros(3, dtype=int))),
        "macro_recording_f1": float(np.mean([metrics(r["counts"][i])["f1"] for r in records]))
    } for i, tol in enumerate(TOLERANCES)},
        ignored_predictions=sum(r["ignored"] for r in records),
        total_predictions=sum(r["predictions"] for r in records),
        scored_frames=sum(r["scored_frames"] for r in records),
        total_frames=sum(r["frames"] for r in records))


def calibrate(model, rows, device):
    results = {k: {t: [] for t in THRESHOLDS} for k in ("learned", "accent")}
    for row in rows:
        x, y, t, ref = arrays(row)
        for method, scores in (("learned", predict(model, normalize(x), device)), ("accent", accent_scores(x))):
            for threshold in THRESHOLDS:
                results[method][threshold].append(evaluate_indices(peaks(scores, threshold), y, t, ref))
    report = {}
    for method, values in results.items():
        grid = {str(th): aggregate(rec) for th, rec in values.items()}
        best = max(THRESHOLDS, key=lambda th: (grid[str(th)]["by_tolerance_ms"]["70"]["micro"]["f1"], th))
        report[method] = dict(threshold=best, metrics=grid[str(best)], grid=grid)
    return report


def setup(seed, threads):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    return torch


def train(paths, culture, output, *, epochs=5, steps=100, batch=4, seed=19, threads=4):
    if min(epochs, steps, batch, threads) < 1:
        raise ValueError("Positive epochs, steps, batch and threads required")
    rows, fingerprints = corpus(paths, culture)
    output = Path(output)
    if output.exists():
        raise ValueError("Output already exists")
    torch = setup(seed, threads)
    rng = np.random.default_rng(seed)
    # Training only: normalize and retain examples, sample positive-centered
    # and negative-centered chunks uniformly by recording to limit long-song bias.
    data = []
    for r in rows:
        if r["split"] == "train":
            x, y, _, _ = arrays(r)
            data.append((normalize(x), y, np.flatnonzero(y == 1), np.flatnonzero(y == 0)))
    if not data or any(not len(p) or not len(n) for _, _, p, n in data):
        raise ValueError("Training recordings require positives and known negatives")
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    history = []
    core = 256
    for epoch in range(epochs):
        model.train()
        losses = []
        for _ in range(steps):
            xs, ys = [], []
            for k in range(batch):
                x, y, p, n = data[rng.integers(len(data))]
                center = rng.choice(p if k % 2 == 0 else n)
                start = max(0, min(len(x)-core, int(center)-int(rng.integers(core))))
                target = y[start:start+core]
                xs.append(patch(x, start, core).T)
                ys.append(np.pad(target, (0, core-len(target)), constant_values=-1))
            logits = model(torch.from_numpy(np.stack(xs)))[:, RADIUS:RADIUS+core]
            target = torch.from_numpy(np.stack(ys))
            # Class-balanced BCE within the sampled batch; unknown frames do not
            # contribute. Scores are intentionally not posterior probabilities.
            pos, neg = logits[target == 1], logits[target == 0]
            loss = torch.nn.functional.softplus(-pos).mean() if len(pos) else logits.sum()*0
            if len(neg):
                loss = loss + torch.nn.functional.softplus(neg).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
        print(f"epoch {epoch+1}/{epochs}: balanced loss {history[-1]:.5f}", flush=True)
    validation = calibrate(model, [r for r in rows if r["split"] == "validation"], "cpu")
    output.mkdir(parents=True, exist_ok=False)
    weights = output/"weights.pt"
    torch.save(model.state_dict(), weights)
    report = dict(version=1, culture=culture, source=rows[0]["source"], license=LICENSE,
                  research_only=True, manifest_sha256=fingerprints, weights_sha256=sha256_file(weights),
                  architecture=dict(channels=12, dilations=DILATIONS, receptive_field_frames=2*RADIUS+1),
                  training=dict(epochs=epochs, steps=steps, batch=batch, seed=seed, threads=threads, loss=history),
                  split_counts=dict(Counter(r["split"] for r in rows)),
                  groups_by_split={s:len({r["group"] for r in rows if r["split"]==s}) for s in SPLITS},
                  validation=validation, limitation=LIMITATION)
    (output/"model.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


def evaluate(paths, model_dir, output, *, threads=4, recurrence=True):
    torch = setup(19, threads)
    model_dir, output = Path(model_dir), Path(output)
    if output.exists():
        raise ValueError("Evaluation already exists; use a new report path")
    m = read(model_dir/"model.json")
    if m.get("version") != 1 or m.get("research_only") is not True or m.get("license") != LICENSE:
        raise ValueError("Expected V19.2 local research model")
    rows, fingerprints = corpus(paths, m["culture"])
    weights = model_dir/"weights.pt"
    if fingerprints != m["manifest_sha256"] or sha256_file(weights) != m["weights_sha256"] or rows[0]["source"] != m["source"]:
        raise ValueError("Frozen corpus/model fingerprint mismatch")
    model = network()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    test = [r for r in rows if r["split"] == "development_test"]
    results = {"learned": [], "accent": []}
    if recurrence:
        results["v19_accent_grid_proxy"] = []
    for i, row in enumerate(test):
        x, y, t, ref = arrays(row)
        for method, scores in (("learned", predict(model, normalize(x))), ("accent", accent_scores(x))):
            results[method].append(evaluate_indices(peaks(scores, m["validation"][method]["threshold"]), y, t, ref))
        if recurrence:
            results["v19_accent_grid_proxy"].append(evaluate_indices(recurrence_indices(x), y, t, ref))
        print(f"evaluated recording {i+1}/{len(test)}", flush=True)
    report = dict(version="19.2a", split="development_test", culture=m["culture"], source=m["source"],
                  research_only=True, license=LICENSE, model_manifest_sha256=sha256_file(model_dir/"model.json"),
                  manifest_sha256=fingerprints, recordings=len(test), groups=len({r["group"] for r in test}),
                  thresholds={k:m["validation"][k]["threshold"] for k in ("learned","accent")},
                  methods={k:aggregate(v) for k,v in results.items()}, limitation=LIMITATION)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for cmd in ("train", "evaluate"):
        q = sub.add_parser(cmd)
        q.add_argument("corpus", nargs="+", type=Path, help="V19.1b prepared directories")
        q.add_argument("-o", "--output", required=True, type=Path)
        q.add_argument("--allow-research-only", action="store_true")
        q.add_argument("--threads", type=int, default=4)
        if cmd == "train":
            q.add_argument("--culture", choices=["hindustani", "carnatic"], required=True)
            q.add_argument("--epochs", type=int, default=5)
            q.add_argument("--steps", type=int, default=100)
            q.add_argument("--batch", type=int, default=4)
            q.add_argument("--seed", type=int, default=19)
        else:
            q.add_argument("--model", required=True, type=Path)
            q.add_argument("--skip-recurrence", action="store_true", help="Quick smoke test only")
    a = p.parse_args()
    if not a.allow_research_only:
        p.error("Explicit authorization for local noncommercial research is required")
    try:
        if a.command == "train":
            d = train(a.corpus, a.culture, a.output, epochs=a.epochs, steps=a.steps,
                      batch=a.batch, seed=a.seed, threads=a.threads)
            print(json.dumps({k: d[k] for k in ("culture", "source", "split_counts", "training")}, indent=2))
        else:
            d = evaluate(a.corpus, a.model, a.output, threads=a.threads, recurrence=not a.skip_recurrence)
            print(json.dumps(d["methods"], indent=2))
    except (ValueError, OSError, KeyError, ImportError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
