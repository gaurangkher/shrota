"""V19.2b: validation-selected cycle-constrained decoding of frozen sam scores."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import sam_model as sam
from .provenance import sha256_file

# Fixed in advance; no annotated tempo or cycle lengths at inference.
WINDOW = 4500
HOP = 2250
LAGS = np.arange(80, 2001)
GRID = [(threshold, strength, width) for threshold in (.3, .5, .7)
        for strength in (0., .25) for width in (.08, .15)]


def period_prior(rows):
    """Use only gaps with known intervening supervision in training."""
    gaps = []
    for r in rows:
        if r["split"] != "train":
            continue
        _, y, _, _ = sam.arrays(r)
        p = np.flatnonzero(y == 1)
        gaps.extend(b-a for a,b in zip(p,p[1:]) if 80 <= b-a <= 2000
                    and np.mean(y[a:b] >= 0) >= .7)
    if not gaps:
        raise ValueError("No stable training intervals for period prior")
    hist, _ = np.histogram(np.log(gaps), bins=np.linspace(np.log(80),np.log(2001),25))
    hist = np.convolve(hist.astype(float)+1, [.25,.5,.25], mode="same")
    prior = np.interp(np.log(LAGS), (np.linspace(np.log(80),np.log(2001),25)[:-1]+
                                     np.linspace(np.log(80),np.log(2001),25)[1:])/2, hist)
    return prior/prior.max(), len(gaps)


def window_evidence(scores):
    """Compute label-blind peak autocorrelation and candidate recurrence periods."""
    p = sam.peaks(scores, .1)
    if len(p) < 4:
        return None
    impulse = np.zeros(len(scores))
    impulse[p] = scores[p]
    # Smooth by 30 ms for locally varying tempo.
    impulse = np.convolve(impulse, np.ones(7)/7, mode="same")
    centered = impulse-impulse.mean()
    fft = np.fft.rfft(centered, 1 << (2*len(scores)-1).bit_length())
    ac = np.fft.irfft(abs(fft)**2)
    maxlag = min(int(len(scores)/3), int(LAGS[-1]))
    if maxlag < LAGS[0]+2 or ac[0] <= 1e-12:
        return None
    ac = ac[:maxlag+1]/ac[0]
    eligible = LAGS[LAGS < maxlag]
    candidates = eligible[(ac[eligible]>=ac[eligible-1]) & (ac[eligible]>ac[eligible+1]) & (ac[eligible] >= .06)]
    if not len(candidates):
        return None
    return p, candidates, ac


def window_decode(scores, evidence, prior, threshold, strength, width):
    if evidence is None:
        return np.empty(0, dtype=int)
    p, candidates, ac = evidence
    rank = ac[candidates] * (1 + strength*prior[candidates-LAGS[0]])
    lag = int(candidates[np.argmax(rank)])
    p = p[scores[p] >= threshold]
    if len(p) < 3:
        return np.empty(0, dtype=int)
    # Weighted circular phase folding; select observed peaks only. No fill-in
    # for absent attacks, and no reference timing used for phase selection.
    folded = np.bincount(p % lag, weights=scores[p], minlength=lag)
    radius = min(35, max(7, round(width*lag)))
    smooth = sum(np.roll(folded, i) for i in range(-radius, radius+1))
    phase = int(smooth.argmax())
    chosen = []
    for center in range(phase-lag, len(scores)+radius, lag):
        nearby = p[np.abs(p-center)<=radius]
        if len(nearby):
            chosen.append(int(nearby[np.argmax(scores[nearby])]))
    if len(chosen) < 3:
        return np.empty(0, dtype=int)
    # Require at least one consistent adjacent cycle, not merely a loud peak.
    return np.asarray([v for i,v in enumerate(chosen)
                       if any(abs(abs(v-chosen[j])-lag)<=2*radius
                              for j in (i-1,i+1) if 0<=j<len(chosen))], dtype=int)


def prepare_windows(scores):
    windows = []
    for start in range(0,len(scores),HOP):
        s = scores[start:start+WINDOW]
        if len(s)<800:
            break
        windows.append((start,s,window_evidence(s)))
        if start+WINDOW>=len(scores):
            break
    return windows


def decode(scores, windows, prior, config):
    result=[]
    for i,(start,s,evidence) in enumerate(windows):
        # Central ownership avoids duplicate predictions in overlapping windows.
        lo = 0 if i==0 else HOP//2
        hi = len(s) if i==len(windows)-1 else HOP+HOP//2
        indices = window_decode(s,evidence,prior,*config)
        result.extend(start+indices[(indices>=lo)&(indices<hi)])
    # Across window boundaries retain stronger peak within original refractory.
    indices = np.asarray(sorted(set(result)),dtype=int)
    if not len(indices):
        return indices
    keep=[]
    for i in indices[np.argsort(-scores[indices],kind="stable")]:
        if all(abs(i-j)>=sam.MIN_GAP for j in keep):
            keep.append(i)
    return np.asarray(sorted(keep),dtype=int)


def load(paths, model_dir, threads):
    model_dir=Path(model_dir)
    torch=sam.setup(19,threads)
    m=sam.read(model_dir/"model.json")
    if m.get("version")!=1 or m.get("research_only") is not True or m.get("license")!=sam.LICENSE:
        raise ValueError("Expected V19.2 research model")
    rows,fingerprints=sam.corpus(paths,m["culture"])
    weights=model_dir/"weights.pt"
    if fingerprints!=m["manifest_sha256"] or rows[0]["source"]!=m["source"] or sha256_file(weights)!=m["weights_sha256"]:
        raise ValueError("Frozen model or corpus mismatch")
    model=sam.network()
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    return model,m,rows,fingerprints


def run(paths,model_dir,output,threads=4):
    output=Path(output)
    if output.exists():
        raise ValueError("Output already exists")
    model,m,rows,fingerprints=load(paths,model_dir,threads)
    prior,n=period_prior(rows)
    base_threshold=m["validation"]["learned"]["threshold"]
    val={config:[] for config in GRID}
    val_base=[]
    for row in rows:
        if row["split"]!="validation":
            continue
        x,y,t,ref=sam.arrays(row)
        scores=sam.predict(model,sam.normalize(x))
        windows=prepare_windows(scores)
        val_base.append(sam.evaluate_indices(sam.peaks(scores,base_threshold),y,t,ref))
        for config in GRID:
            val[config].append(sam.evaluate_indices(decode(scores,windows,prior,config),y,t,ref))
    grid=[dict(config=list(c),metrics=sam.aggregate(val[c])) for c in GRID]
    best=max(grid,key=lambda r:r["metrics"]["by_tolerance_ms"]["70"]["micro"]["f1"])
    config=tuple(best["config"])
    base_val=sam.aggregate(val_base)
    selected=("cycle" if best["metrics"]["by_tolerance_ms"]["70"]["micro"]["f1"] >
              base_val["by_tolerance_ms"]["70"]["micro"]["f1"] else "unconstrained")
    test={"cycle":[],"unconstrained":[]}
    for row in rows:
        if row["split"]!="development_test":
            continue
        x,y,t,ref=sam.arrays(row)
        scores=sam.predict(model,sam.normalize(x))
        test["cycle"].append(sam.evaluate_indices(decode(scores,prepare_windows(scores),prior,config),y,t,ref))
        test["unconstrained"].append(sam.evaluate_indices(sam.peaks(scores,base_threshold),y,t,ref))
    report=dict(version="19.2b",culture=m["culture"],source=m["source"],research_only=True,
                license=sam.LICENSE,manifest_sha256=fingerprints,
                model_manifest_sha256=sha256_file(Path(model_dir)/"model.json"),
                training_prior_intervals=n,validation_grid=grid,validation_unconstrained=base_val,
                selected_config=best["config"],validation_selected_method=selected,
                methods={k:sam.aggregate(v) for k,v in test.items()},
                limitation=sam.LIMITATION+" Previously inspected development-test; no new blind comparison.")
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus",nargs="+",type=Path)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("-o","--output",required=True,type=Path)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--allow-research-only",action="store_true")
    a=p.parse_args()
    if not a.allow_research_only:
        p.error("Explicit local research authorization required")
    try:
        r=run(a.corpus,a.model,a.output,a.threads)
        print(json.dumps({k:r[k] for k in ("culture","selected_config","validation_selected_method","methods")},indent=2))
    except (ValueError,OSError,KeyError,ImportError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
