"""V18: Saraga pitch-derived matra/cycle ranking and exploratory sam phase.

No audio onset labels are available locally. Train and infer using the SAME
pitch-event proxy. Annotation-only tempo priors do not become drum models.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from . import saraga
from .corpus_manager import identity, DEFAULT_ALIASES, pitch_fingerprint
from .phrase_pipeline import uniform, match_points
from .rhythm import CYCLES

VERSION=1
HOP=.02
COUNTS=(6,7,8,10,12,14,16)
BPMS=np.arange(10.,301.)
BINS=128
DIM=18
LIMITATION=("Pitch-event proxy trained on Saraga annotated metrical intervals, not drum audio. "
            "Matra/cycle count hypotheses are not theka, named taal or confirmed sam. "
            "No cross-domain calibration; unmetered sections and soundtrack rhythm remain unresolved.")


def events(times,hz):
    clock,p=uniform(times,hz,150.)
    v=np.isfinite(p);notes=np.where(v,p,0)
    changes=np.abs(np.diff(notes,prepend=notes[0]))
    onset=v & np.r_[True,~v[:-1]]
    adjacent=v & np.r_[False,v[:-1]]
    movement=np.where(adjacent,np.minimum(changes,2)/2,0.)
    x=np.maximum(onset.astype(float),movement)
    x=np.convolve(x,[.1,.2,.4,.2,.1],mode="same")
    return clock,x


def autocorrelation(x):
    x=np.asarray(x,dtype=float)
    if len(x)<500 or np.std(x)<1e-6:return None
    z=x-x.mean();size=1<<(2*len(z)-1).bit_length()
    ac=np.fft.irfft(abs(np.fft.rfft(z,size))**2)[:len(z)//3+1]
    return ac/max(float(ac[0]),1e-12)


def candidates(x):
    ac=autocorrelation(x)
    if ac is None:return None
    bpm=np.repeat(BPMS,len(COUNTS));count=np.tile(COUNTS,len(BPMS))
    beat=60/bpm/HOP;cycle=beat*count
    def sample(lag):return np.interp(lag,np.arange(len(ac)),ac,right=0.)
    f=np.column_stack([sample(beat),sample(beat/2),sample(2*beat),sample(3*beat),
                       sample(cycle),sample(cycle/2),sample(2*cycle),
                       np.log(bpm/100),np.log(count/12),np.minimum(1,len(x)/(3*cycle)),
                       sample(beat)*sample(cycle),
                       np.eye(len(COUNTS))[np.tile(np.arange(len(COUNTS)),len(BPMS))]])
    assert f.shape[1]==DIM
    return bpm,count,f


def phase_profile(clock,x,period,bins=BINS):
    if period<=0 or len(clock)<2 or clock[-1]-clock[0]<2*period or x.sum()<1e-6:return None
    i=np.floor(((clock-clock[0])%period)/period*bins).astype(int).clip(0,bins-1)
    a=np.bincount(i,weights=x,minlength=bins);n=np.bincount(i,minlength=bins)
    p=a/np.maximum(n,1)
    # Circular smoothing helps with annotation drift.
    p=sum(np.roll(p,k)*w for k,w in ((-2,.1),(-1,.2),(0,.4),(1,.2),(2,.1)))
    return p/(p.mean()+1e-9)


def phase_reference(clock,x,sams):
    profiles=[]
    for a,b in zip(sams,sams[1:]):
        if not (clock[0]<=a<b<=clock[-1]) or b-a<.5:continue
        i,j=np.searchsorted(clock,[a,b]);t=clock[i:j];y=x[i:j]
        if len(y)<20 or y.sum()<.01:continue
        bins=np.floor((t-a)/(b-a)*BINS).astype(int).clip(0,BINS-1)
        p=np.bincount(bins,weights=y,minlength=BINS)/np.maximum(1,np.bincount(bins,minlength=BINS))
        p=sum(np.roll(p,k)*w for k,w in ((-2,.1),(-1,.2),(0,.4),(1,.2),(2,.1)))
        profiles.append(p/(p.mean()+1e-9))
    return np.mean(profiles,axis=0) if profiles else None


def phase_predict(clock,x,period,template):
    if not .5<=period<=120:return None
    profile=phase_profile(clock,x,period)
    if profile is None:return None
    p=profile-profile.mean();q=np.asarray(template)-np.mean(template)
    denom=np.linalg.norm(p)*np.linalg.norm(q)
    if denom<1e-6:return None
    scores=np.array([np.dot(p,np.roll(q,k))/denom for k in range(BINS)])
    best=int(scores.argmax())
    if scores[best]<.15:return None
    base=float(clock[0]+period*best/BINS)
    positions=np.arange(base,clock[-1]+1e-9,period)
    return dict(arbitrary_phase_origin_s=round(base,3),cycle_period_s=round(period,4),
                phase_similarity=round(float(scores[best]),4),candidate_times_s=np.round(positions,3).tolist(),
                confirmed=False,interpretation="pitch_event_phase_hypothesis_not_verified_sam")


def collect(manifest):
    path=Path(manifest).resolve();data=json.loads(path.read_text())
    if data.get("source")!=saraga.SOURCE or data.get("license")!=saraga.LICENSE or not data.get("complete"):
        raise ValueError("Expected complete native Saraga manifest")
    rows=[];excluded=Counter();ids=set();fps=set();artist_ids={}
    for r in data["recordings"]:
        tempo=r.get("annotations",{}).get("tempo",[])
        if not tempo:continue
        artist=identity(r.get("artist",""),DEFAULT_ALIASES)
        if not artist:raise ValueError("Missing artist")
        if r.get("artist_mbid") and artist_ids.setdefault(r["artist_mbid"],artist)!=artist:raise ValueError("Artist identity needs review")
        p=(path.parent/r["file"]).resolve()
        if not p.is_relative_to(path.parent):raise ValueError("Feature path escapes corpus")
        with np.load(p,allow_pickle=False) as z:t,h=z["times"],z["hz"]
        fp=pitch_fingerprint(t,h)
        if fp!=r.get("normalized_pitch_sha256") or fp in fps or r["id"] in ids:raise ValueError("Duplicate or invalid feature hash")
        fps.add(fp);ids.add(r["id"])
        clock,x=events(t,h);sams=np.array(r.get("annotations",{}).get("sama",[]))
        for s in tempo:
            bpm=s["matras_per_minute"];count=s["matras_per_cycle"]
            if bpm is None:
                excluded["nonmetrical_or_unspecified"]+=1;continue
            a,b=s["start_s"],s["end_s"]
            if not (clock[0]-.03<=a<b<=clock[-1]+.03) or not 10<=bpm<=300 or count not in COUNTS:
                excluded["invalid_clock_or_label"]+=1;continue
            # One central window per interval; no train/test overlap by artist.
            duration=min(240.,b-a);mid=(a+b)/2
            i,j=np.searchsorted(clock,[mid-duration/2,mid+duration/2])
            tc,y=clock[i:j],x[i:j];cand=candidates(y)
            if cand is None:excluded["insufficient_pitch_events"]+=1;continue
            bp,co,f=cand
            target=(abs(bp/bpm-1)<=.08)&(co==count)
            if not target.any():excluded["outside_candidate_grid"]+=1;continue
            ref=sams[(sams>=tc[0])&(sams<=tc[-1])]
            if len(ref)>=3:
                # Phase benchmark only uses reliably spaced local sam annotations.
                intervals=np.diff(ref);med=np.median(intervals)
                if med<=0 or np.max(abs(intervals/med-1))>.20:ref=np.array([])
            rows.append(dict(artist=artist,id=r["id"],bpm=float(bpm),count=int(count),clock=tc,x=y,
                             features=f,target=target,ref=ref,phase=phase_reference(tc,y,ref)))
    if len({r["artist"] for r in rows})<3:raise ValueError("Too few artists for grouped evaluation")
    return rows,excluded


def fit(rows):
    # Fit balanced ridge from sufficient statistics; every artist has equal weight.
    artists=defaultdict(list)
    for r in rows:artists[r["artist"]].append(r)
    gram=np.zeros((DIM+1,DIM+1));rhs=np.zeros(DIM+1);templates=[];counts=Counter()
    prior=np.zeros(len(BPMS)*len(COUNTS));bp=np.repeat(BPMS,len(COUNTS));co=np.tile(COUNTS,len(BPMS))
    for group in artists.values():
        phase=[]
        for r in group:
            z=np.c_[np.ones(len(r["features"])),r["features"]];pos=r["target"]
            w=np.where(pos,.5/max(1,pos.sum()),.5/max(1,(~pos).sum()))/len(group)/len(artists)
            gram+=np.einsum("ni,nj,n->ij",z,z,w);rhs+=np.einsum("ni,n->i",z,w*np.where(pos,1.,-1.))
            counts[r["count"]]+=1
            prior+=np.exp(-.5*(np.log(bp/r["bpm"])/.13)**2)*(co==r["count"])/len(group)/len(artists)
            if r["phase"] is not None:phase.append(r["phase"])
        if phase:templates.append(np.mean(phase,axis=0))
    penalty=np.eye(DIM+1)*.03;penalty[0,0]=0
    weights=np.linalg.solve(gram+penalty,rhs)
    return dict(weights=weights.tolist(),phase_template=np.mean(templates,axis=0).tolist() if templates else [1.]*BINS,
                phase_training_artists=len(templates),baseline_count=counts.most_common(1)[0][0],
                tempo_count_prior=(prior/max(prior.max(),1e-12)).tolist())


def rank(f,model,method="hybrid"):
    weights=np.asarray(model["weights"]);scores=weights[0]+np.einsum("ni,i->n",f,weights[1:])
    prior=np.asarray(model["tempo_count_prior"])
    if method=="prior":scores=prior
    elif method=="hybrid":scores=.55*f[:,0]+.25*f[:,4]+.10*f[:,2]+.30*prior+.15*scores
    bpm=np.repeat(BPMS,len(COUNTS));count=np.tile(COUNTS,len(BPMS))
    # Deduplicate nearby rates for a diverse list of hypotheses.
    out=[]
    for i in np.argsort(-scores,kind="stable"):
        b,c=float(bpm[i]),int(count[i])
        if any(c==r["matras_per_cycle"] and abs(b/r["matras_per_minute"]-1)<.08 for r in out):continue
        out.append(dict(matras_per_minute=b,matras_per_cycle=c,cycle_period_s=round(60*c/b,4),
                        score=round(float(scores[i]),6),compatible_taal_examples=CYCLES.get(c,[]),
                        named_taal_selected=None, laya_hypothesis="Vilambit" if b<60 else "Madhya" if b<120 else "Drut", laya_confirmed=False))
        if len(out)==5:break
    return out


def phase_counts(out,ref,pred):
    if len(ref)<3:return
    out["reference_sams"]+=len(ref);out["windows"]+=1
    if pred:
        times=pred["candidate_times_s"]
        out["proposals"]+=len(times);out["matched"]+=match_points(ref,times,.25);out["windows_with_proposals"]+=1


def evaluate(rows):
    base=Counter();learn=Counter();ridge=Counter();prior=Counter();phase_oracle=Counter();phase_joint=Counter();phase_baseline=Counter()
    for artist in sorted({r["artist"] for r in rows}):
        model=fit([r for r in rows if r["artist"]!=artist])
        for r in rows:
            if r["artist"]!=artist:continue
            f=r["features"];ranked=rank(f,model)
            idx=int(np.argmax(f[:,0]));b=float(BPMS[idx//len(COUNTS)]);c=model["baseline_count"]
            def count(out,b,c):
                out.update(windows=1,tempo_within_10pct=int(abs(b/r["bpm"]-1)<=.10),
                           count_correct=int(c==r["count"]),joint_correct=int(abs(b/r["bpm"]-1)<=.10 and c==r["count"]))
            count(base,b,c);first=ranked[0];count(learn,first["matras_per_minute"],first["matras_per_cycle"])
            for name,out in (("ridge",ridge),("prior",prior)):
                k=rank(f,model,name)[0];count(out,k["matras_per_minute"],k["matras_per_cycle"])
            learn["joint_top5"]+=int(any(abs(k["matras_per_minute"]/r["bpm"]-1)<=.1 and k["matras_per_cycle"]==r["count"] for k in ranked))
            if len(r["ref"])>=3:
                oracle=float(np.median(np.diff(r["ref"])))
                phase_counts(phase_baseline,r["ref"],dict(candidate_times_s=np.arange(r["clock"][0],r["clock"][-1]+1e-9,oracle).tolist()))
                phase_counts(phase_oracle,r["ref"],phase_predict(r["clock"],r["x"],oracle,model["phase_template"]))
                phase_counts(phase_joint,r["ref"],phase_predict(r["clock"],r["x"],first["cycle_period_s"],model["phase_template"]))
    return dict(baseline=base,learned_ridge_only=ridge,training_prior_only=prior,learned_hybrid=learn,oracle_period_phase_baseline=phase_baseline,oracle_period_phase=phase_oracle,end_to_end_phase=phase_joint)


def train(manifest,mp,bp):
    mp,bp=Path(mp),Path(bp)
    if mp.resolve()==bp.resolve() or mp.exists() or bp.exists():raise ValueError("Use distinct new output paths")
    rows,excluded=collect(manifest);report=evaluate(rows)
    model=dict(version=VERSION,source=saraga.SOURCE,license=saraga.LICENSE,research_only=True,
               manifest_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),**fit(rows),limitation=LIMITATION)
    report.update(windows=len(rows),recordings=len({r["id"] for r in rows}),artists=len({r["artist"] for r in rows}),
                  excluded=dict(excluded),cycle_counts=dict(Counter(r["count"] for r in rows)),limitation=LIMITATION)
    for p,o in ((mp,model),(bp,report)):
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open("x") as f:json.dump(o,f,indent=2,allow_nan=False)
    return report


def load(path):
    m=json.loads(Path(path).read_text())
    if m.get("version")!=VERSION or m.get("license")!=saraga.LICENSE or not m.get("research_only"):raise ValueError("Invalid rhythm research model")
    for k,n in (("weights",DIM+1),("phase_template",BINS),("tempo_count_prior",len(BPMS)*len(COUNTS))):
        x=np.asarray(m[k])
        if x.shape!=(n,) or not np.isfinite(x).all():raise ValueError("Invalid rhythm model weights")
    return m


def apply(report,path,route,*,parallel=False):
    result=dict(status="insufficient_evidence",confirmed=False,taal_confirmed=False,sam_confirmed=False,
                model=Path(path).name if path else None,model_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None,
                research_only=True,source="predominant_pitch_events",windows=[],limitation=LIMITATION)
    if route=="harmonic" and not parallel:result["status"]="not_preferred_for_harmonic_framework";return result
    if parallel:result["framework_gating"]="disabled_for_exploratory_parallel_evidence"
    c=report["melody"].get("contour")
    if not c or not path:return result
    model=load(path);h=np.asarray([v or 0. for v in c["hz"]]);t=c["first_s"]+np.arange(len(h))*c["hop_s"]
    clock,x=events(t,h)
    # 60-second local windows; no rhythm or laya confirmation from a pulse alone.
    for a in np.arange(clock[0],clock[-1],60.):
        b=min(a+60.,clock[-1]);i,j=np.searchsorted(clock,[a,b]);tc,y=clock[i:j],x[i:j];cand=candidates(y)
        if cand is None:continue
        ranked=rank(cand[2],model);top=ranked[0]
        result["windows"].append(dict(start_s=round(float(a),3),end_s=round(float(b),3),candidates=ranked,
                                      phase=phase_predict(tc,y,top["cycle_period_s"],model["phase_template"]),confirmed=False))
    if result["windows"]:result["status"]="exploratory_pitch_rhythm_hypotheses"
    result["interpretation_gate"]="unvalidated_research_only_no_taal_or_matras_selected"
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest");p.add_argument("--model",required=True);p.add_argument("--benchmark",required=True);p.add_argument("--allow-research-only",action="store_true");a=p.parse_args()
    if not a.allow_research_only:p.error("Saraga use requires --allow-research-only")
    try:print(json.dumps(train(a.manifest,a.model,a.benchmark),indent=2))
    except (OSError,ValueError,KeyError) as exc:p.error(str(exc))

if __name__=="__main__":main()
