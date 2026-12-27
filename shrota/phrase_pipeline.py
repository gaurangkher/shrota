"""V17.1–3: learned boundary proposals, open-vocabulary note decoding, raga context.

Research-only evaluation on locally available Saraga annotations. Sparse annotation
gaps are unknown, not negatives. No audio or individual training sequences in weights.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from . import saraga
from .corpus_manager import identity, DEFAULT_ALIASES, DEFAULT_RAGA_ALIASES, pitch_fingerprint
from .melody import NOTES
from .phrase_model import pattern_label

HOP = .02
GRID = .10
VERSION = 1
LIMITATION = ("Saraga annotations are sparse; unmatched boundary proposals are not verified false positives. "
              "Sa is derived/estimated, note labels are octave-folded, and raga labels are recording-level "
              "associations, not proof of characteristic pakad. No soundtrack-domain calibration. "
              "All candidates remain unconfirmed; existing raga and tonic judgments are unchanged.")
CONFIGS = [(d, gap, tol, bridge) for d in (.06,.12,.20,.30) for gap in (.06,.16) for tol in (.35,.50) for bridge in (False,True)]
BASELINE = (.06,.06,.50,False)
STABLE_BASELINE = (.20,.06,.50,False)


def uniform(times, hz, sa):
    """Nearest measured frames on a common clock, preserving unvoiced samples."""
    if not 50 <= float(sa) <= 1000:
        raise ValueError("Invalid Sa")
    times, hz = np.asarray(times), np.asarray(hz)
    if (times.ndim != 1 or hz.shape != times.shape or len(times)<2 or
        not np.isfinite(times).all() or not np.isfinite(hz).all() or
        (hz<0).any() or times[0]<0 or times[-1]>14400 or np.any(np.diff(times)<=0)):
        raise ValueError("Invalid contour")
    clock=np.arange(times[0],times[-1]+1e-8,HOP)
    right=np.clip(np.searchsorted(times,clock),0,len(times)-1)
    left=np.maximum(right-1,0)
    ix=np.where(abs(times[left]-clock)<=abs(times[right]-clock),left,right)
    valid=(abs(times[ix]-clock)<=.04)&(hz[ix]>0)
    pitch=np.full(len(clock),np.nan)
    pitch[valid]=12*np.log2(hz[ix[valid]]/sa)
    return clock,pitch


def boundary_features(clock, pitch):
    """Local voicedness, stability, pitch release/reset and motion at 100 ms."""
    idx=np.arange(0,len(clock),round(GRID/HOP))
    voiced=np.isfinite(pitch)
    p=np.where(voiced,pitch,0)
    adjacent=voiced & np.r_[False,voiced[:-1]]
    movement=np.where(adjacent,np.minimum(abs(np.diff(p,prepend=p[0])),12),0)
    stability=voiced & (abs(p-np.rint(p))<=.35)
    def mean(x,a,b):
        a=np.clip(a,0,len(p));b=np.clip(b,0,len(p))
        cs=np.r_[0,np.cumsum(x,dtype=float)]
        return (cs[b]-cs[a])/np.maximum(1,b-a)
    blocks=[]
    for width in (.16,.40,.80):
        w=round(width/HOP); a,b,c=idx-w,idx,idx+w
        vl,vr=mean(voiced,a,b),mean(voiced,b,c)
        ml,mr=mean(movement,a,b),mean(movement,b,c)
        sl,sr=mean(stability,a,b),mean(stability,b,c)
        pl,pr=mean(p,a,b)/np.maximum(vl,1e-6),mean(p,b,c)/np.maximum(vr,1e-6)
        reset=np.where((vl>.3)&(vr>.3),np.minimum(abs(pr-pl),12)/12,0)
        blocks.extend([vl,vr,vr-vl,ml,mr,sl,sr,reset])
    return clock[idx],np.column_stack(blocks)


def boundary_fit(records):
    """Balanced ridge discriminants; negatives only inside annotated phrases."""
    positives=[[],[]]; negatives=[]
    for r in records:
        grid,x=r["grid"],r["bx"]
        for a,b in r["intervals"]:
            for i,point in enumerate((a,b)):
                ix=np.clip(np.searchsorted(grid,point),0,len(grid)-1)
                if ix and abs(grid[ix-1]-point)<abs(grid[ix]-point):ix-=1
                positives[i].append(x[ix])
            lo,hi=np.searchsorted(grid,[a+.40,b-.40])
            if hi>lo:negatives.extend(x[lo:hi:2])
    if not negatives or any(not p for p in positives):
        raise ValueError("Insufficient annotated boundary examples")
    neg=np.asarray(negatives)
    models=[]
    for pos in positives:
        pos=np.asarray(pos)
        x=np.vstack([pos,neg])
        center=x.mean(axis=0); scale=np.maximum(x.std(axis=0),.05)
        z=np.c_[np.ones(len(x)),(x-center)/scale]
        y=np.r_[np.ones(len(pos)),-np.ones(len(neg))]
        w=np.r_[np.full(len(pos),.5/len(pos)),np.full(len(neg),.5/len(neg))]
        penalty=np.eye(z.shape[1])*.05;penalty[0,0]=0
        beta=np.linalg.solve(np.einsum("ni,nj,n->ij",z,z,w)+penalty,np.einsum("ni,n->i",z,w*y))
        if not np.isfinite(beta).all():raise ValueError("Non-finite boundary fit")
        models.append(dict(center=center.tolist(),scale=scale.tolist(),weights=beta.tolist()))
    # Match the train-only baseline proposal budget, not held-out recall.
    for i,m in enumerate(models):
        baseline_count=0; candidate_scores=[]; hybrid_scores=[]
        for r in records:
            grid,x=r["grid"],r["bx"]
            gap=x[:,2] if i==0 else -x[:,2]
            baseline_count+=len(peaks(grid,gap,.45))
            learned=boundary_score(x,m)
            candidate_scores.extend(score for _,score in peaks(grid,learned,-np.inf))
            hybrid_scores.extend(score for _,score in peaks(grid,.65*gap+.35*learned,-np.inf))
        for key,scores in (("threshold",candidate_scores),("hybrid_threshold",hybrid_scores)):
            scores.sort(reverse=True)
            m[key]=float(scores[min(baseline_count,len(scores))-1]) if baseline_count and scores else 1e6
    return models


def peaks(grid, score, threshold=0., spacing=.35):
    # Local maxima first, then deterministic non-maximum suppression.
    candidates=np.flatnonzero((score>=threshold)&(score>=np.r_[-np.inf,score[:-1]])&
                              (score>=np.r_[score[1:],-np.inf]))
    order=candidates[np.argsort(-score[candidates],kind="stable")]
    keep=[]; blocked=np.zeros(len(grid),dtype=bool)
    for i in order:
        if blocked[i]:continue
        keep.append(int(i))
        a,b=np.searchsorted(grid,[grid[i]-spacing,grid[i]+spacing])
        blocked[a:b]=True
    return [(float(grid[i]),float(score[i])) for i in sorted(keep)]


def pair_boundaries(starts, ends):
    intervals=[]; j=0; last=-1.
    for a,score in starts:
        if a<last:continue
        while j<len(ends) and ends[j][0]<a+.65:j+=1
        if j==len(ends):break
        b,es=ends[j]
        if b-a>20.:continue
        intervals.append((a,b));last=b;j+=1
    return intervals


def boundary_score(x,m):
    z=(x-np.asarray(m["center"]))/np.asarray(m["scale"])
    w=np.asarray(m["weights"])
    score=w[0]+np.einsum("ni,i->n",z,w[1:])
    if not np.isfinite(score).all():raise ValueError("Non-finite boundary score")
    return score


def boundary_predict(grid,x,model=None,*,mode="hybrid"):
    if model is None:
        # Voicedness change on the same grid is the pitch-gap baseline.
        start,end=x[:,2],-x[:,2]
        s,e=peaks(grid,start,.45),peaks(grid,end,.45)
    else:
        p=[]
        for i,m in enumerate(model):
            score=boundary_score(x,m)
            if mode=="hybrid":
                score=.65*(x[:,2] if i==0 else -x[:,2])+.35*score
                threshold=m["hybrid_threshold"]
            else:threshold=.25 if mode=="fixed" else m["threshold"]
            p.append(peaks(grid,score,threshold))
        s,e=p
    return s,e,pair_boundaries(s,e)


def match_points(truth,pred,tol=.25):
    # Maximal one-to-one chronological matching (both sorted).
    a=sorted(truth);b=sorted(pred);i=j=n=0
    while i<len(a) and j<len(b):
        if b[j]<a[i]-tol:j+=1
        elif b[j]>a[i]+tol:i+=1
        else:n+=1;i+=1;j+=1
    return n


def match_intervals(truth,pred):
    # Deterministic greedy best-IoU matching, one use per interval.
    candidates=[]; j=0
    for i,(a,b) in enumerate(truth):
        while j<len(pred) and pred[j][1]<=a:j+=1
        k=j
        while k<len(pred) and pred[k][0]<b:
            c,d=pred[k]; inter=max(0,min(b,d)-max(a,c));iou=inter/(max(b,d)-min(a,c))
            if iou>=.5:candidates.append((iou,i,k))
            k+=1
    used_a=set();used_b=set()
    for _,i,k in sorted(candidates,reverse=True):
        if i not in used_a and k not in used_b:used_a.add(i);used_b.add(k)
    return len(used_a)


def boundary_metrics(truth,pred):
    s,e,spans=pred
    def interior(points):
        return sum(sum(a+.25<t<b-.25 for a,b in truth) for t,_ in points)
    return Counter(reference_intervals=len(truth),start_proposals=len(s),end_proposals=len(e),
                   interval_proposals=len(spans),matched_starts=match_points([a for a,b in truth],[t for t,_ in s]),
                   matched_ends=match_points([b for a,b in truth],[t for t,_ in e]),
                   matched_intervals=match_intervals(truth,spans),
                   interior_start_proposals=interior(s),interior_end_proposals=interior(e))


def runs(pitch,tolerance):
    """Quantized stable runs; never fill missing frames or extrapolate pitch."""
    v=np.isfinite(pitch);p=np.where(v,pitch,0)
    n=np.rint(p).astype(int)
    n=np.where(v&(abs(p-n)<=tolerance),n,-999)
    edges=np.r_[0,np.flatnonzero(np.diff(n))+1,len(n)]
    return [(int(n[a]),a,b) for a,b in zip(edges[:-1],edges[1:]) if n[a]!=-999]


def decode(pitch,config):
    duration,gap,tol,bridge=config
    raw=runs(pitch,tol)
    if bridge:
        # Consolidate measured stable runs interrupted by short excursions before
        # filtering note duration. Do not interpolate or emit unobserved notes.
        merged=[]
        i=0
        while i<len(raw):
            note,a,b=raw[i];j=i+1;observed=b-a
            while j<len(raw) and (raw[j][1]-b)*HOP<=gap+1e-9:
                if raw[j][0]==note:
                    observed+=raw[j][2]-raw[j][1];b=raw[j][2];i=j
                j+=1
            if observed*HOP+1e-9>=duration:merged.append((note,a,b))
            i+=1
        raw=merged
    events=[]
    for note,a,b in raw:
        if (b-a)*HOP+1e-9<duration:continue
        if events and events[-1][0]==note and (a-events[-1][2])*HOP<=gap+1e-9:
            events[-1]=(note,events[-1][1],b)
        else:events.append((note,a,b))
    return "".join(NOTES[n%12] for n,a,b in events)


def edit_distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):
            cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]


def decoder_fit(phrases):
    # Supervised parameter selection using macro artist edit rate, not a closed vocabulary.
    artists=defaultdict(list)
    for p in phrases:artists[p["artist"]].append(p)
    if not artists:raise ValueError("No symbolic phrases")
    risks=[]
    for i,c in enumerate(CONFIGS):
        risk=np.mean([sum(p["errors"][i] for p in rows)/sum(len(p["label"]) for p in rows) for rows in artists.values()])
        risks.append(float(risk))
    return CONFIGS[int(np.argmin(risks))]


def tokens(seq,n):
    return [seq[i:i+n] for i in range(len(seq)-n+1)]


def ngram(seq,n):
    c=Counter(tokens(seq,n)); total=sum(c.values())
    return {k:v/total for k,v in c.items()} if total else {}


def raga_fit(phrases,min_artists=2):
    groups=defaultdict(lambda:defaultdict(list))
    for p in phrases:
        if p.get("raga"):groups[p["raga"]][p["artist"]].append(p)
    models={}
    for label,artists in sorted(groups.items()):
        if len(artists)<min_artists:continue
        # Equal contribution per artist, rather than per long recording.
        distributions=[]
        for n in (1,2,3):
            merged=Counter()
            for group in artists.values():
                c=Counter(k for p in group for k in tokens(p["label"],n))
                total=sum(c.values())
                if total:merged.update({k:v/total/len(artists) for k,v in c.items()})
            distributions.append(dict(merged))
        models[label]=dict(artists=len(artists),phrases=sum(map(len,artists.values())),distributions=distributions)
    return models


def raga_rank(sequences,model,unigram_only=False):
    query=[]
    for n in (1,2,3):
        c=Counter(k for seq in sequences for k in tokens(seq,n));total=sum(c.values())
        query.append({k:v/total for k,v in c.items()} if total else {})
    if not query[0]:return []
    result=[]
    for label,profile in model.items():
        scores=[]
        for q,p in zip(query,profile["distributions"]):
            # Hellinger affinity includes unseen tokens as zero support.
            scores.append(sum(np.sqrt(v*p.get(k,0)) for k,v in q.items()) if q else 0.)
        score=scores[0] if unigram_only else sum(s*w for s,w in zip(scores,(.25,.45,.30)))
        result.append(dict(raga=label,score=round(float(score),6),training_artists=profile["artists"]))
    return sorted(result,key=lambda r:(-r["score"],r["raga"]))


def collect(manifest):
    path=Path(manifest).resolve();data=json.loads(path.read_text())
    if data.get("source")!=saraga.SOURCE or data.get("license")!=saraga.LICENSE or not data.get("complete"):
        raise ValueError("Expected complete native Saraga research manifest")
    records=[];phrases=[];excluded=Counter();ids=set();fps=set();artist_ids={}
    from .corpus import NAMES
    aliases={**NAMES,**DEFAULT_RAGA_ALIASES}
    for r in data["recordings"]:
        annotations=r.get("annotations",{}).get("phrases",[])
        if not annotations:continue
        artist=identity(r.get("artist",""),DEFAULT_ALIASES);sa=r.get("sa_hz")
        if not artist or not sa or r.get("sa_source") not in ("derived_saraga","supplied_reference"):
            excluded["missing_artist_or_sa"]+=len(annotations);continue
        if r.get("artist_mbid") and artist_ids.setdefault(r["artist_mbid"],artist)!=artist:
            raise ValueError("Artist identity requires review")
        file=(path.parent/r["file"]).resolve()
        if not file.is_relative_to(path.parent):raise ValueError("Feature path escapes corpus")
        with np.load(file,allow_pickle=False) as raw:t,h=raw["times"],raw["hz"]
        fp=pitch_fingerprint(t,h)
        if fp!=r.get("normalized_pitch_sha256") or fp in fps or r["id"] in ids:
            raise ValueError("Duplicate or invalid feature fingerprint")
        fps.add(fp);ids.add(r["id"])
        clock,pitch=uniform(t,h,sa);grid,bx=boundary_features(clock,pitch)
        intervals=[];group=[];seen=set()
        label=aliases.get(r.get("raga"),r.get("raga")) if len(r.get("ragas",[]))==1 else None
        for p in sorted(annotations,key=lambda p:p["start_s"]):
            a,b=float(p["start_s"]),float(p["end_s"])
            if p.get("source_flag") not in (0,1,2) or not (clock[0]-.03<=a<b<=clock[-1]+.03) or (a,b) in seen:
                excluded["invalid_or_duplicate_interval"]+=1;continue
            seen.add((a,b));intervals.append((a,b))
            symbolic=pattern_label(p.get("notes"))
            if not symbolic:excluded["unsupported_symbol"]+=1;continue
            i,j=np.searchsorted(clock,[a,b]);f=pitch[i:j]
            if len(f)<20 or np.isfinite(f).mean()<.4:
                excluded["insufficient_pitch"]+=1;continue
            decoded=[decode(f,c) for c in CONFIGS]
            row=dict(artist=artist,recording=r["id"],raga=label,label=symbolic,flag=p["source_flag"],
                     decoded=decoded,errors=[edit_distance(symbolic,s) for s in decoded])
            phrases.append(row);group.append(row)
        if intervals:
            records.append(dict(artist=artist,id=r["id"],raga=label,clock=clock,pitch=pitch,grid=grid,bx=bx,
                                intervals=intervals,phrases=group))
    if len({r["artist"] for r in records})<3 or not phrases:raise ValueError("Insufficient artist-disjoint annotations")
    return records,phrases,excluded


def update_decode(out,p,index,seen):
    unseen=p["label"] not in seen
    for key in ("all","unseen" if unseen else "seen"):
        c=out[key];c.update(phrases=1,reference_swaras=len(p["label"]),edit_errors=p["errors"][index],
                            exact=int(p["errors"][index]==0))


def update_raga(out,truth,ranking):
    if truth is None:return
    labels=[r["raga"] for r in ranking];supported=truth in labels
    out.update(recordings=1,supported=int(supported),top1=int(bool(labels) and labels[0]==truth),top3=int(truth in labels[:3]))
    if supported and next(r["training_artists"] for r in ranking if r["raga"]==truth)>=2:
        out.update(multi_artist_supported=1,multi_artist_top1=int(labels[0]==truth))


def sequences_from_spans(record,spans,config):
    results=[]
    for a,b in spans:
        i,j=np.searchsorted(record["clock"],[a,b]);pitch=record["pitch"][i:j]
        if len(pitch)<20 or np.isfinite(pitch).mean()<.4:continue
        seq=decode(pitch,config)
        if len(seq)>=2:results.append((a,b,seq))
    return results


def evaluate(records,phrases):
    boundary={"gap_baseline":Counter(),"learned_fixed_threshold":Counter(),"learned_budget_matched":Counter(),"hybrid_budget_matched":Counter()}
    decoder={k:defaultdict(Counter) for k in ("fixed","stable_fixed","learned")}
    raga={k:Counter() for k in ("oracle_unigram","oracle_ordered","decoded_oracle_boundaries","end_to_end")}
    representative={k:Counter() for k in ("oracle","decoded")}
    folds={}
    for artist in sorted({r["artist"] for r in records}):
        train_records=[r for r in records if r["artist"]!=artist]
        train_phrases=[p for p in phrases if p["artist"]!=artist]
        model=boundary_fit(train_records);config=decoder_fit(train_phrases)
        index=CONFIGS.index(config);seen={p["label"] for p in train_phrases}
        # Diagnostic permits one training artist, reports stronger support separately.
        ragas=raga_fit(train_phrases,1)
        folds[artist]=dict(decoder_config=config,training_recordings=len(train_records),training_ragas=len(ragas))
        for r in records:
            if r["artist"]!=artist:continue
            baseline=boundary_predict(r["grid"],r["bx"]);pred=boundary_predict(r["grid"],r["bx"],model)
            boundary["gap_baseline"].update(boundary_metrics(r["intervals"],baseline))
            boundary["learned_fixed_threshold"].update(boundary_metrics(r["intervals"],boundary_predict(r["grid"],r["bx"],model,mode="fixed")))
            boundary["learned_budget_matched"].update(boundary_metrics(r["intervals"],boundary_predict(r["grid"],r["bx"],model,mode="learned")))
            boundary["hybrid_budget_matched"].update(boundary_metrics(r["intervals"],pred))
            for p in r["phrases"]:
                update_decode(decoder["fixed"],p,CONFIGS.index(BASELINE),seen)
                update_decode(decoder["stable_fixed"],p,CONFIGS.index(STABLE_BASELINE),seen)
                update_decode(decoder["learned"],p,index,seen)
                if p["flag"]==2:
                    update_raga(representative["oracle"],p["raga"],raga_rank([p["label"]],ragas))
                    update_raga(representative["decoded"],p["raga"],raga_rank([p["decoded"][index]],ragas))
            oracle=[p["label"] for p in r["phrases"]]
            decoded=[p["decoded"][index] for p in r["phrases"]]
            end_to_end=[s for _,_,s in sequences_from_spans(r,pred[2],config)]
            for k,seq,uni in (("oracle_unigram",oracle,True),("oracle_ordered",oracle,False),
                             ("decoded_oracle_boundaries",decoded,False),("end_to_end",end_to_end,False)):
                update_raga(raga[k],r["raga"],raga_rank(seq,ragas,uni))
    return dict(protocol="leave-one-artist-out; all three stages fitted on other artists",
                boundary=boundary,decoder=decoder,raga=raga,
                representative_phrase_raga={k:{("phrases" if a=="recordings" else a):v for a,v in c.items()} for k,c in representative.items()},folds=folds,limitation=LIMITATION)


def train(manifest,model_path,benchmark_path):
    mp,bp=Path(model_path),Path(benchmark_path)
    if mp.resolve()==bp.resolve() or mp.exists() or bp.exists():raise ValueError("Use distinct new output paths")
    records,phrases,excluded=collect(manifest)
    report=evaluate(records,phrases)
    model=dict(version=VERSION,source=saraga.SOURCE,doi=saraga.DOI,license=saraga.LICENSE,research_only=True,
               manifest_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
               boundary=boundary_fit(records),decoder_config=decoder_fit(phrases),raga=raga_fit(phrases,2),
               limitation=LIMITATION)
    report.update(recordings=len(records),artists=len({r["artist"] for r in records}),phrases=len(phrases),
                  excluded=dict(excluded),deployment_config=model["decoder_config"],deployment_ragas=list(model["raga"]))
    for path,data in ((mp,model),(bp,report)):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x") as f:json.dump(data,f,indent=2,allow_nan=False)
    return report


def load(path):
    m=json.loads(Path(path).read_text())
    if m.get("version")!=VERSION or m.get("license")!=saraga.LICENSE or not m.get("research_only"):
        raise ValueError("Invalid research phrase pipeline")
    if tuple(m["decoder_config"]) not in CONFIGS or len(m["boundary"])!=2:raise ValueError("Invalid decoder/boundary model")
    for b in m["boundary"]:
        if not all(np.isfinite(b[k]) for k in ("threshold","hybrid_threshold")):raise ValueError("Invalid boundary threshold")
        for k,n in (("center",24),("scale",24),("weights",25)):
            a=np.asarray(b[k])
            if a.shape!=(n,) or not np.isfinite(a).all() or (k=="scale" and (a<=0).any()):
                raise ValueError("Invalid boundary parameters")
    for profile in m["raga"].values():
        if profile["artists"]<2 or len(profile["distributions"])!=3:raise ValueError("Invalid raga profiles")
        for n,dist in enumerate(profile["distributions"],1):
            if any(len(k)!=n or not all(c in NOTES for c in k) or not 0<=v<=1 for k,v in dist.items()):
                raise ValueError("Invalid raga distribution")
    return m


def apply_model(report,path):
    model=load(path);m=report["melody"]
    result=dict(status="insufficient_evidence",confirmed=False,model=Path(path).name,
                model_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                license=model["license"],research_only=True,limitation=LIMITATION,
                boundary_proposals=[],decoded_phrases=[],raga_context=dict(status="closed_set_context_only",trained_classes=list(model["raga"]),ranking=[],confirmed=False,selected=None))
    m["phrase_pipeline"]=result
    contour=m.get("contour");sa=m.get("sa_hz")
    if not contour or not sa:return result
    h=np.asarray([v or 0. for v in contour["hz"]],dtype=float)
    first,hop=float(contour["first_s"]),float(contour["hop_s"])
    if not len(h) or not np.isfinite(first) or not np.isfinite(hop) or not 0<hop<=.1:
        raise ValueError("Invalid contour clock")
    clock,pitch=uniform(first+np.arange(len(h))*hop,h,sa)
    grid,x=boundary_features(clock,pitch)
    starts,ends,spans=boundary_predict(grid,x,model["boundary"])
    result["boundary_proposals"]=[dict(start_s=round(a,3),end_s=round(b,3),confirmed=False) for a,b in spans]
    record=dict(clock=clock,pitch=pitch)
    sequences=sequences_from_spans(record,spans,model["decoder_config"])
    for a,b,seq in sequences:
        result["decoded_phrases"].append(dict(start_s=round(a,3),end_s=round(b,3),swara_pattern=seq,
                                              raga_context=raga_rank([seq],model["raga"])[:3],confirmed=False))
    result["raga_context"]["ranking"]=raga_rank([s for _,_,s in sequences],model["raga"])
    existing=m.get("raga_hypotheses",[])
    preferred=existing[0].get("name") if existing else None
    result["raga_context"].update(existing_top_raga=preferred,existing_top_raga_represented=(preferred in model["raga"] if preferred else None))
    result.update(status="exploratory_hypotheses" if sequences else "insufficient_evidence",
                  start_candidates=len(starts),end_candidates=len(ends),
                  decoder_config=model["decoder_config"],boundary_mode="hybrid_train_budget_matched")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input");p.add_argument("--model",required=True);p.add_argument("--benchmark")
    p.add_argument("--apply-report",action="store_true");p.add_argument("-o","--output")
    p.add_argument("--allow-research-only",action="store_true")
    a=p.parse_args()
    if not a.allow_research_only:p.error("Saraga use requires --allow-research-only")
    try:
        if a.apply_report:
            if not a.output or a.benchmark:raise ValueError("Report replay needs --output")
            path=Path(a.output)
            if path.exists():raise ValueError("Output already exists")
            report=json.loads(Path(a.input).read_text());result=apply_model(report,a.model)
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
            print(json.dumps(dict(status=result["status"],boundary_proposals=len(result["boundary_proposals"]),
                                  decoded_phrases=len(result["decoded_phrases"]),raga_classes=len(result["raga_context"]["trained_classes"])),indent=2))
        else:
            if not a.benchmark or a.output:raise ValueError("Training requires --benchmark")
            report=train(a.input,a.model,a.benchmark)
            print(json.dumps({k:v for k,v in report.items() if k!="folds"},indent=2))
    except (ValueError,OSError,KeyError) as exc:p.error(str(exc))


if __name__=="__main__":
    main()
