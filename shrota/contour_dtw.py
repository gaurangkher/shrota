"""Continuous, Sa-relative pitch contour alignment with optional real references."""
import numpy as np
from .grammar import dtw_distance
from .melody import NOTES
from .ornaments import contour_runs


def cents(hz,sa):
    return 1200*np.log2(np.asarray(hz,dtype=float)/sa)


def warp_cost(a,b):
    # Standard DTW distance with a slope-independent normalized cost; sequences
    # are downsampled to 40 ms, and candidate lengths are bounded by the caller.
    return dtw_distance(a,b)


def built_in_alignments(hz,m,origin=0):
    """Audit existing phrase hits against illustrative interpolated anchor curves.

    A synthetic anchor curve is not a reference performance. No new raga votes.
    """
    if not m.get("sa_hz"):
        return []
    results=[]
    for candidate in m.get("raga_hypotheses",[]):
        evidence=candidate["phrase_evidence"]
        for h in (evidence["exact_examples"]+evidence["dtw_examples"])[:8]:
            i=max(0,round((h["start_s"]-origin-.04)*100))
            j=min(len(hz),round((h["end_s"]-origin-.04)*100))
            part=np.asarray(hz[i:j])
            if len(part)<12 or np.mean(part>0)<.85:
                continue
            valid=np.flatnonzero(part>0)
            if np.max(np.diff(valid),initial=0)>5:
                continue
            observed=np.interp(np.arange(len(part)),valid,cents(part[valid],m["sa_hz"]))[::4]
            anchors=np.array([NOTES.index(s)*100 for s in h["pattern"].split()],dtype=float)
            # Unwrap near each prior anchor. Built-in note-event evidence already
            # fixes register; this audit is illustrative for contours within an octave.
            for k in range(1,len(anchors)):
                anchors[k]+=1200*round((anchors[k-1]-anchors[k])/1200)
            anchors+=1200*round((observed[0]-anchors[0])/1200)
            template=np.interp(np.linspace(0,len(anchors)-1,max(4,len(anchors)*3)),
                               np.arange(len(anchors)),anchors)
            results.append(dict(raga=candidate["name"],pattern=h["pattern"],start_s=h["start_s"],
                end_s=h["end_s"],mean_cost_cents=round(warp_cost(observed,template),2),
                source="illustrative_swara_anchors"))
    return results


def search_reference(hz,sa,reference_hz,reference_sa,*,reference_id, raga, max_starts=80):
    """Bounded subsequence search over contiguous voiced runs (40 ms sampling).
    Only octave shifts are allowed; Sa cannot be freely transposed.
    """
    ref=np.asarray(reference_hz,dtype=float)
    if not (np.isfinite(ref).all() and (ref>0).all() and np.isfinite(reference_sa) and reference_sa>0 and 20<=len(ref)<=600):
        raise ValueError("Reference must have 0.2–6 seconds of contiguous positive 10ms pitch values")
    raw=cents(ref,reference_sa)
    if np.ptp(raw)<150 or np.max(np.abs(np.diff(raw)),initial=0)>180:
        raise ValueError("Reference needs melodic movement without abrupt pitch jumps")
    b=raw[::4]
    matches=[]; candidates=[]
    for a,z in contour_runs(hz):
        x=cents(np.asarray(hz[a:z]),sa)[::4]
        if len(x)<max(4,int(len(b)*.65)):continue
        for i in range(0,len(x)-max(4,int(len(b)*.65))+1,2):
            octv=round((x[i]-b[0])/1200)
            if abs(x[i]-b[0]-1200*octv)<=75:
                candidates.append((a,i,x,octv))
    total=len(candidates)
    if total>max_starts:
        candidates=[candidates[i] for i in np.linspace(0,total-1,max_starts,dtype=int)]
    for a,i,x,octv in candidates:
        template=b+1200*octv
        best=None
        for factor in (.7,1.,1.3,1.6):
            n=max(4,round(len(b)*factor)); part=x[i:i+n]
            if len(part)!=n or abs(part[-1]-template[-1])>100:continue
            cost=warp_cost(part,template)
            if cost<=85 and (best is None or cost<best[0]):
                best=(cost,n)
        if best:
            start=.04+(a+i*4)*.01
            matches.append(dict(reference_id=reference_id,raga=raga,start_s=round(start,2),
                                end_s=round(start+best[1]*.04,2),mean_cost_cents=round(best[0],2)))
    kept=[]
    for h in sorted(matches,key=lambda x:x["mean_cost_cents"]):
        if not any(min(h["end_s"],k["end_s"])>max(h["start_s"],k["start_s"]) for k in kept):
            kept.append(h)
    return dict(reference_id=reference_id,raga=raga,candidate_starts=total,
                evaluated_starts=len(candidates),matches=kept[:20])
