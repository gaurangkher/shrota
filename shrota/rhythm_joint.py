"""V19.1a: multi-resolution acoustic rhythm inference, without assigning musical units."""
import math
import numpy as np
from .percussion_v19 import BANDS, CLOCK, normalized, autocorr
from . import rhythm_learning

VERSION="19.1a"
LIMITATION=("Observed periodicities, related counting levels and approximate section hypotheses only. "
            "Neither the representative pulse nor a recurrence duration establishes beat, matra, meter, taal, laya or sam. "
            "Overlapping windows are correlated; thresholds are heuristic and not calibrated.")


def positive(x):
    return type(x) in (int,float) and math.isfinite(x) and x>0


def near(a,b,tol=.035):
    return positive(a) and positive(b) and abs(math.log(a/b))<=math.log1p(tol)


def relation(a,b,*,integers=False):
    """Direct relationship, never infer a common grid from transitive matches."""
    if near(a,b):return "same",1,1
    if not positive(a) or not positive(b):return None
    ratios=[(n,1) for n in range(2,9)]
    if not integers:ratios.extend([(3,2),(4,3),(5,4)])
    ratios += [(b,a) for a,b in ratios]
    for n,d in sorted(ratios,key=lambda r:abs(math.log((b/a)/(r[0]/r[1])))):
        if near(b/a,n/d,.035):return "related_level",n,d
    return None


def pulse_candidates(x):
    """Short-time onset periodicities, independent of long-window cycle rankings."""
    y,active=normalized(x)
    if len(x)<600 or not active.any():return []
    y=np.stack([np.convolve(c,[.25,.5,.25],mode="same") for c in y.T],axis=1)
    z=y.max(axis=1)
    if np.count_nonzero((z[1:-1]>z[:-2]) & (z[1:-1]>=z[2:]) & (z[1:-1]>.1))<8:return []
    ac=autocorr(y,min(len(y)//2,450))
    peaks=[]
    for lag in range(20,min(151,len(ac)-1)):
        if not (ac[lag]>=.18 and ac[lag]>=ac[lag-1] and ac[lag]>ac[lag+1]):continue
        # Refine local maxima within the sampled lag clock.
        a,b,c=ac[lag-1:lag+2];den=a-2*b+c
        delta=float(np.clip(.5*(a-c)/den,-.5,.5)) if abs(den)>1e-9 else 0.
        double=np.interp(2*(lag+delta),np.arange(len(ac)),ac,right=0)
        score=.85*float(b)+.15*max(0,float(double))
        peaks.append(dict(bpm=round(60/((lag+delta)*CLOCK),3),support=round(score,4),
                          autocorrelation=round(float(b),4)))
    return sorted(peaks,key=lambda p:-p["support"])[:10]


def smooth_track(windows):
    """DP chooses a continuous representative, while preserving competing levels.

    No tempo is inferred through missing observations. Transitions between
    unrelated periodicities cost more, but are not prohibited.
    """
    start=0
    while start<len(windows):
        if not windows[start]["candidates"]:start+=1;continue
        end=start
        while end<len(windows) and windows[end]["candidates"]:end+=1
        rows=windows[start:end];cost=np.array([p["support"] for p in rows[0]["candidates"]]);backs=[]
        for prev,cur in zip(rows,rows[1:]):
            matrix=np.empty((len(prev["candidates"]),len(cur["candidates"])))
            for i,p in enumerate(prev["candidates"]):
                for j,q in enumerate(cur["candidates"]):
                    rel=relation(p["bpm"],q["bpm"])
                    penalty=.025*abs(math.log(q["bpm"]/p["bpm"])) if rel and rel[0]=="same" else .09 if rel else .16
                    matrix[i,j]=cost[i]-penalty+q["support"]
            back=matrix.argmax(axis=0);backs.append(back);cost=matrix.max(axis=0)
        path=[int(cost.argmax())]
        for back in reversed(backs):path.append(int(back[path[-1]]))
        path.reverse()
        for w,j in zip(rows,path):
            p=w["candidates"][j];w["representative_bpm"]=p["bpm"]
            w["representative_support"]=p["support"]
            w["alternative_levels"]=[]
            for c in w["candidates"]:
                if c is p:continue
                rel=relation(p["bpm"],c["bpm"])
                if rel and c["support"]>=p["support"]-.12:
                    w["alternative_levels"].append(dict(bpm=c["bpm"],support=c["support"],ratio=list(rel[1:])))
            w["ambiguous"]=bool(w["alternative_levels"] or any(c is not p and c["support"]>=p["support"]-.06 for c in w["candidates"]))
        start=end
    return windows


def track(x,first,hop,duration):
    windows=[];size=round(12/hop);step=round(6/hop)
    for i in range(0,len(x),step):
        j=min(i+size,len(x))
        if j-i<round(6/hop):break
        a=first+i*hop;b=min(duration,first+j*hop)
        windows.append(dict(start_s=round(a,3),end_s=round(b,3),candidates=pulse_candidates(x[i:j]),
                            representative_bpm=None,ambiguous=True))
        if j==len(x):break
    return smooth_track(windows)


def pulse_changes(windows):
    changes=[]
    for i in range(2,len(windows)-1):
        prev,cur=windows[i-1:i+1];a,b=prev.get("representative_bpm"),cur.get("representative_bpm")
        if not positive(a) or not positive(b) or near(a,b):continue
        # Require stable representatives on either side, not single-window oscillations.
        if not near(windows[i-2].get("representative_bpm"),a) or not near(windows[i+1].get("representative_bpm"),b):continue
        rel=relation(a,b)
        if not rel:
            # If competitive alternatives cross-match, don't declare a tempo change.
            aa=[c["bpm"] for c in prev["candidates"] if c["support"]>=prev["representative_support"]-.1]
            bb=[c["bpm"] for c in cur["candidates"] if c["support"]>=cur["representative_support"]-.1]
            rel=next((r for x in aa for y in bb if (r:=relation(x,y))),None)
        changes.append(dict(boundary_interval_s=[cur["start_s"],prev["end_s"]] if cur["start_s"]<=prev["end_s"] else [prev["end_s"],cur["start_s"]],
                            from_bpm=a,to_bpm=b,kind="possible_counting_level_change" if rel else "possible_tempo_change",
                            related_alternative_ratio=list(rel[1:]) if rel else None,
                            ratio=round(b/a,4),confirmed=False))
    return changes


def recurrence_relations(candidates):
    edges=[]
    for i,a in enumerate(candidates):
        for j,b in enumerate(candidates[i+1:],i+1):
            rel=relation(a["period_s"],b["period_s"],integers=True)
            if rel and rel[0]=="related_level":
                edges.append(dict(from_index=i,to_index=j,period_ratio=list(rel[1:]),kind="integer_related_recurrence"))
    return edges


def recurrence_summary(windows):
    """Cluster directly around a measured representative, never by chained ratios."""
    groups=[]
    for i,w in enumerate(windows):
        for rank,c in enumerate(w["cycle_hypotheses"]):
            p=c["period_s"];g=next((g for g in groups if near(g["period_s"],p)),None)
            if g is None:
                g=dict(period_s=p,window_indices=[],top_rank_windows=0,score_sum=0.,countings=[]);groups.append(g)
            if i in g["window_indices"]:continue
            g["window_indices"].append(i);g["top_rank_windows"]+=int(rank==0);g["score_sum"]+=c["score"]
            for alt in c.get("alternative_countings",[]):
                count=alt.get("pulse_count_hypothesis")
                if count and count not in g["countings"]:g["countings"].append(count)
    for g in groups:
        g["windows_supported"]=len(g["window_indices"])
        g["mean_heuristic_score"]=round(g.pop("score_sum")/g["windows_supported"],4);g["countings"].sort()
    groups.sort(key=lambda g:(-g["windows_supported"],-g["top_rank_windows"],-g["mean_heuristic_score"]))
    return groups,recurrence_relations(groups)


def structure_sections(windows):
    """Sustained runs of a directly related family; preserve gaps and uncertainty."""
    out=[]
    for i,w in enumerate(windows):
        c=w["cycle_hypotheses"]
        period=c[0]["period_s"] if c else None
        prev=out[-1] if out else None
        # Only merge when the anchor directly matches top or competitive local candidates.
        anchor=prev["anchor_period_s"] if prev else None
        matches=[v for v in c if anchor and relation(anchor,v["period_s"],integers=True)
                 and v["score"]>=c[0]["score"]-.12]
        merge=prev is not None and ((anchor is None and period is None) or bool(matches))
        if not merge:
            out.append(dict(anchor_period_s=period,window_indices=[],top_periods_s=[],related_periods_s=[],
                            first_window_start_s=w["start_s"],last_window_end_s=w["end_s"],anchor_matching_windows=[]))
        g=out[-1];g["window_indices"].append(i);g["last_window_end_s"]=w["end_s"]
        if period is not None:
            if period not in g["top_periods_s"]:g["top_periods_s"].append(period)
            aligned=[v for v in c if relation(g["anchor_period_s"],v["period_s"],integers=True) and v["score"]>=c[0]["score"]-.12]
            g["anchor_matching_windows"].append(dict(window_index=i,matching_periods_s=[v["period_s"] for v in aligned],top_matches_anchor=bool(aligned and aligned[0] is c[0])))
            for v in aligned:
                if v["period_s"] not in g["related_periods_s"]:g["related_periods_s"].append(v["period_s"])
        g["status"]="no_cycle_evidence" if g["anchor_period_s"] is None else "sustained_candidate_family" if len(g["window_indices"])>=2 else "isolated_candidate_window"
    for i,g in enumerate(out):
        g["boundary_confirmed"]=False
        if i:
            p=out[i-1];g["boundary_interval_s"]=sorted([p["last_window_end_s"],g["first_window_start_s"]])
            g["change_kind"]=("possible_recurrence_family_change" if p["anchor_period_s"] and g["anchor_period_s"] and
                              len(p["window_indices"])>=2 and len(g["window_indices"])>=2 else "evidence_change_or_uncertain")
    return out


def pitch_proxy(report):
    c=report.get("melody",{}).get("contour")
    if not c or len(c.get("hz",[]))<2:return None
    hz=np.asarray([v or 0 for v in c["hz"]]);t=c["first_s"]+np.arange(len(hz))*c["hop_s"]
    return rhythm_learning.events(t,hz)


def harmonic_changes(report):
    # Unknown chords are unknown, not no-change events. One-second resolution.
    rows=(report.get("harmony") or {}).get("chord_windows",[])
    if not rows:return None
    n=math.ceil(report["duration_s"]);x=np.full(n,np.nan)
    for a,b in zip(rows,rows[1:]):
        i=round(b["start_s"])
        if 0<=i<n and abs(a["end_s"]-b["start_s"])<.01 and a.get("chord") and b.get("chord"):
            x[i]=float(a["chord"]!=b["chord"])
    return x


def local_pitch_ac(proxy,a,b):
    if proxy is None:return None
    t,x=proxy;i,j=np.searchsorted(t,[a,b]);return rhythm_learning.autocorrelation(x[i:j])


def support_for(period,ac,changes,a,b):
    pitch=None;harm=None
    if ac is not None and period/rhythm_learning.HOP<len(ac):
        pitch=round(float(np.interp(period/rhythm_learning.HOP,np.arange(len(ac)),ac)),4)
    # A one-second chord grid cannot substantiate fast pulses; only coarse cycle
    # periods close to an integer grid are considered.
    lag=round(period)
    if changes is not None and lag>=2 and abs(period-lag)<=.15:
        x=changes[max(0,math.ceil(a)):math.floor(b)]
        if len(x)>lag:
            left,right=x[:-lag],x[lag:];valid=np.isfinite(left)&np.isfinite(right)
            if valid.sum()>=8 and left[valid].sum()>=3 and right[valid].sum()>=3 and min(left[valid].std(),right[valid].std())>0:
                harm=round(float(np.corrcoef(left[valid],right[valid])[0,1]),4)
    return dict(pitch_event_correlation=pitch,coarse_chord_change_correlation=harm,
                agreement_sources=[s for s,v in (("pitch_event_proxy",pitch),("coarse_chord_change_proxy",harm)) if v is not None and v>=.2])


def apply(report,*,rhythm_model=None):
    v=report.get("percussion_v19")
    if not v or "onset_flux" not in v:raise ValueError("V19.1a requires saved V19 continuous onset measurements")
    clock=v.get("onset_clock",{});first=clock.get("first_s");hop=clock.get("hop_s");duration=report["duration_s"]
    x=np.asarray(v["onset_flux"],dtype=float)
    if x.size==0:x=x.reshape(0,len(BANDS))
    if not positive(duration) or not positive(first) or hop!=CLOCK or x.shape!=(clock.get("frames"),len(BANDS)) or not np.isfinite(x).all() or np.any(x<0) or abs(first+len(x)*hop-duration)>.1:
        raise ValueError("Invalid V19 features or clock")
    windows=v["windows"];proxy=pitch_proxy(report);changes=harmonic_changes(report)
    joined=[]
    for w in windows:
        a,b=w["start_s"],w["end_s"];ac=local_pitch_ac(proxy,a,b)
        cycles=[dict(period_s=c["period_s"],percussion_score=c["score"],alternative_countings=c.get("alternative_countings",[]),
                     **support_for(c["period_s"],ac,changes,a,b)) for c in w["cycle_hypotheses"]]
        pulses=[dict(bpm=p["bpm"],percussion_correlation=p["correlation"],**support_for(60/p["bpm"],ac,None,a,b)) for p in w["pulse_hypotheses"]]
        # Bounded corroboration adjusts ranking only when a separate proxy has
        # positive evidence. Missing evidence never becomes negative evidence.
        for c in cycles:
            supports=[max(0,c[k] or 0) for k in ("pitch_event_correlation","coarse_chord_change_correlation")]
            c["joint_heuristic_score"]=round(c["percussion_score"]+.08*sum(supports),4)
        for p in pulses:
            p["joint_heuristic_score"]=round(p["percussion_correlation"]+.08*max(0,p["pitch_event_correlation"] or 0),4)
        joined.append(dict(start_s=a,end_s=b,cycles=cycles,pulses=pulses,relations=recurrence_relations(w["cycle_hypotheses"]),
                           joint_cycle_ranking=sorted(range(len(cycles)),key=lambda i:-cycles[i]["joint_heuristic_score"]),
                           joint_pulse_ranking=sorted(range(len(pulses)),key=lambda i:-pulses[i]["joint_heuristic_score"])))
    tempo=track(x,first,hop,duration);groups,edges=recurrence_summary(windows);sections=structure_sections(windows)
    route=report.get("advanced_analysis",{}).get("framework",{}).get("route","unresolved")
    pitch_model=rhythm_learning.apply(report,rhythm_model,route,parallel=True) if rhythm_model else None
    result=dict(version=VERSION,source=v["source"],source_isolated=v["source_isolated"],status="cycle_hypotheses" if groups else "pulse_only" if any(w["candidates"] for w in tempo) else "insufficient_evidence",
                route_context=route,route_gates_acoustic_evidence=False,tempo_track=tempo,tempo_changes=pulse_changes(tempo),
                recurrence_families=groups,recurrence_relations=edges,sections=sections,joint_windows=joined,
                parallel_pitch_model=pitch_model,taal_confirmed=False,sam_confirmed=False,meter_confirmed=False,limitation=LIMITATION)
    report["rhythmic_structure"]=result
    q=report.setdefault("analysis_quality",{});q.setdefault("legacy_rhythmic_status",q.get("rhythmic_status"))
    q["rhythmic_status"]="cycle_hypotheses" if groups or q.get("legacy_rhythmic_status")=="cycle_hypotheses" else "pulse_only" if result["status"]=="pulse_only" or q.get("legacy_rhythmic_status")=="pulse_only" else "insufficient_evidence"
    if groups:
        old="No repeating accent cycle established";warnings=q.setdefault("warnings",[])
        if old in warnings:warnings.remove(old)
        warning="Local percussion recurrence hypotheses; global cycle, counting and taal unconfirmed"
        if warning not in warnings:warnings.append(warning)
    q["rhythmic_structure_version"]=VERSION
    q["taal_confirmed"]=False
    return result
