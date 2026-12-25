"""V18.1: pulse hierarchy and grouping from existing drum transient timestamps.

No audio generation, no downbeat labels; density is not amplitude or a theka.
"""
import numpy as np

LIMITATION=("Onset-timing/density proxy from isolated drum transients. Subdivision levels, "
            "beat grids and grouping candidates are unconfirmed; no named time signature, "
            "downbeat or ground-truth Western meter benchmark.")


def candidate_pulses(rhythm):
    raw=rhythm.get("pulse_candidates",[])
    primary=rhythm.get("bpm")
    if primary and not raw:raw=[dict(bpm=primary,correlation=rhythm.get("pulse_correlation") or 0.)]
    result=[]
    for r in raw:
        if 30<=r["bpm"]<=300 and not any(abs(r["bpm"]/v["bpm"]-1)<.02 for v in result):
            result.append(dict(bpm=float(r["bpm"]),correlation=float(r.get("correlation") or 0.)))
    return result


def grouping_profile(density,n):
    cycles=len(density)//n
    if cycles<4:return None
    a=density[:cycles*n].reshape(cycles,n)
    mean=a.mean(axis=0);center=mean-mean.mean()
    contrast=float(np.std(mean)/max(mean.mean(),1e-8))
    if contrast<.08:return None
    # Leave-cycle-out correlation, not self-similarity.
    c=a-a.mean(axis=1,keepdims=True);ref=(c.sum(axis=0)-c)/(cycles-1)
    den=np.linalg.norm(c,axis=1)*np.linalg.norm(ref,axis=1)
    corr=float(np.divide(np.sum(c*ref,axis=1),den,out=np.zeros(cycles),where=den>1e-8).mean())
    if corr<.15:return None
    return dict(pulses_per_group=n,cycles_measured=cycles,density_contrast=round(contrast,4),
                recurrence_score=round(corr,4),relative_density=np.round(mean/max(mean.mean(),1e-8),4).tolist(),
                phase_reference="arbitrary beat-grid origin",confirmed=False)


def pulse_grid(times,a,b,bpm):
    period=60/bpm
    if len(times)<8 or b-a<8*period:return None
    angle=2*np.pi*((times-a)%period)/period
    vector=np.mean(np.exp(1j*angle));support=float(abs(vector))
    phase=float((np.angle(vector)/(2*np.pi))%1*period)
    origin=a+phase
    # Only grid locations inside the measured window. Full beat bins centered
    # at the candidate grid, allowing density of subdivisions to vary.
    grid=origin+np.arange(int((b-origin)/period)+1)*period
    indices=np.floor((times-origin)/period+.5).astype(int)
    valid=(indices>=0)&(indices<len(grid))
    density=np.bincount(indices[valid],minlength=len(grid))
    groups=[g for n in (2,3,4,6) if (g:=grouping_profile(density,n))]
    groups.sort(key=lambda x:-x["recurrence_score"])
    # Integer-related group sizes are ambiguous; do not pick a meter.
    return dict(bpm=bpm,phase_concentration=round(support,4),grid_origin_s=round(origin,3),
                beat_interval_s=round(period,5),beats_in_window=len(grid),
                grouping_hypotheses=groups,confirmed=False)


def analyze_window(times,a,b,rhythm):
    out=[]
    for p in candidate_pulses(rhythm):
        g=pulse_grid(times,a,b,p["bpm"])
        if g:
            g["autocorrelation_support"]=round(p["correlation"],4)
            g["combined_support"]=round(.65*p["correlation"]+.35*g["phase_concentration"],4)
            out.append(g)
    out.sort(key=lambda r:-r["combined_support"])
    if out:
        reference=out[0]["bpm"]
        for g in out:
            g["ratio_to_ranked_pulse"]=round(g["bpm"]/reference,4)
    return out


def apply(report,route):
    result=dict(status="insufficient_evidence",source="isolated_drum_transient_timestamps",
                preferred_for_framework=route in ("harmonic","fusion","unresolved"),
                confirmed=False,meter_confirmed=False,downbeat_confirmed=False,selected_meter=None,selected_pulse_bpm=None,
                global_pulse_hypotheses=[],windows=[],limitation=LIMITATION)
    if not report.get("analysis_quality",{}).get("isolated_stems"):return result
    duration=float(report.get("duration_s",0))
    raw=[s["time_s"] for s in (report.get("tabla") or {}).get("strokes",[]) if "time_s" in s]
    times=np.array(sorted(set(v for v in raw if np.isfinite(v) and 0<=v<=duration)),dtype=float)
    if len(times)<8 or duration<=0:return result
    result["global_pulse_hypotheses"]=analyze_window(times,0.,duration,report.get("rhythm",{}))
    for s in report.get("sections",[]):
        a,b=float(s["start_s"]),float(s["end_s"])
        if not 0<=a<b<=duration+.1:continue
        t=times[(times>=a)&(times<b)]
        out=analyze_window(t,a,b,s.get("rhythm",{}))
        if out:result["windows"].append(dict(start_s=a,end_s=b,pulse_hypotheses=out))
    if result["global_pulse_hypotheses"] or result["windows"]:result["status"]="exploratory_beat_hierarchy"
    ranked=result["global_pulse_hypotheses"]
    result["pulse_level_ambiguous"]=len(ranked)>1 and ranked[0]["combined_support"]-ranked[1]["combined_support"]<.04
    result["phase_evidence_weak"]=not ranked or ranked[0]["phase_concentration"]<.2
    return result
