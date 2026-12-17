"""Fold multiband onsets onto candidate rhythmic grids.

The result is an acoustic accent profile, not a bol/theka transcription.
Phase is arbitrary modulo the cycle and must not be called sam.
"""
import numpy as np


def accent_profile(bands, period_s, pulses):
    period = period_s*100
    step = period/pulses
    if len(bands)<3*period or step<5 or not np.any(bands>0):
        return None
    cycles = int((len(bands)-step)/period)
    if cycles<3:
        return None
    bands = np.maximum(bands,0)
    # Normalize bands separately so one loud register doesn't dominate.
    peak = np.percentile(bands,95,axis=0)
    active = peak>1e-6
    if not active.any():
        return None
    x = np.clip(bands/np.maximum(peak,1e-6),0,4)
    x[:,~active]=0
    radius = max(1,int(step*.12))
    offsets = np.arange(-radius,radius+1)
    grid = np.arange(cycles)[:,None]*period+np.arange(pulses)[None,:]*step
    best=None
    for phase in np.arange(0,step,max(1,step/24)):
        idx = np.rint(grid+phase).astype(int)[...,None]+offsets
        idx = np.clip(idx,0,len(x)-1)
        sampled=x[idx].max(axis=2)
        score=float(sampled[:,:,active].mean())
        if best is None or score>best[0]:
            best=(score,float(phase),sampled)
    _,phase,raw=best
    total=raw[:,:,active].mean(axis=2)
    normal=total/np.maximum(total.mean(axis=1,keepdims=True),1e-8)
    profile=normal.mean(axis=0)
    # Reject a flat mean pattern as evidence for a recurring accent hierarchy.
    cs=normal-normal.mean(axis=1,keepdims=True)
    # Compare each cycle against the mean of the other cycles, excluding
    # itself to avoid an optimistic self-correlation.
    reference=(cs.sum(axis=0)-cs)/(cycles-1)
    denom=np.linalg.norm(cs,axis=1)*np.linalg.norm(reference,axis=1)
    correlations=np.divide(np.sum(cs*reference,axis=1),denom,
                           out=np.zeros(cycles),where=denom>1e-8)
    band_profile=raw.mean(axis=0)
    band_profile/=np.maximum(band_profile.max(axis=0,keepdims=True),1e-8)
    return dict(pulses=pulses, period_s=period_s, cycles_measured=cycles,
                grid_offset_s=round(phase/100,3),
                relative_accent_profile=np.round(profile,3).tolist(),
                low_mid_high_profiles=np.round(band_profile.T,3).tolist(),
                profile_contrast=round(float(profile.std()),3),
                consistency=round(float(correlations.mean()),3),
                prominent_bins=[int(i+1) for i,v in enumerate(profile) if v>1.15],
                phase_reference="arbitrary grid origin, not sam",
                bol_identity_confirmed=False)


def percussion_evidence(bands, rhythm, source):
    profiles=[]
    for recurrence in rhythm.get("recurrence_hypotheses",[])[:4]:
        for count in recurrence.get("compatible_countings",[]):
            result=accent_profile(bands,recurrence["period_s"],count["pulses"])
            if result:
                result["pulse_bpm"]=count["pulse_bpm"]
                result["compatible_taals"]=count["compatible_taals"]
                profiles.append(result)
    return dict(source=source, method="phase-aligned multiband onset folding",
                profiles=profiles, taal_confirmed=False, sam_confirmed=False,
                limitation="Accent templates are acoustic recurrence only; no bol, khali or sam labels.")
