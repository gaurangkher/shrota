"""V19 continuous percussion measurements; V19.1 exploratory cycle discovery."""
import argparse
import json
from pathlib import Path

import numpy as np

from .audio import RATE, HOP, decode
from .provenance import sha256_file
from .percussion import accent_profile

BANDS = ((0,150),(150,350),(350,800),(800,1600),(1600,3200),(3200,6001))
FRAME = 480
CLOCK = HOP / RATE
FIRST = FRAME / (2 * RATE)
SOURCES = {"demucs_drums", "user_supplied_drums", "hpss_percussive_proxy", "mix_proxy"}
LIMITATION = "Acoustic periodicity and accent hierarchy only; not a verified taal, matra unit, laya, downbeat or sam. Proxy sources may include non-percussion."


def onset_envelope(signal):
    """Positive log spectral flux in six bands, 40 ms centered Hann, 10 ms hop."""
    signal=np.asarray(signal)
    if signal.ndim!=1 or not np.isfinite(signal).all():
        raise ValueError("Expected finite mono audio")
    if len(signal)<FRAME:return np.empty((0,len(BANDS)))
    frames=np.lib.stride_tricks.sliding_window_view(signal,FRAME)[::HOP]
    freq=np.fft.rfftfreq(FRAME,1/RATE)
    masks=[(freq>=lo)&(freq<hi) for lo,hi in BANDS]
    window=np.hanning(FRAME)
    rows=[];previous=None
    for i in range(0,len(frames),512):
        spectrum=np.log1p(np.abs(np.fft.rfft(frames[i:i+512]*window))*10)
        if previous is None:previous=spectrum[:1]
        flux=np.maximum(0,np.diff(spectrum,axis=0,prepend=previous))
        rows.append(np.stack([flux[:,mask].mean(axis=1) for mask in masks],axis=1))
        previous=spectrum[-1:]
    return np.concatenate(rows)


def normalized(x):
    if not len(x):return x,np.zeros(x.shape[1],dtype=bool)
    # Sparse attacks can have zero 95th percentile. Use a high percentile with
    # a fraction of peak as a floor; ignore silent/near-silent channels.
    peak=np.max(x,axis=0)
    scale=np.maximum(np.percentile(x,98,axis=0),.05*peak)
    active=peak>1e-5
    y=np.clip(x/np.maximum(scale,1e-9),0,8)
    return y[:,active],active


def autocorr(x,max_lag):
    x=x-x.mean(axis=0)
    n=len(x);size=1<<(2*n-1).bit_length()
    ac=np.fft.irfft(abs(np.fft.rfft(x,size,axis=0))**2,axis=0)[:max_lag+1]
    power=np.vstack([np.zeros((1,x.shape[1])),np.cumsum(x*x,axis=0)])
    lag=np.arange(len(ac))
    denom=np.sqrt(power[n-lag]*(power[n]-power[lag]))
    return np.divide(ac,denom,out=np.zeros_like(ac),where=denom>1e-12).mean(axis=1)


def peak_near(ac,center,radius):
    a=max(1,round(center-radius));b=min(len(ac),round(center+radius)+1)
    if b<=a:return None
    lag=a+int(np.argmax(ac[a:b]));return lag,float(ac[lag])


def discover_window(x):
    """Independent pulse search, divisor rejection and recurring accent folding."""
    y,active=normalized(x)
    if len(x)<800 or not active.any():return [],[],"insufficient_activity"
    # A tiny smoothing kernel reduces quantization jitter without imposing a beat.
    y=np.stack([np.convolve(c,[.25,.5,.25],mode="same") for c in y.T],axis=1)
    activity=np.max(y,axis=1)
    if int(np.count_nonzero((activity[1:-1]>activity[:-2]) & (activity[1:-1]>=activity[2:]) & (activity[1:-1]>.1)))<8:
        return [],[],"insufficient_activity"
    max_lag=min(len(y)//3,2400)
    ac=autocorr(y,max_lag)
    pulse_lags=[i for i in range(20,min(151,len(ac)-1)) if ac[i]>=.12 and ac[i]>=ac[i-1] and ac[i]>ac[i+1]]
    pulse_lags=sorted(pulse_lags,key=lambda i:(-ac[i],i))[:10]
    pulses=[dict(bpm=round(6000/i,3),period_s=round(i*CLOCK,3),correlation=round(float(ac[i]),4)) for i in pulse_lags]
    candidates=[]
    for step in pulse_lags:
        scores={}
        for count in range(1,25):
            if count*step>max_lag:break
            hit=peak_near(ac,count*step,max(2,.06*step))
            if hit:scores[count]=hit
        for count,(lag,corr) in scores.items():
            if count<2 or corr<.32:continue
            # The same recurrence at a smaller divisor is not a longer cycle.
            if any(corr<v[1]+.07 for n,v in scores.items() if n<count and count%n==0):continue
            profile=accent_profile(y,lag*CLOCK,count)
            if profile:
                profile["active_band_profiles"]=profile.pop("low_mid_high_profiles")
                profile["active_bands_hz"]=[list(b) for b,enabled in zip(BANDS,active) if enabled]
                profile["grid_offset_reference"]="relative to window start, not a downbeat or sam"
            if not profile or profile["consistency"]<.45 or profile["profile_contrast"]<.12:continue
            rank=.5*corr+.35*profile["consistency"]+.15*min(1,profile["profile_contrast"])
            candidates.append(dict(period_s=round(lag*CLOCK,3),pulse_count_hypothesis=count,
                                   pulse_bpm=round(6000*count/lag,3),correlation=round(corr,4),
                                   score=round(rank,4),accent_profile=profile))
    # Merge equivalent recurrence durations, retaining competing countings.
    result=[]
    for c in sorted(candidates,key=lambda v:-v["score"]):
        match=next((v for v in result if abs(v["period_s"]-c["period_s"])<=max(.045,.025*c["period_s"])),None)
        counting={k:c[k] for k in ("pulse_count_hypothesis","pulse_bpm","score")}
        if match is not None:
            if all(v["pulse_count_hypothesis"]!=counting["pulse_count_hypothesis"] for v in match["alternative_countings"]):
                match["alternative_countings"].append(counting)
        else:
            c["alternative_countings"]=[counting];result.append(c)
    return pulses,result[:5],"cycle_hypotheses" if result else "pulse_only" if pulses else "no_stable_periodicity"


def analyze_envelope(x,source,*,window_s=45,hop_s=20,include_envelope=True):
    if source not in SOURCES:raise ValueError("Unknown percussion source")
    if not isinstance(window_s,int) or not isinstance(hop_s,int) or not 12<=window_s<=120 or not 1<=hop_s<=window_s:
        raise ValueError("Use 12–120 s windows and a positive hop <= window")
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or x.shape[1]!=len(BANDS) or not np.isfinite(x).all() or np.any(x<0):
        raise ValueError("Invalid continuous onset matrix")
    windows=[];size=window_s*100;hop=hop_s*100
    for start in range(0,len(x),hop):
        end=min(start+size,len(x))
        if end-start<800:break
        segment=x[start:end]
        pulses,cycles,status=discover_window(segment)
        windows.append(dict(start_s=round(FIRST+start*CLOCK,3),end_s=round(FIRST+end*CLOCK,3),
                            status=status,pulse_hypotheses=pulses,cycle_hypotheses=cycles,
                            taal_confirmed=False,sam_confirmed=False))
        if end==len(x):break
    # Adjacent overlapping windows can share a recurrence but are not independent trials.
    for i,w in enumerate(windows):
        for c in w["cycle_hypotheses"]:
            c["adjacent_window_support"]=sum(any(abs(v["period_s"]/c["period_s"]-1)<=.04 for v in q["cycle_hypotheses"])
                for q in windows[max(0,i-1):i]+windows[i+1:i+2])
    result=dict(version="19.1",source=source,source_isolated=source in {"demucs_drums","user_supplied_drums"},
                onset_clock=dict(first_s=FIRST,hop_s=CLOCK,frame_s=FRAME/RATE,bands_hz=[list(b) for b in BANDS],
                                 feature="positive_log_spectral_flux",frames=len(x)),
                window_s=window_s,hop_s=hop_s,windows=windows,
                status="cycle_hypotheses" if any(w["cycle_hypotheses"] for w in windows) else
                       "pulse_only" if any(w["pulse_hypotheses"] for w in windows) else "insufficient_evidence",
                taal_confirmed=False,sam_confirmed=False,limitation=LIMITATION)
    if include_envelope:result["onset_flux"]=np.round(x,6).tolist()
    return result


def analyze_signal(signal,source,**kwargs):
    return analyze_envelope(onset_envelope(signal),source,**kwargs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio",type=Path);p.add_argument("-o","--output",required=True,type=Path)
    p.add_argument("--source",choices=["hpss","mix","demucs"],default="hpss")
    p.add_argument("--drum-stem",type=Path,help="User-attested aligned local drum stem")
    p.add_argument("--window",type=int,default=45);p.add_argument("--hop",type=int,default=20)
    p.add_argument("--summary-only",action="store_true")
    a=p.parse_args()
    try:
        if a.output.exists():raise ValueError("Output already exists")
        audio=decode(a.audio);source=a.source
        if a.drum_stem:
            drums=decode(a.drum_stem)
            if abs(len(drums)-len(audio))>.05*RATE:raise ValueError("Drum stem duration mismatch")
            drums=np.pad(drums[:len(audio)],(0,max(0,len(audio)-len(drums))))
            source="user_supplied_drums"
        else:
            from .separation import stems
            _,drums=stems(a.audio,audio,source,None)
            source={"hpss":"hpss_percussive_proxy","mix":"mix_proxy","demucs":"demucs_drums"}[source]
        result=analyze_signal(drums,source,window_s=a.window,hop_s=a.hop,include_envelope=not a.summary_only)
        report=dict(source_sha256=sha256_file(a.audio),duration_s=round(len(audio)/RATE,3),percussion_v19=result)
        if a.drum_stem:
            report["drum_stem_sha256"]=sha256_file(a.drum_stem)
            report["stem_identity_check"]="duration_only_user_attested_alignment"
        with a.output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
        print(json.dumps(dict(status=result["status"],source=source,frames=result["onset_clock"]["frames"],windows=len(result["windows"])),indent=2))
    except (ValueError,OSError) as exc:p.error(str(exc))

if __name__=="__main__":main()
