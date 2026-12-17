"""Lightweight, reference-driven acoustic baselines, not pretrained classifiers."""
import numpy as np
from .audio import RATE, features

def vector(x):
    x=np.asarray(x,dtype=float)
    if len(x)<480 or np.sqrt(np.mean(x*x))<1e-5:
        return None
    frames=np.lib.stride_tricks.sliding_window_view(x,480)[::240]
    p=abs(np.fft.rfft(frames*np.hanning(480)))**2
    edges=np.geomspace(75,6000,17)
    f=np.fft.rfftfreq(480,1/RATE)
    bands=np.stack([p[:,(f>=a)&(f<b)].sum(axis=1) for a,b in zip(edges[:-1],edges[1:])],axis=1)
    hot= p.sum(axis=1)>max(1e-12,np.max(p.sum(axis=1))*.01)
    if not hot.any(): return None
    bands=bands[hot]
    log=np.log(np.maximum(bands/np.maximum(bands.sum(axis=1,keepdims=True),1e-12),1e-6))
    rms=np.sqrt(np.mean(x*x))
    shape=[np.log(max(1e-5,np.sqrt(np.mean(a*a))/rms)) for a in np.array_split(x,4)]
    return np.round(np.r_[np.median(log,axis=0),np.std(log,axis=0),shape],5).tolist()

def vocal_windows(lead,hz):
    rows=[]
    for a in range(0,len(lead)-RATE+1,RATE):
        h=hz[max(0,round(a/RATE*100)-4):round(a/RATE*100)+96]
        if len(h)<80 or np.mean(h>0)<.5: continue
        v=vector(lead[a:a+RATE])
        if v is not None:
            rows.append(dict(start_s=a/RATE,end_s=a/RATE+1,features=v))
    return rows

def stroke_windows(drums):
    _,flux=features(drums,pitch_enabled=False)
    if not len(flux) or max(flux)<1e-5:return []
    floor=max(float(np.percentile(flux,85)),float(np.max(flux))*.07,1e-5)
    peaks=[i for i in range(1,len(flux)-1) if flux[i]>=floor and flux[i]>flux[i-1] and flux[i]>=flux[i+1]]
    kept=[]
    for i in sorted(peaks,key=lambda i:flux[i],reverse=True):
        if not any(abs(i-j)<7 for j in kept):kept.append(i)
    rows=[]
    for i in sorted(kept):
        t=max(0,.04+i*.01-.02)
        a=round(t*RATE)
        v=vector(drums[a:min(len(drums),a+round(.16*RATE))])
        if v is not None:rows.append(dict(time_s=round(t,3),features=v))
    return rows

def classify(rows, refs):
    """Abstaining nearest-centroid baseline; thresholds are uncalibrated."""
    labels=sorted({r["label"] for r in refs})
    groups={l:np.array([r["features"] for r in refs if r["label"]==l]) for l in labels}
    groups={l:x for l,x in groups.items() if len(x)>=2}
    clean=[{k:v for k,v in r.items() if k not in ("label","distance","runner_up_distance")} for r in rows]
    if len(groups)<2:return [dict(r,label=None) for r in clean]
    x=np.concatenate(list(groups.values()))
    scale=np.maximum(np.std(x,axis=0),.35)
    centers={l:a.mean(axis=0)/scale for l,a in groups.items()}
    radii={l:max(.35,float(np.max(np.sqrt(np.mean((a/scale-centers[l])**2,axis=1))))*1.8)
           for l,a in groups.items()}
    result=[]
    for r in clean:
        v=np.array(r["features"])/scale
        distances=sorted((float(np.sqrt(np.mean((v-c)**2))),l) for l,c in centers.items())
        d,l=distances[0]; runner=distances[1][0]
        known=d<=radii[l] and d<=.8*runner and runner-d>.08
        result.append(dict(r,label=l if known else None,distance=round(d,4),
                           runner_up_distance=round(runner,4)))
    return result

def anonymous_groups(rows):
    if len(rows)<6:return [dict(r,cluster=None) for r in rows]
    x=np.asarray([r["features"] for r in rows])
    x=(x-x.mean(axis=0))/np.maximum(x.std(axis=0),.5)
    i=int(np.argmax(np.sum(x*x,axis=1))); j=int(np.argmax(np.sum((x-x[i])**2,axis=1)))
    centers=x[[i,j]]
    for _ in range(20):
        d=np.sum((x[:,None,:]-centers[None,:,:])**2,axis=2)
        labels=d.argmin(axis=1)
        if min(np.bincount(labels,minlength=2))<3:break
        new=np.stack([x[labels==k].mean(axis=0) for k in range(2)])
        if np.allclose(new,centers):break
        centers=new
    if min(np.bincount(labels,minlength=2))<3:
        return [dict(r,cluster=None) for r in rows]
    within=np.sqrt(d[np.arange(len(x)),labels]).mean()
    between=np.linalg.norm(centers[0]-centers[1])
    if between<2.5*max(within,.01):
        return [dict(r,cluster=None) for r in rows]
    mapping={int(labels[0]):"A",1-int(labels[0]):"B"}
    return [dict(r,cluster=mapping[int(k)]) for r,k in zip(rows,labels)]

def vocalist_report(rows,refs=()):
    labeled=classify(anonymous_groups(rows),refs)
    segments=[]
    for r in labeled:
        label=r["label"]; cluster=r["cluster"]
        if segments and segments[-1]["end_s"]==r["start_s"] and (segments[-1]["label"],segments[-1]["cluster"])==(label,cluster):
            segments[-1]["end_s"]=r["end_s"]
        else:segments.append(dict(start_s=r["start_s"],end_s=r["end_s"],label=label,cluster=cluster))
    return dict(status="reference_hypotheses" if refs else "anonymous_timbre_candidates",
                windows=labeled,segments=segments,identified_windows=sum(r["label"] is not None for r in labeled),
                confirmed=False,limitation="One-second voiced windows; two-cluster acoustic baseline, not speaker diarization. Register, lyrics, backing vocals and bleed can mimic singer changes.")
