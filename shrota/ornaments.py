"""Continuous contour ornament candidates, not validated performance labels."""
from collections import Counter
import numpy as np
from .melody import NOTES


def contour_runs(hz):
    mask=np.asarray(hz)>0
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return zip(edges[::2],edges[1::2])


def ornaments(hz,sa,origin=0):
    if not sa:
        return {"status":"no_tonic","events":[],"counts":{}}
    events=[]
    def emit(kind,a,b,x,**extra):
        events.append(dict(kind=kind,start_s=round(origin+.04+a*.01,3),
                           end_s=round(origin+.04+b*.01,3),
                           span_cents=round(float(np.ptp(x)),2),
                           center_swara=NOTES[round(float(np.median(x))/100)%12],**extra))
    for a,b in contour_runs(hz):
        if b-a<8: continue
        raw=1200*np.log2(np.asarray(hz[a:b])/sa)
        # Split discontinuities rather than treating pitch-tracker octave jumps
        # as fast ornaments.
        cuts=np.r_[0,np.flatnonzero(abs(np.diff(raw))>180)+1,len(raw)]
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            y=raw[lo:hi]
            if len(y)<8: continue
            y=np.convolve(np.pad(y,(2,2),mode="edge"),np.ones(5)/5,mode="valid")
            # Sliding windows, suppression of overlapping same-kind probes.
            for width,hop in ((20,10),(40,20),(80,40)):
                for i in range(0,len(y)-width+1,hop):
                    z=y[i:i+width]; delta=np.diff(z); span=float(np.ptp(z))
                    path=float(np.abs(delta).sum()); travel=float(z[-1]-z[0])
                    signs=np.sign(delta[abs(delta)>1.5])
                    turns=int(np.count_nonzero(np.diff(signs)))
                    rate=turns/(2*width*.01)
                    kind=None
                    if 80<=span<=650 and path>0 and abs(travel)/path>=.88 and width>=20:
                        kind="meend_like"
                    elif width>=40 and 30<=span<=180 and turns>=2 and 1<=rate<=4 and abs(travel)<.65*span:
                        kind="andolan_like"
                    elif width>=20 and 100<=span<=450 and turns>=3 and 4<=rate<=12:
                        kind="gamak_like"
                    elif width==20 and 100<=span<=450 and turns in (1,2,3) and abs(travel)<.7*span:
                        kind="murki_like"
                    if kind:
                        emit(kind,a+lo+i,a+lo+i+width,z,
                             directional_change_cents=round(travel,2),reversals=turns,
                             reversal_rate_hz=round(rate,2))
    # Prefer longer windows; suppress overlapping probes of the same type.
    kept=[]
    for e in sorted(events,key=lambda e:-(e["end_s"]-e["start_s"])):
        if not any(e["kind"]==p["kind"] and min(e["end_s"],p["end_s"])-
                   max(e["start_s"],p["start_s"])>.001 for p in kept):
            kept.append(e)
    kept.sort(key=lambda e:e["start_s"])
    return dict(status="heuristic_candidates",counts=dict(Counter(e["kind"] for e in kept)),
                events=kept,confirmed=False,
                limitation="Pitch shape only; vibrato, speech, tracker errors and stylistically different ornaments can overlap.")
