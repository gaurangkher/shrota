"""Reference-driven bol hypotheses and conservative canonical theka alignment."""
import numpy as np
from .acoustic import classify

THEKAS={
 "Teentaal":"dha dhin dhin dha dha dhin dhin dha dha tin tin ta ta dhin dhin dha",
 "Dadra":"dha dhin na dha tin na",
 "Keharwa":"dha ge na ti na ka dhi na",
 "Jhaptal":"dhi na dhi dhi na ti na dhi dhi na",
 "Rupak":"tin tin na dhin na dhin na",
}

def theka_matches(strokes,profiles):
    known=[s for s in strokes if s.get("label")]
    candidates=[]
    for p in profiles:
        period=p["period_s"]; n=p["pulses"]; step=period/n
        offset=p["grid_offset_s"]+.04
        if step<=0 or p["cycles_measured"]<3:continue
        slots={}
        for s in known:
            v=(s["time_s"]-offset)/step; k=round(v)
            if abs(v-k)>.22 or k<0 or k>=n*p["cycles_measured"]:continue
            if k not in slots or abs(v-k)<slots[k][0]:
                slots[k]=(abs(v-k),s["label"].lower())
        if len(slots)<.6*n*p["cycles_measured"]:continue
        for name,pattern in THEKAS.items():
            bols=pattern.split()
            if len(bols)!=n:continue
            for phase in range(n):
                correct=sum(b==bols[(k-phase)%n] for k,(_,b) in slots.items())
                agreement=correct/len(slots)
                candidates.append(dict(taal=name,phase=phase,period_s=period,
                    coverage=round(len(slots)/(n*p["cycles_measured"]),3),
                    agreement=round(agreement,3),matched_bols=correct,classified_slots=len(slots),
                    sam_hypotheses_s=[round(offset+step*phase+i*period,3) for i in range(p["cycles_measured"])]))
    candidates.sort(key=lambda x:(x["agreement"],x["coverage"]),reverse=True)
    best=candidates[0] if candidates else None
    # Duplicate or competing grids/rotations are ambiguous, not confirmed.
    unique=best and best["agreement"]>=.75 and (len(candidates)==1 or best["agreement"]-candidates[1]["agreement"]>=.1)
    return dict(status="template_hypothesis" if unique else "insufficient_or_ambiguous",
                preferred=best if unique else None,candidates=candidates[:5],confirmed=False)

def tabla_report(rows,profiles,refs=()):
    strokes=classify(rows,refs)
    return dict(status="reference_bol_hypotheses" if refs else "unclassified_strokes",
                strokes=strokes,classified_strokes=sum(s["label"] is not None for s in strokes),
                theka=theka_matches(strokes,profiles),confirmed=False,
                limitation="Isolated drum transients may not be tabla. Canonical single-bol-per-pulse templates omit variations; labels require independent tabla examples.")
