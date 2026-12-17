"""Independent P1 annotations: event metrics and time-weighted named singers."""

def event_counts(pred,truth,tolerance,label_key=None,time_key="time_s"):
    # Maximum cardinality monotone matching for each label on a time line.
    labels={e.get(label_key) for e in pred+truth} if label_key else {None}
    matched=0
    for label in labels:
        a=sorted(float(e[time_key]) for e in pred if not label_key or e.get(label_key)==label)
        b=sorted(float(e[time_key]) for e in truth if not label_key or e.get(label_key)==label)
        i=j=0
        while i<len(a) and j<len(b):
            if a[i]<b[j]-tolerance:i+=1
            elif b[j]<a[i]-tolerance:j+=1
            else:matched+=1;i+=1;j+=1
    return [matched,len(pred)-matched,len(truth)-matched]

def metrics(c):
    tp,fp,fn=c
    p=tp/(tp+fp) if tp+fp else None
    r=tp/(tp+fn) if tp+fn else None
    return dict(tp=tp,fp=fp,fn=fn,precision=p,recall=r,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)

def singer_seconds(pred,truth):
    """Named single-speaker interval accuracy; overlaps require other metrics."""
    cuts=sorted({float(e[k]) for e in pred+truth for k in ("start_s","end_s")})
    correct=covered=annotated=0.
    for a,b in zip(cuts,cuts[1:]):
        t=(a+b)/2
        actual={e["label"] for e in truth if e["start_s"]<=t<e["end_s"]}
        guess={e["label"] for e in pred if e["start_s"]<=t<e["end_s"] and e.get("label")}
        if len(actual)>1:raise ValueError("Overlapping singer annotations are not supported by single-speaker metric")
        if actual:
            annotated+=b-a
            if guess:covered+=b-a
            if actual==guess:correct+=b-a
    return [correct,covered,annotated]

def score_p1(report,entry,row,totals):
    m=report["melody"]
    tabl=report.get("tabla") or {}
    preferred=(tabl.get("theka") or {}).get("preferred") or {}
    cases=[
        ("ornaments",m.get("ornaments",{}).get("events",[]),.15,"kind","start_s"),
        ("bols",[s for s in tabl.get("strokes",[]) if s.get("label")],.07,"label","time_s"),
        ("sam",[dict(time_s=t) for t in preferred.get("sam_hypotheses_s",[])],.12,None,"time_s")]
    for key,pred,tol,label,clock in cases:
        if key not in entry:continue
        truth=entry[key]
        if key=="sam":truth=[dict(time_s=t) for t in truth]
        c=event_counts(pred,truth,tol,label,clock)
        row[key]=dict(metrics(c),tolerance_s=tol)
        totals.setdefault(key,[0,0,0])
        totals[key]=[a+b for a,b in zip(totals[key],c)]
    if "singers" in entry:
        c=singer_seconds((report.get("vocalists") or {}).get("segments",[]),entry["singers"])
        row["singers"]=singer_metrics(c)
        totals.setdefault("singers",[0.,0.,0.])
        totals["singers"]=[a+b for a,b in zip(totals["singers"],c)]

def singer_metrics(c):
    correct,covered,annotated=c
    return dict(correct_seconds=round(correct,3),labeled_seconds=round(covered,3),
                annotated_seconds=round(annotated,3),
                accuracy=correct/annotated if annotated else None,
                coverage=covered/annotated if annotated else None)

def aggregate(totals):
    return {k:(singer_metrics(c) if k=="singers" else metrics(c)) for k,c in totals.items()}
