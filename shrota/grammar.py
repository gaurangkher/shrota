"""Constrained note-event DTW for exploratory melodic grammar evidence."""
from .melody import NOTES, PHRASES


def dtw_distance(observed, template):
    """Mean absolute semitone cost of a minimum-cost monotone DTW path."""
    n, m = len(observed), len(template)
    if not n or not m:
        return float("inf")
    prev = [(float("inf"),0)]*(m+1)
    prev[0] = (0.,0)
    for obs in observed:
        row = [(float("inf"),0)]*(m+1)
        for j,ref in enumerate(template,1):
            cost, length = min((prev[j-1], prev[j], row[j-1]), key=lambda p:(p[0],p[1]))
            row[j] = (cost+abs(obs-ref), length+1)
        prev = row
    return prev[-1][0]/prev[-1][1]


def ordered_anchor_coverage(observed, template):
    """Longest ordered exact anchor subsequence; DTW may hide substitutions."""
    prev=[0]*(len(template)+1)
    for obs in observed:
        row=[0]
        for j,ref in enumerate(template,1):
            row.append(prev[j-1]+1 if obs==ref else max(prev[j],row[-1]))
        prev=row
    return prev[-1]/len(template)


def dtw_phrase_hits(notes, name):
    """Search short windows of stable note events; preserve Sa and register.

    Anchors must agree, gaps cannot exceed 240ms, and at most two additional
    events are allowed. Repeated notes may align at zero cost. The score is
    a distance, not a probability. This is not continuous-contour DTW.
    """
    steps = [12*n["octave"]+NOTES.index(n["swara"]) for n in notes]
    hits = []
    for template in PHRASES.get(name,[]):
        if len(template)<4:
            continue
        label = " ".join(NOTES[p%12] for p in template)
        for i,first in enumerate(steps):
            if (first-template[0])%12:
                continue
            offset = first-template[0]
            best = None
            for length in range(max(4,len(template)-1),len(template)+3):
                j=i+length
                if j>len(steps) or steps[j-1]!=template[-1]+offset:
                    continue
                if any(b["start_s"]-a["end_s"]>.24 for a,b in zip(notes[i:j-1],notes[i+1:j])):
                    continue
                aligned = [x-offset for x in steps[i:j]]
                if tuple(aligned)==tuple(template):
                    continue  # exact hits already recorded
                distance=dtw_distance(aligned,template)
                if distance>.32:
                    continue
                result=dict(start_s=notes[i]["start_s"],end_s=notes[j-1]["end_s"],
                            pattern=label,observed=" ".join(n["swara"] for n in notes[i:j]),
                            mean_cost_semitones=round(distance,4),
                            ordered_anchor_coverage=round(ordered_anchor_coverage(aligned,template),4))
                if best is None or distance<best["mean_cost_semitones"]:
                    best=result
            if best:
                hits.append(best)
    # Deduplicate overlapping windows for the same template.
    out=[]
    for h in sorted(hits,key=lambda h:(h["mean_cost_semitones"],h["start_s"])):
        if any(h["pattern"]==x["pattern"] and min(h["end_s"],x["end_s"])>
               max(h["start_s"],x["start_s"]) for x in out):
            continue
        out.append(h)
    return sorted(out,key=lambda h:h["start_s"])
