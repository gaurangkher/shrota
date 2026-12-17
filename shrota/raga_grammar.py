"""Sa-relative musical grammar evidence, not a trained raga classifier.

The catalogue is intentionally small. Measurements apply to every melody.
Comparisons are only between explicitly documented relatives of the same scale.
"""
from collections import Counter
import numpy as np
from .melody import NOTES
from .ornaments import ornaments

# Positive motifs are examples, not exhaustive grammars; schema is data driven.
# Numerical thresholds below are engineering defaults, not musicological laws.
COMPARISONS = (
    dict(id="kanada", ragas=("Darbari Kanada", "Adana"),
         sources=["https://tanarang.com/raag-darbari-kanada/",
                  "https://tanarang.com/raag-adana-2/",
                  "https://darbar.org/raga/darbari-kanada/"],
         notes="Slow oscillation on komal Ga/Dha supports Darbari; both share the Kanada descent. Adana often moves through Pa and upper Sa, with less sustained oscillation.",
         rules=[
             dict(raga="Darbari Kanada", kind="oscillation", swaras=["g","d"], min_count=3),
             dict(raga="Darbari Kanada", kind="phrase", steps=[0,2,3,2,3], min_count=2),
             dict(raga="Adana", kind="phrase", steps=[5,7,12,8,10,7], min_count=2),
         ]),
    dict(id="asavari-jaunpuri", ragas=("Asavari", "Jaunpuri"),
         sources=["https://darbar.org/raga/jaunpuri/",
                  "https://tanarang.com/raag-jaunpuri/"],
         notes="Asavari typically skips komal Ni ascending; Jaunpuri uses it. A skip alone is not exclusive evidence.",
         rules=[
             dict(raga="Asavari", kind="phrase", steps=[5,7,8,12], min_count=2),
             dict(raga="Jaunpuri", kind="phrase", steps=[5,7,8,10,12], min_count=2),
         ]),
)


def pattern_hits(notes, pattern, max_gap=.16):
    """Exact directed intervals, octave translation only, no unvoiced jumps."""
    steps=[12*n["octave"]+NOTES.index(n["swara"]) for n in notes]
    hits=[]
    for i in range(len(notes)-len(pattern)+1):
        group=notes[i:i+len(pattern)]
        offset=steps[i]-pattern[0]
        if offset%12 or any(steps[i+j]!=p+offset for j,p in enumerate(pattern)):
            continue
        if any(b["start_s"]-a["end_s"]>max_gap+.0001 for a,b in zip(group,group[1:])):
            continue
        if hits and group[0]["start_s"]<hits[-1]["end_s"]:
            continue
        hits.append(dict(start_s=group[0]["start_s"],end_s=group[-1]["end_s"],
                         starting_octave=int(steps[i]//12)))
    return hits


def measures(m,hz,origin=0,ornament_events=None):
    sa=m.get("sa_hz")
    if not sa:
        return dict(status="no_tonic",swara_treatment={},movements={},rest_candidates=[],register={})
    notes=m["notes"]; hz=np.asarray(hz)
    events=ornament_events if ornament_events is not None else ornaments(hz,sa,origin)["events"]
    # Associate by pitch centre, not by nearest long stable note. Oscillations
    # can spend most of their time off the stable-note quantizer.
    treatment={}
    voiced=hz[hz>0]
    semitones=12*np.log2(voiced/sa)
    nearest=np.rint(semitones).astype(int)
    for i,s in enumerate(NOTES):
        ns=[n for n in notes if n["swara"]==s]
        es=[e for e in events if e["center_swara"]==s]
        durations=[n["end_s"]-n["start_s"] for n in ns]
        exposure=float(np.count_nonzero(nearest%12==i)*.01)
        if not ns and not es and not exposure:continue
        treatment[s]=dict(stable_events=len(ns),stable_seconds=round(sum(durations),3),
                      median_stable_s=round(float(np.median(durations)),3) if durations else None,
                      nearest_pitch_seconds=round(exposure,3),
                      ornaments=dict(Counter(e["kind"] for e in es)),
                      incoming={},outgoing={},rest_candidates=0)
    moves=Counter(); direction=Counter(); rests=[]
    # Only gaps between measured stable notes; require mostly absent pitch
    # after a sustained note to avoid calling meend or tracking instability nyas.
    for a,b in zip(notes,notes[1:]):
        gap=b["start_s"]-a["end_s"]
        if gap<=.16+.0001:
            x=12*a["octave"]+NOTES.index(a["swara"])
            y=12*b["octave"]+NOTES.index(b["swara"])
            move="ascending" if y>x else "descending" if y<x else "repeated"
            direction[move]+=1
            label=f'{a["swara"]}>{b["swara"]} ({y-x:+d})'
            moves[label]+=1
            for note,key in ((a,"outgoing"),(b,"incoming")):
                counts=treatment[note["swara"]][key]
                counts[move]=counts.get(move,0)+1
        elif gap>=.25-.0001 and a["end_s"]-a["start_s"]>=.35-.0001:
            lo=max(0,round((a["end_s"]-origin-.04)*100))
            hi=min(len(hz),round((b["start_s"]-origin-.04)*100))
            if hi>lo and np.mean(hz[lo:hi]>0)<=.2:
                rests.append(dict(swara=a["swara"],octave=a["octave"],start_s=a["start_s"],
                                  end_s=a["end_s"],following_gap_s=round(gap,3)))
                treatment[a["swara"]]["rest_candidates"]+=1
    register={}
    if len(semitones):
        register=dict(p10_semitones=round(float(np.percentile(semitones,10)),2),
                      median_semitones=round(float(np.median(semitones)),2),
                      p90_semitones=round(float(np.percentile(semitones,90)),2),
                      voiced_seconds_by_octave={str(int(o)):round(float(np.sum(nearest//12==o)*.01),3)
                                               for o in np.unique(nearest//12)},
                      limitation="Relative to supplied/estimated Sa frequency; not proof of singer's madhya octave.")
    return dict(status="measured",swara_treatment=treatment,movements=dict(moves),
                direction_counts=dict(direction),rest_candidates=rests,register=register,
                rest_limitation="Sustained note before an interior low-pitch-coverage gap; a nyas proxy, not a confirmed musical resting point.")


def compare(m, evidence, events, profiles=COMPARISONS):
    ranked={r["name"]:r for r in m.get("raga_hypotheses",[])}
    results=[]
    for p in profiles:
        names=p["ragas"]
        missing=[n for n in names if n not in ranked]
        blockers={n:ranked[n].get("quality_blockers",[]) for n in names if n in ranked}
        applicable=not missing and not any(blockers.values())
        supports=Counter(); rules=[]
        for rule in p["rules"]:
            if rule["kind"]=="phrase":
                hits=pattern_hits(m["notes"],rule["steps"])
            else:
                hits=[e for e in events if e["kind"]=="andolan_like" and e["center_swara"] in rule["swaras"]]
            meets=len(hits)>=rule["min_count"]
            # Multiple probes around one ornament must not be mistaken for
            # independent phrases: require distinct bouts separated by >= 1s.
            details={}
            if rule["kind"]=="oscillation":
                bouts=[]
                for h in hits:
                    if not bouts or h["start_s"]-bouts[-1]>=1.0:bouts.append(h["start_s"])
                exposure=sum(evidence["swara_treatment"].get(s,{}).get("nearest_pitch_seconds",0)
                             for s in rule["swaras"])
                # Broad oscillations can leave the nearest-note bin; do not
                # penalize them for low quantized target-note exposure.
                meets=meets and len(bouts)>=3
                details=dict(distinct_bouts=len(bouts),nearest_pitch_seconds=round(exposure,3))
            if meets:supports[rule["raga"]]+=1
            rules.append(dict(rule,count=len(hits),meets_threshold=bool(meets),examples=hits[:12],**details))
        supported=[n for n in names if supports[n]]
        # Absence of a characteristic phrase is not a negative vote. Conflicting
        # positive cues mean abstention, even if one candidate has more rules.
        preferred=supported[0] if applicable and len(supported)==1 else None
        status=("quality_limited" if not applicable else "contrasting_evidence" if len(supported)>1
                else "positive_cue_hypothesis" if preferred else "insufficient_discriminating_evidence")
        results.append(dict(id=p["id"],ragas=list(names),status=status,preferred=preferred,
                    quality_blockers=blockers,missing_candidates=missing,positive_rules=dict(supports),
                    rules=rules,sources=p["sources"],interpretation=p["notes"],confirmed=False))
    return results


def attach_grammar(m,hz,origin=0,*,shared_tonic=True):
    events=(m.get("ornaments") or ornaments(hz,m.get("sa_hz"),origin))["events"]
    ev=measures(m,hz,origin,events)
    comparisons=compare(m,ev,events) if m.get("sa_hz") else []
    if not shared_tonic:
        for p in comparisons:
            p.update(status="no_shared_tonic",preferred=None)
    from .grammar_profiles import evidence
    m["raga_grammar"]=dict(version=2,measurements=ev,comparisons=comparisons,
        profile_evidence=evidence(m,ev) if m.get("sa_hz") else [],
        status="hypotheses_only" if m.get("sa_hz") else "no_tonic",
        interpretation="Pairwise positive cues only; not a global ranking, calibrated probability or confirmed identity. Catalog coverage is limited.")


def grammar_timeline(sections):
    """Window-level persistent pairwise changes, never confirmed raga changes."""
    rows=[]
    for s in sections:
        comp=s["melody"].get("raga_grammar",{}).get("comparisons",[])
        rows.append(dict(start_s=s["start_s"],end_s=s["end_s"],
                         comparisons={p["id"]:dict(preferred=p["preferred"],status=p["status"]) for p in comp}))
    changes=[]
    for p in COMPARISONS:
        key=p["id"]; runs=[]
        for row in rows:
            v=row["comparisons"].get(key,{}).get("preferred")
            if runs and runs[-1]["preferred"]==v and abs(runs[-1]["end_s"]-row["start_s"])<.02:
                runs[-1]["end_s"]=row["end_s"]; runs[-1]["windows"]+=1
            else:runs.append(dict(preferred=v,start_s=row["start_s"],end_s=row["end_s"],windows=1))
        for a,b in zip(runs,runs[1:]):
            if a["preferred"] and b["preferred"] and a["preferred"]!=b["preferred"] and min(a["windows"],b["windows"])>=2 and abs(a["end_s"]-b["start_s"])<.02:
                changes.append(dict(comparison=key,from_raga=a["preferred"],to_raga=b["preferred"],
                    boundary_s=b["start_s"],before_windows=a["windows"],after_windows=b["windows"],confirmed=False))
    return dict(windows=rows,persistent_hypothesis_changes=changes,confirmed=False,
                limitation="Adjacent windows require repeated positive comparison cues; never an established raga transition.")


def summarize_references(m, results, start=None,end=None):
    """Group independently labeled contour matches; do not promote base rank."""
    ranked={r["name"]:r for r in m.get("raga_hypotheses",[])}
    grouped={}
    for ref in results:
        r=grouped.setdefault(ref["raga"],dict(searched_recordings=set(),matched_recordings=set(),hits=[]))
        fingerprint=ref["recording_sha256"]
        r["searched_recordings"].add(fingerprint)
        for h in ref["matches"]:
            if start is not None and (h["start_s"]<start or h["end_s"]>end):continue
            r["matched_recordings"].add(fingerprint)
            r["hits"].append(dict(h,recording_sha256=fingerprint))
    summaries=[]
    for name,r in sorted(grouped.items()):
        keep=[]
        for h in sorted(r["hits"],key=lambda h:h["mean_cost_cents"]):
            if not any(min(h["end_s"],k["end_s"])>max(h["start_s"],k["start_s"]) for k in keep):
                keep.append(h)
        blockers=ranked.get(name,{}).get("quality_blockers",[])
        independent=len(r["matched_recordings"])
        supported=independent>=2 and len(keep)>=2 and name in ranked and not blockers
        summaries.append(dict(raga=name,distinct_recordings_searched=len(r["searched_recordings"]),
                             distinct_recordings_matched=independent,nonoverlapping_query_matches=len(keep),
                             examples=keep[:10],status="multi_recording_hypothesis" if supported else
                                "quality_limited" if blockers else "limited_reference_evidence",
                             quality_blockers=blockers,confirmed=False))
    return dict(ragas=summaries,confirmed=False,
                limitation="Bounded search and unequal reference coverage; not a calibrated ranking. At least two recording hashes and two nonoverlapping query passages are needed for multi-recording support.")
