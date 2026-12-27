"""V17.4–5: evidence-based framework routing and separate harmonic/melodic tonic."""
from collections import Counter
import math

from .tonic import pitch_class
from .musical import PITCH_NAMES
from .harmony import MODES, TRIADS

FRAMEWORKS=("auto","indian_classical","harmonic","fusion")


def harmonic_evidence(report):
    h=report.get("harmony") or {}
    keys=h.get("key_hypotheses") or []
    windows=h.get("chord_windows") or []
    accepted=[w for w in windows if w.get("chord")]
    counts=Counter(w["chord"] for w in accepted)
    recurring=sum(v>=3 for v in counts.values())
    fraction=len(accepted)/max(1,len(windows))
    strongest=keys[0] if keys else None
    coverage=(strongest or {}).get("scale_fit",0)
    # Evidence routing only, not a learned genre classifier.
    strong=bool(strongest and fraction>=.12 and recurring>=4 and coverage>=.65)
    return dict(source=h.get("source"),ranked_keys=keys,accepted_windows=len(accepted),
                total_windows=len(windows),accepted_fraction=round(fraction,4),
                recurring_triads=recurring,strongest_triad_share=round(max(counts.values(),default=0)/max(1,len(accepted)),4),
                evidence_supported=strong,confirmed=False,
                limitation="Triad diversity and template fits are acoustic proxies, not verified chord progressions or genre labels.")


def framework(report,override="auto"):
    if override not in FRAMEWORKS:raise ValueError("Unknown musical framework")
    h=harmonic_evidence(report);m=report.get("melody",{})
    hypotheses=m.get("raga_hypotheses",[])
    phrase_support=[r["name"] for r in hypotheses if r.get("scale",{}).get("duration_fit",0)>=.95
                    and r.get("phrase_evidence",{}).get("exact_count",0)>=2]
    melodic=bool(phrase_support and report.get("analysis_quality",{}).get("stable_fraction",0)>=.2)
    if h["evidence_supported"] and melodic:route="fusion"
    elif h["evidence_supported"]:route="harmonic"
    elif melodic:route="indian_classical"
    else:route="unresolved"
    selected=route if override=="auto" else override
    return dict(method="evidence_router_v174",route=selected,automatic_route=route,
                user_override=None if override=="auto" else override,
                confirmed=False,melodic_grammar_hypotheses=phrase_support,
                harmony=h,reason="Rules route specialist interpretation; no supervised cross-genre classifier or genre ground truth.",
                interpret_taal=selected in ("indian_classical","fusion","unresolved"),
                interpret_meter=selected in ("harmonic","fusion","unresolved"))


def rerank_harmonic_keys(report,keys):
    """Aggregate accepted triad templates and key fit without a chord transcript."""
    counts=Counter(w["chord"] for w in (report.get("harmony") or {}).get("chord_windows",[]) if w.get("chord"))
    total=sum(counts.values());valid=[]
    for key in keys:
        root,mode=key.get("tonic"),key.get("mode")
        if root not in PITCH_NAMES or mode not in MODES:continue
        degrees={(PITCH_NAMES.index(root)+p)%12 for p in MODES[mode]}
        compatible=0
        for chord,n in counts.items():
            parts=chord.split()
            if len(parts)!=2 or parts[0] not in PITCH_NAMES or parts[1] not in TRIADS:continue
            notes={(PITCH_NAMES.index(parts[0])+i)%12 for i in TRIADS[parts[1]]}
            if notes<=degrees:compatible+=n
        tonic=counts.get(root+(" major" if mode=="major" else " minor"),0)
        triad_fraction=tonic/max(1,total);fit=compatible/max(1,total)
        score=.55*key.get("heuristic_score",0)+.25*triad_fraction+.20*fit if total else key.get("heuristic_score",0)
        valid.append(dict(key,tonic_triad_fraction=round(triad_fraction,4),diatonic_triad_fraction=round(fit,4),
                          harmony_context_score=round(score,6)))
    return sorted(valid,key=lambda k:-k["harmony_context_score"])


def harmony_aware_tonic(report,route):
    m=report.get("melody",{});sa=m.get("sa_hz")
    h=route["harmony"];keys=rerank_harmonic_keys(report,h["ranked_keys"])
    key=keys[0] if keys else None
    candidate=None
    if key:
        candidate=next((r for r in m.get("tonic_estimation",{}).get("candidates",[]) if r.get("pitch_class")==key["tonic"]),None)
    pc=PITCH_NAMES[pitch_class(sa)] if sa and math.isfinite(sa) and sa>0 else None
    harmonic=key["tonic"] if key else None
    relation=(PITCH_NAMES.index(pc)-PITCH_NAMES.index(harmonic))%12 if pc in PITCH_NAMES and harmonic in PITCH_NAMES else None
    # A separate tonal center hypothesis, not a silent reassignment of Sa.
    disagreement=relation not in (None,0)
    return dict(method="dual_tonal_centers_v175",melodic_sa_hz=sa,melodic_pitch_class=pc,
                melodic_sa_source=m.get("sa_source"),harmonic_key=key,harmonic_key_candidates=keys,
                harmonic_candidate_sa_hz=candidate.get("sa_hz") if candidate else None,
                harmonic_candidate_raga_hypotheses=candidate.get("scale_hypotheses",[]) if candidate else [],
                melodic_minus_harmonic_semitones=relation,
                center_disagreement=disagreement,
                status="competing_tonal_centers" if disagreement else "centers_agree" if relation==0 else "insufficient_evidence",
                interpretation="harmonic_key_hypothesis" if route["route"]=="harmonic" and key else "separate_melodic_and_harmonic_hypotheses",
                key_margin=round(key["harmony_context_score"]-keys[1]["harmony_context_score"],4) if key and len(keys)>1 else None,
                confirmed=False,original_sa_preserved=True,
                limitation="Harmonic key and melodic Sa need not coincide. No forced tonic modification; key templates are uncalibrated.")
