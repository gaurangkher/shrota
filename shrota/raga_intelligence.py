"""V19.7: conservative, explainable raga relationship hypotheses.

Compose existing Sa-relative measurements and model outputs. No model fitting,
new audio reconstruction, search, or promotion of previous candidate labels.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from .melody import NOTES, SCALES
from .grammar_profiles import PROFILES
from .temporal import FAMILIES

VERSION = "19.7"
LIMITATION = ("Heuristic synthesis of a limited Hindustani catalogue, not a validated identity "
              "classifier. Musical cues share the same contour and may be correlated. A missing "
              "motif is not a violation; open-set abstention is not proof of an unknown raga. "
              "No strict or named raga, genre, influence or transition is confirmed.")


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def fraction(v):
    return float(v) if number(v) and 0 <= v <= 1 else None


def count(v):
    return v if type(v) is int and v >= 0 else 0


def span(row, duration=None):
    a, b = row.get("start_s"), row.get("end_s")
    if not number(a) or not number(b) or not 0 <= a < b:
        return None
    if number(duration) and (b > duration + .02 or a >= duration):
        return None
    return dict(start_s=a, end_s=min(b, duration) if number(duration) else b)


def spans(rows, duration):
    # Repeated template matches within the same passage are correlated.
    valid = sorted([v for row in rows if (v := span(row, duration))],
                   key=lambda v:(v["end_s"], v["start_s"]))
    kept = []
    for v in valid:
        if not kept or v["start_s"] >= kept[-1]["end_s"]:
            kept.append(v)
    return kept[:12]


def cue(kind, source, detail, metrics, intervals=None):
    out = dict(kind=kind, source=source, detail=detail, metrics=metrics, confirmed=False)
    if intervals:
        out["intervals"] = intervals
    return out


def direction_observations(m):
    """Read measured stable note transitions; never bridge >160 ms or infer notes."""
    directions = dict(ascending={}, descending={})
    for a, b in zip(m.get("notes", []), m.get("notes", [])[1:]):
        x, y = a.get("swara"), b.get("swara")
        oa, ob = a.get("octave"), b.get("octave")
        sa, sb = span(a), span(b)
        if (x not in NOTES or y not in NOTES or type(oa) is not int or type(ob) is not int
            or not sa or not sb or sa["end_s"]-sa["start_s"] < .10-1e-6 or sb["end_s"]-sb["start_s"] < .10-1e-6
            or not -.0001 <= sb["start_s"]-sa["end_s"] <= .1601):
            continue
        delta = 12*(ob-oa)+NOTES.index(y)-NOTES.index(x)
        if not delta:
            continue
        d = directions["ascending" if delta > 0 else "descending"]
        d[(x, y)] = d.get((x, y), 0)+1
    return directions


def direction_fit(observed, profile):
    """Aroha/avaroha inventory context, not a normative transition grammar."""
    out = {}
    for kind, field in (("ascending","aroha"), ("descending","avaroha")):
        inventory = set(profile[field]) & set(NOTES)
        total = sum(observed[kind].values())
        consistent = sum(n for (a,b),n in observed[kind].items() if a in inventory and b in inventory)
        out[kind] = dict(observed_transitions=total, inventory_compatible=consistent,
                         compatibility_fraction=round(consistent/total,4) if total else None)
    return out


def related(a, b):
    if a == b:
        return False
    return any(a in group and b in group for group in FAMILIES.values()) or (
        a in SCALES and b in SCALES and set(SCALES[a]) == set(SCALES[b]))


def temporal_influences(report):
    """Count distinct nonoverlapping positive windows; no inference across unknown gaps."""
    windows = report.get("temporal_raga",{}).get("windows",[])
    duration = report.get("duration_s")
    by_label = defaultdict(list)
    for i,w in enumerate(windows):
        label = w.get("preferred")
        bounds = span(w,duration)
        if (not isinstance(label,str) or not label or not bounds or w.get("status") != "local_hypothesis"):
            continue
        # A locally preferred class without distinctive phrase evidence does not
        # establish an independent influence (e.g. a closed-set window rank).
        if not any(g.get("raga") == label and g.get("distinctive_patterns") and count(g.get("phrase_count"))
                   for g in w.get("grammar",[])):
            continue
        by_label[label].append(dict(bounds, source=f"/temporal_raga/windows/{i}"))
    # On older reports use disjoint measured sections as a fallback, retaining
    # only a unique distinctive scale-compatible grammatical candidate.
    if not windows:
        for i,s in enumerate(report.get("sections",[])):
            bounds = span(s,duration)
            if not bounds:
                continue
            strong = []
            for j,c in enumerate(s.get("melody",{}).get("raga_hypotheses",[])):
                p = c.get("phrase_evidence",{})
                fit = fraction(c.get("scale",{}).get("duration_fit"))
                degree = fraction(c.get("scale",{}).get("degree_support"))
                if (isinstance(c.get("name"),str) and not c.get("quality_blockers") and fit is not None and fit >= .85
                    and degree is not None and degree >= .70 and count(p.get("exact_count")) >= 2 and p.get("distinctive_in_catalog")):
                    strong.append((j,c["name"]))
            if len(strong) == 1:
                j,label = strong[0]
                by_label[label].append(dict(bounds, source=f"/sections/{i}/melody/raga_hypotheses/{j}"))
    result = []
    for name,rows in sorted(by_label.items()):
        disjoint = []
        for w in sorted(rows,key=lambda x:(x["end_s"],x["start_s"])):
            if not disjoint or w["start_s"] >= disjoint[-1]["end_s"]:
                disjoint.append(w)
        if len(disjoint) >= 2:
            result.append(dict(raga=name, windows=disjoint, window_count=len(disjoint), confirmed=False))
    # Distinct labels must have nonoverlapping support from both sides; same
    # scale/family labels cannot establish multiple influences here.
    pairs = []
    for i,a in enumerate(result):
        for b in result[i+1:]:
            if related(a["raga"],b["raga"]):
                continue
            aw = a["windows"]; bw = b["windows"]
            if all(min(x["end_s"],y["end_s"]) <= max(x["start_s"],y["start_s"]) for x in aw for y in bw):
                pairs.append([a["raga"],b["raga"]])
    return result,pairs


def swara_hierarchy(m):
    """Descriptive measured prominence, never a vadi/samvadi estimate."""
    treatment=m.get("raga_grammar",{}).get("measurements",{}).get("swara_treatment",{})
    hist=m.get("swara_fraction",{})
    rows=[]
    for s in NOTES:
        t=treatment.get(s,{})
        if s not in hist and not t:
            continue
        row=dict(swara=s,observed_stable_fraction=fraction(hist.get(s)),
                 stable_seconds=t.get("stable_seconds") if number(t.get("stable_seconds")) and t["stable_seconds"]>=0 else None,
                 rest_candidates=count(t.get("rest_candidates")),
                 ornament_like_counts={k:count(v) for k,v in t.get("ornaments",{}).items()},
                 incoming={k:count(v) for k,v in t.get("incoming",{}).items()},
                 outgoing={k:count(v) for k,v in t.get("outgoing",{}).items()},confirmed=False)
        rows.append(row)
    rows.sort(key=lambda r:-(r["observed_stable_fraction"] or 0))
    return dict(measurements=rows,
                sources=[v for v,exists in (("/melody/swara_fraction",bool(hist)),
                    ("/melody/raga_grammar/measurements/swara_treatment",bool(treatment))) if exists],
                limitation="Prominence and rest candidates do not establish raga hierarchy or true nyas.")


def candidate_rows(report):
    m = report.get("melody",{})
    duration = report.get("duration_s")
    grammar = m.get("raga_grammar",{})
    profiles = {x["name"]:(i,x) for i,x in enumerate(grammar.get("profile_evidence",[])) if "name" in x}
    refs = {x["raga"]:(i,x) for i,x in enumerate(grammar.get("reference_evidence",{}).get("ragas",[])) if "raga" in x}
    comparisons = grammar.get("comparisons",[])
    learned = m.get("learned_raga",{})
    ranking = learned.get("ranking",[])
    context = m.get("phrase_pipeline",{}).get("raga_context",{})
    context_ranking = context.get("ranking",[])
    observed = direction_observations(m)
    hist = m.get("swara_fraction",{})
    rows = []
    for i,c in enumerate(m.get("raga_hypotheses",[])):
        name = c.get("name")
        if not isinstance(name,str) or not name:
            continue
        src = f"/melody/raga_hypotheses/{i}"
        positive, negative, limits = [], [], list(c.get("quality_blockers",[]))
        scale = c.get("scale",{})
        fit = fraction(scale.get("duration_fit")); degree = fraction(scale.get("degree_support"))
        outside = fraction(scale.get("outside_fraction"))
        compatible = fit is not None and degree is not None and fit >= .85 and degree >= .70 and not limits
        mass = sum(v for v in hist.values() if number(v) and v >= 0)
        out_notes = {s:round(v/mass,4) for s,v in hist.items() if name in SCALES and s not in SCALES[name]
                     and number(v) and v > 0 and mass}
        if compatible:
            positive.append(cue("scale_compatibility",src+"/scale","Observed stable-note duration and inventory coverage are compatible; not an identity cue.",
                                dict(duration_fit=fit,degree_support=degree)))
        if outside is not None and outside >= .08:
            negative.append(cue("outside_inventory",src+"/scale","Substantial stable pitch outside the catalogue inventory weakens a strict-form interpretation; variants or tonic error remain possible.",
                                dict(outside_fraction=outside,outside_swara_fractions=out_notes)))
        if not compatible:
            limits.append("insufficient_scale_or_upstream_quality")
        phrases = c.get("phrase_evidence",{})
        exact = count(phrases.get("exact_count")); distinctive = len(set(phrases.get("distinctive_in_catalog",[])))
        shared = len(set(phrases.get("shared_in_catalog",[])))
        exact_spans=spans(phrases.get("exact_examples",[]),duration)
        direction=None
        if exact:
            positive.append(cue("catalogue_phrase_matches",src+"/phrase_evidence",
                                "Directed template matches; distinctiveness is only within this incomplete catalogue.",
                                dict(exact_matches=exact,catalogue_distinctive_patterns=distinctive,shared_patterns=shared,nonoverlapping_examples=len(exact_spans)),
                                exact_spans))
        else:
            limits.append("no_observed_exact_template_match_not_a_violation")
        if not distinctive and exact:
            limits.append("shared_or_nondiscriminating_phrase_matches")
        if name in PROFILES:
            p = PROFILES[name]
            d = direction_fit(observed,p)
            direction=d
            total=sum(x["observed_transitions"] for x in d.values())
            congruent=sum(x["inventory_compatible"] for x in d.values())
            if total>=8:
                v=dict(d,total_transitions=total,profile_source=p["source"])
                if congruent/total >= .85:
                    positive.append(cue("directional_inventory_context","/melody/notes",
                                        "Ascending and descending stable-note pairs mostly fit the teaching-profile inventories; not a complete chalan grammar.",v))
                elif (total-congruent)>=4 and congruent/total<.70:
                    negative.append(cue("directional_inventory_tension","/melody/notes",
                                        "Repeated movement outside the directional teaching inventory weakens a strict reading; this is not a prohibited-transition rule.",v))
            else:
                limits.append("insufficient_directional_observations")
        else:
            limits.append("no_sourced_directional_profile")
        if name in profiles:
            j,p = profiles[name]; path=f"/melody/raga_grammar/profile_evidence/{j}"
            # Descriptive rest / emphasis evidence does not decide identity.
            emphasis = {k:fraction(v) for k,v in p.get("emphasis_fractions",{}).items() if k in ("vadi","samvadi")}
            rests=count(p.get("nyas_proxy_matches")); total=count(p.get("total_rest_proxies"))
            osc=count(p.get("oscillation_like_matches"))
            if count(p.get("phrase_hits")):
                positive.append(cue("teaching_profile_motif_matches",path,"Teaching-profile motif observations may overlap catalogue template matches.",
                                    dict(matches=count(p["phrase_hits"]),distinct_motifs=len(set(p.get("matched_motifs",[])))),
                                    spans(p.get("examples",[]),duration)))
            if any(v is not None and v>=.15 for v in emphasis.values()) or (rests>=2 and total and rests/total>=.5):
                positive.append(cue("swara_hierarchy_context",path,"Duration emphasis and rest proxies are compatible with some profile priorities; neither establishes vadi, samvadi or nyas.",
                                    dict(emphasis_fractions=emphasis,nyas_proxy_matches=rests,total_rest_proxies=total)))
            if osc>=3:
                positive.append(cue("ornament_context",path,"Oscillation-like observations on profile-associated swaras; true andolan and independent bouts are not confirmed.",
                                    dict(oscillation_like_matches=osc)))
        pair_support, pair_against = False, False
        for j,p in enumerate(comparisons):
            if name not in p.get("ragas",[]):
                continue
            pref=p.get("preferred"); status=p.get("status")
            if status=="positive_cue_hypothesis" and isinstance(pref,str) and pref in p["ragas"]:
                metrics=dict(preferred=pref,comparison_id=p.get("id"))
                path=f"/melody/raga_grammar/comparisons/{j}"
                if pref==name:
                    pair_support=True
                    positive.append(cue("related_raga_positive_cues",path,"Existing pairwise comparison found positive discriminating cues.",metrics))
                else:
                    pair_against=True
                    negative.append(cue("related_raga_competing_cues",path,"Existing pairwise comparison preferred another candidate; not categorical exclusion.",metrics))
            elif status=="contrasting_evidence":
                pair_against=True
                negative.append(cue("related_raga_conflicting_cues",f"/melody/raga_grammar/comparisons/{j}",
                                    "Pairwise comparison found contrasting positive cues, so it abstained.",dict(comparison_id=p.get("id"))))
        reference_support=False
        if name in refs:
            j,r=refs[name]
            if r.get("status")=="multi_recording_hypothesis":
                reference_support=True
                positive.append(cue("multi_recording_reference_hypothesis",f"/melody/raga_grammar/reference_evidence/ragas/{j}",
                                    "Existing independently labelled reference search matched multiple recordings; not a calibrated identity detector.",
                                    dict(matched_recordings=count(r.get("distinct_recordings_matched")),nonoverlapping_matches=count(r.get("nonoverlapping_query_matches"))),
                                    spans(r.get("examples",[]),duration)))
        if ranking and ranking[0].get("raga")==name:
            positive.append(cue("closed_set_sequence_rank","/melody/learned_raga/ranking/0","Top among the model's limited trained classes; no open-set guarantee.",
                                dict(rank=1)))
        if context_ranking and context_ranking[0].get("raga")==name:
            positive.append(cue("learned_phrase_context_rank","/melody/phrase_pipeline/raga_context/ranking/0",
                                "Top learned phrase-context class; sparse research annotations and predicted boundaries limit specificity.",dict(rank=1)))
        open_result=report.get("advanced_analysis",{}).get("open_raga",{})
        open_conflict=open_result.get("status")=="selective_hypothesis" and open_result.get("selected") not in (None,name)
        if open_conflict:
            negative.append(cue("open_set_competing_hypothesis","/advanced_analysis/open_raga",
                                "Existing open-set diagnostic selected a different hypothesis; not an independent test on this recording.",
                                dict(selected=open_result["selected"])))
        if learned.get("status")=="convergent_hypothesis" and learned.get("preferred") not in (None,name):
            negative.append(cue("convergent_sequence_competing_hypothesis","/melody/learned_raga",
                                "Existing sequence/grammar convergence preferred another candidate; not a proof of exclusion.",
                                dict(preferred=learned["preferred"])))
        strong=compatible and not pair_against and (distinctive>=1 and exact>=2 and len(exact_spans)>=2 or pair_support or reference_support)
        if pair_against:
            limits.append("related_raga_comparison_does_not_support_exact_selection")
        rows.append(dict(raga=name,source_rank=i+1,source=src,status="discriminating_hypothesis" if strong else
                         "scale_compatible" if compatible else "quality_limited",supported_by=positive,contradicted_by=negative,
                         limitations=sorted(set(limits)),metrics=dict(duration_fit=fit,degree_support=degree,
                             outside_fraction=outside,exact_matches=exact,nonoverlapping_exact_examples=len(exact_spans),distinctive_pattern_count=distinctive,
                             directional_inventory_fit=direction,pairwise_support=pair_support,reference_support=reference_support),
                         confirmed=False))
    return rows


def analyze(report):
    m=report.get("melody",{});quality=report.get("analysis_quality",{})
    advanced=report.get("advanced_analysis",{});route_info=advanced.get("framework",{})
    route=route_info.get("route","unresolved");open_result=advanced.get("open_raga",{})
    blockers=[]
    sa=m.get("sa_hz");tonic=m.get("tonic_estimation",{}).get("status")
    if (not number(sa) or sa<=0 or tonic in ("ambiguous","insufficient_pitch") or "Ambiguous tonic" in quality.get("warnings",[])):
        blockers.append("unstable_or_missing_sa")
    stable=fraction(quality.get("stable_fraction"))
    if stable is None or stable < .20:
        blockers.append("insufficient_stable_melody")
    if advanced.get("tonal_centers",{}).get("center_disagreement"):
        blockers.append("competing_tonal_centers")
    candidates=candidate_rows(report)
    credible=[r for r in candidates if r["status"]=="discriminating_hypothesis"]
    scales=[r for r in candidates if r["status"] != "quality_limited"]
    related_rows=[]
    for i,a in enumerate(scales):
        for b in scales[i+1:]:
            if related(a["raga"],b["raga"]):
                related_rows.append(dict(ragas=[a["raga"],b["raga"]],
                    same_inventory=set(SCALES.get(a["raga"],""))==set(SCALES.get(b["raga"],"")) if a["raga"] in SCALES and b["raga"] in SCALES else None,
                    status="multiple_positive_cues" if a in credible and b in credible else
                           "one_discriminating_hypothesis" if a in credible or b in credible else "not_discriminated",
                    sources=[a["source"],b["source"]],confirmed=False))
    timeline,pairs=temporal_influences(report)
    relationship="undetermined";selected=None;reasons=[]
    unknown_status=("open_set_hypothesis" if open_result.get("status")=="selective_hypothesis" else
                    "open_set_abstained" if open_result.get("status")=="abstain" and open_result.get("model") else "not_assessed")
    open_blockers=list(open_result.get("blockers",[]))
    if blockers:
        reasons.extend(blockers)
    elif pairs and route in ("indian_classical","fusion"):
        relationship="mixed_influence_hypothesis"
        reasons.append("distinct_nonoverlapping_repeated_local_hypotheses")
    elif route=="harmonic":
        relationship="scale_compatible_only" if scales else "undetermined"
        reasons.append("harmonic_route_does_not_establish_raga_intent")
    elif len(credible)==1:
        best=credible[0];name=best["raga"];metric=best["metrics"]
        # Any same-family positive candidate not specifically ruled in/out
        # remains an alternative; catalog incompleteness is never a negative.
        compet=[r["raga"] for r in scales if related(name,r["raga"])]
        open_agreement=open_result.get("status")=="selective_hypothesis" and open_result.get("selected")==name
        direction_support=any(v["kind"]=="directional_inventory_context" for v in best["supported_by"])
        if (route=="indian_classical" and not route_info.get("user_override") and open_agreement and metric["outside_fraction"] is not None
            and metric["outside_fraction"]<=.025 and metric["distinctive_pattern_count"]>=2 and metric["exact_matches"]>=3 and metric["nonoverlapping_exact_examples"]>=3
            and direction_support and not best["contradicted_by"] and (not compet or metric["pairwise_support"] or metric["reference_support"])):
            relationship="strict_raga_compatible_hypothesis";selected=name
            reasons.append("multiple_positive_cues_and_existing_open_set_agreement_not_performance_verification")
        else:
            relationship="raga_inspired_hypothesis"
            if not best["contradicted_by"] and not compet and unknown_status!="open_set_abstained" and (
                unknown_status=="not_assessed" or open_agreement):
                selected=name
            reasons.append("discriminating_acoustic_cues_without_strict_form_verification")
            if compet:reasons.append("related_candidates_remain_plausible")
    elif credible:
        relationship="scale_compatible_only"
        reasons.append("multiple_recording_level_cues_do_not_establish_mixed_influences")
    elif scales:
        relationship="scale_compatible_only"
        reasons.append("no_discriminating_raga_evidence")
    else:
        reasons.append("no_quality_supported_catalogue_candidate")
    return dict(version=VERSION,relationship=relationship,status="abstained" if selected is None else "hypothesis_only",
                selected_raga=selected,framework=route,reasons=reasons,quality_blockers=blockers,
                unknown_raga_status=unknown_status,open_set_blockers=open_blockers,
                unknown_raga_confirmed=False,raga_confirmed=False,strict_raga_confirmed=False,confirmed=False,
                candidates=candidates,swara_hierarchy=swara_hierarchy(m),related_raga_comparisons=related_rows,temporal_influences=timeline,
                temporally_distinct_influence_pairs=pairs,limitations=LIMITATION,
                source_dependencies=["/melody/raga_hypotheses","/melody/raga_grammar","/advanced_analysis","/temporal_raga","/sections"])


def apply(report):
    result=analyze(report)
    report["raga_intelligence_v197"]=result
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("-o","--output",required=True,type=Path)
    a=p.parse_args()
    try:
        r=json.loads(a.report.read_text())
        apply(r)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open("x") as f:json.dump(r,f,indent=2,allow_nan=False);f.write("\n")
    except (OSError,ValueError,KeyError) as exc:p.error(str(exc))


if __name__=="__main__":main()
