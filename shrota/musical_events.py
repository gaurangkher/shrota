"""V20: normalize existing timed detector evidence into a typed event timeline.

No detections are rerun. Raw pitch/lyric sequences are deliberately not copied.
"""
from collections import Counter
import hashlib
import json
import math
import re


VERSION = "20"
LIMITATIONS = [
    "Projection of existing report hypotheses; no new listening, source separation or detections.",
    "Source time windows may overlap, reuse inputs or contain alternate hypotheses; events are not independent observations.",
    "Raw detector scores are not calibrated probabilities. No musical label is confirmed by this layer.",
    "Lyric timing is user-supplied or proposed; no automatic verified word recognizer, instrument identity, semantic form or expressive intention detector.",
    "No raw pitch contours, swara sequences, decoded motifs or lyrics are emitted as events.",
]
DOMAINS = {
    "melodic_observation": "melodic", "melodic_phrase_hypothesis": "melodic",
    "raga_window": "melodic", "raga_transition": "melodic",
    "tonal_window": "tonal", "ornament_hypothesis": "expressive",
    "pitch_gesture": "expressive", "chord_window": "harmonic",
    "structural_window": "structural", "rhythm_section": "structural",
    "pulse_window": "rhythmic", "cycle_window": "rhythmic", "pulse_change": "rhythmic",
    "sam_candidate": "rhythmic", "phase_anchor": "rhythmic",
    "cycle_hypothesis": "rhythmic", "tempo_change": "rhythmic",
    "vocal_segment": "vocal", "percussion_attack": "instrumental", "lyric_span": "lyric",
}


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def object_or_empty(x):
    return x if isinstance(x, dict) else {}


def rows(x):
    return x if isinstance(x, list) else []


def clean(x):
    """Allow JSON scalar/list/dict feature values, replacing nonfinite numbers."""
    if isinstance(x, (str, bool)) or x is None:
        return x
    if finite(x):
        return x
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if isinstance(k, str)}
    return None


def fields(row, *keys):
    return {k: clean(row[k]) for k in keys if k in row}


def choices(items, *keys):
    return [fields(x, *keys) for x in rows(items) if isinstance(x, dict)]


def detector_version(report, source):
    version = source.get("version")
    if isinstance(version, (int, str)) and not isinstance(version, bool):
        return str(version)
    version = report.get("schema_version")
    # Report schema is not a detector implementation version.
    return f"unversioned/report-schema-{version}" if isinstance(version, (str, int)) else "unversioned"


def scope_sha(report):
    v = report.get("source_sha256")
    return v.lower() if isinstance(v, str) and re.fullmatch("[0-9a-fA-F]{64}", v) else None


def compact_features(x):
    # These derived descriptions must not be converted to calibrated confidence scores.
    return fields(x, "kind", "span_cents", "directional_change_cents", "change_cents",
                  "reversals", "reversal_rate_hz")


def build(report):
    """Return canonical timeline; validate evidence boundaries before projection."""
    if not isinstance(report, dict):
        raise ValueError("Expected a Shrota report object")
    duration = report.get("duration_s")
    if not finite(duration) or duration <= 0:
        raise ValueError("V20 needs a positive finite recording duration")
    digest = scope_sha(report)
    events, invalid = [], Counter()
    def emit(kind, source, locator, root, start, end, features=None,
             alternatives=None, certainty="hypothesis_only"):
        if (not finite(start) or not finite(end) or not 0 <= start <= end <= duration):
            invalid[kind] += 1
            return
        material = [VERSION, digest or "report_local_unverified", kind, locator,
                    float(start), float(end)]
        ident = "ev_" + hashlib.sha256(json.dumps(material, separators=(",", ":")).encode()).hexdigest()[:24]
        ev = dict(id=ident, kind=kind, start_s=float(start), end_s=float(end),
                  source=source, source_locator=locator, detector_version=detector_version(report,root),
                  features=clean(features or {}), confidence=None, confidence_kind="uncalibrated_or_unavailable",
                  certainty=certainty, alternatives=clean(alternatives or []), confirmed=False)
        if root.get("research_only") is True:
            ev["research_only"] = True
        ev["source_provenance"] = fields(root,"model_sha256","bundle_sha256","license","method","source")
        events.append(ev)

    def timed(kind, source, locator, root, row, **kw):
        emit(kind, source, locator, root, row.get("start_s"), row.get("end_s"), **kw)

    lyric=object_or_empty(report.get("lyric_alignment_v22"))
    if lyric.get("version")=="22" and lyric.get("recording_sha256")==report.get("source_sha256"):
        for i,row in enumerate(rows(lyric.get("spans"))):
            if not isinstance(row,dict):continue
            pr=object_or_empty(row.get("provenance"))
            timed("lyric_span","lyric_alignment_v22",f"/lyric_alignment_v22/spans/{i}",lyric,row,
                  features={"token_id":row.get("token_id"),"line_id":row.get("line_id"),"provenance":pr,"status":row.get("status")},
                  certainty="reviewed_timing" if pr.get("reviewed") is True and pr.get("timing_verified") is True else "hypothesis_only")

    m = object_or_empty(report.get("melody"))
    for i,row in enumerate(rows(m.get("notes"))):
        if not isinstance(row, dict): continue
        # Region timing only, not a note transcription. Swara/frequency remain in the input.
        timed("melodic_observation", "melody.notes", f"/melody/notes/{i}", m, row,
              features={"measurement":"stable_pitch_region"}, certainty="estimated_measurement")
    for i,group in enumerate(rows(m.get("phrase_observations"))):
        if not isinstance(group, dict): continue
        for j,hit in enumerate(rows(group.get("hits"))):
            if not isinstance(hit, dict): continue
            f = dict(raga=clean(group.get("name")), method="catalogue_pattern_match")
            if isinstance(hit.get("pattern"),str) and hit["pattern"]:
                f["motif_class_id"]="motif_"+hashlib.sha256(hit["pattern"].encode()).hexdigest()[:20]
            timed("melodic_phrase_hypothesis","melody.phrase_observations",
                  f"/melody/phrase_observations/{i}/hits/{j}",m,hit,features=f)
    pipe = object_or_empty(m.get("phrase_pipeline"))
    for i,row in enumerate(rows(pipe.get("boundary_proposals"))):
        if isinstance(row, dict):
            timed("melodic_phrase_hypothesis","melody.phrase_pipeline",
                  f"/melody/phrase_pipeline/boundary_proposals/{i}",pipe,row,
                  features={"method":"learned_boundary_proposal"})
    learned = object_or_empty(m.get("learned_phrases"))
    for i,row in enumerate(rows(learned.get("windows"))):
        if not isinstance(row,dict) or not row.get("accepted"):continue
        timed("melodic_phrase_hypothesis","melody.learned_phrases",
              f"/melody/learned_phrases/windows/{i}",learned,row,
              features={**fields(row,"margin","accepted"),"method":"learned_window_match"},
              alternatives=choices(row.get("candidates"),"distance"))
    ornaments = object_or_empty(m.get("ornaments"))
    for i,row in enumerate(rows(ornaments.get("events"))):
        if isinstance(row,dict):
            f=compact_features(row)
            if "kind" in f:f["ornament_kind"]=f.pop("kind")
            timed("ornament_hypothesis","melody.ornaments",f"/melody/ornaments/events/{i}",
                  ornaments,row,features=f)
    gestures = object_or_empty(m.get("pitch_gestures"))
    for k in ("glide_examples","oscillation_examples"):
        for i,row in enumerate(rows(gestures.get(k))):
            if isinstance(row,dict):
                timed("pitch_gesture","melody.pitch_gestures",f"/melody/pitch_gestures/{k}/{i}",
                      gestures,row,features={"gesture_kind":k.removesuffix("_examples"),**compact_features(row)},
                      certainty="estimated_measurement")
    for i,row in enumerate(rows(report.get("sections"))):
        if not isinstance(row,dict):continue
        f=object_or_empty(row.get("melody"))
        quality=object_or_empty(row.get("quality"))
        timed("structural_window","sections",f"/sections/{i}",report,row,
              features={"section_kind":"analysis_window",**fields(quality,"status","warnings")},
              certainty="analysis_partition")
        if finite(f.get("sa_hz")) and f["sa_hz"]>0:
            timed("tonal_window","sections",f"/sections/{i}/melody",report,row,
                  features=fields(f,"sa_hz","sa_source","pitched_fraction"),certainty="estimated_measurement")

    temporal = object_or_empty(report.get("temporal_raga"))
    for i,row in enumerate(rows(temporal.get("windows"))):
        if not isinstance(row,dict):continue
        alt=[{**x,"score_kind":"grammar_heuristic"} for x in choices(row.get("grammar"),"raga","score","phrase_count")]
        alt += [{**x,"score_kind":"learned_uncalibrated"} for x in choices(row.get("learned"),"raga","score")]
        timed("raga_window","temporal_raga",f"/temporal_raga/windows/{i}",temporal,row,
              features=fields(row,"preferred","family_hypothesis","status","voiced_fraction","stable_fraction"),
              alternatives=alt)
    for i,row in enumerate(rows(temporal.get("transition_hypotheses"))):
        if not isinstance(row,dict):continue
        b=rows(row.get("boundary_interval_s"))
        if len(b)==2:
            emit("raga_transition","temporal_raga",f"/temporal_raga/transition_hypotheses/{i}",
                 temporal,b[0],b[1],fields(row,"from_raga","to_raga","before_windows","after_windows"))
        else:invalid["raga_transition"]+=1

    harmony=object_or_empty(report.get("harmony"))
    for i,row in enumerate(rows(harmony.get("chord_windows"))):
        if not isinstance(row,dict):continue
        timed("chord_window","harmony",f"/harmony/chord_windows/{i}",harmony,row,
              features={"chord_candidate":clean(row.get("chord")),**fields(row,"template_fit","margin"),
                        "acoustic_source":clean(harmony.get("source"))})
    vocal=object_or_empty(report.get("vocalists"))
    for i,row in enumerate(rows(vocal.get("segments"))):
        if not isinstance(row,dict):continue
        # No singer identity: clusters are anonymous acoustic groupings.
        timed("vocal_segment","vocalists",f"/vocalists/segments/{i}",vocal,row,
              features={"acoustic_cluster":clean(row.get("cluster")),
                        "identity_candidate_available":row.get("label") is not None})
    percussion=object_or_empty(report.get("tabla"))
    for i,row in enumerate(rows(percussion.get("strokes"))):
        if not isinstance(row,dict):continue
        emit("percussion_attack","tabla",f"/tabla/strokes/{i}",percussion,
             row.get("time_s"),row.get("time_s"),{"measurement":"detected_drum_transient",
             "stroke_label_candidate_available":row.get("label") is not None},certainty="estimated_measurement")

    v19=object_or_empty(report.get("percussion_v19"))
    for i,row in enumerate(rows(v19.get("windows"))):
        if not isinstance(row,dict):continue
        for k,kind in (("pulse_hypotheses","pulse_window"),("cycle_hypotheses","cycle_window")):
            alt=choices(row.get(k),"period_s","bpm","correlation","score","count_hypothesis","countings",
                        "candidate_count","pulse_count","cycle_count","alternative_countings")
            if alt:
                timed(kind,"percussion_v19",f"/percussion_v19/windows/{i}/{k}",v19,row,
                      features={"status":clean(row.get("status")),"acoustic_source":clean(v19.get("source"))},
                      alternatives=alt)
    structure=object_or_empty(report.get("rhythmic_structure"))
    for i,row in enumerate(rows(structure.get("tempo_track"))):
        if not isinstance(row,dict):continue
        timed("pulse_window","rhythmic_structure",f"/rhythmic_structure/tempo_track/{i}",structure,row,
              features={**fields(row,"representative_bpm","representative_support","ambiguous"),
                        "acoustic_source":clean(structure.get("source"))},
              alternatives=choices(row.get("candidates"),"bpm","support","autocorrelation"))
    for i,row in enumerate(rows(structure.get("tempo_changes"))):
        if not isinstance(row,dict):continue
        b=rows(row.get("boundary_interval_s"))
        if len(b)==2:
            emit("pulse_change","rhythmic_structure",f"/rhythmic_structure/tempo_changes/{i}",structure,
                 b[0],b[1],fields(row,"from_bpm","to_bpm","kind","ratio","related_alternative_ratio"))
        else:invalid["pulse_change"]+=1
    for i,row in enumerate(rows(report.get("pulse_level_changes"))):
        if isinstance(row,dict):
            emit("pulse_change","pulse_level_changes",f"/pulse_level_changes/{i}",report,
                 row.get("boundary_s"),row.get("boundary_s"),fields(row,"from_bpm","to_bpm","ratio","interpretation"))
    for i,row in enumerate(rows(structure.get("sections"))):
        if isinstance(row,dict):
            emit("rhythm_section","rhythmic_structure",f"/rhythmic_structure/sections/{i}",structure,
                 row.get("first_window_start_s"),row.get("last_window_end_s"),
                 fields(row,"anchor_period_s","top_periods_s","related_periods_s","status"))
    advanced=object_or_empty(report.get("advanced_analysis"))
    learned_rhythm=object_or_empty(advanced.get("learned_rhythm"))
    for i,row in enumerate(rows(learned_rhythm.get("windows"))):
        if not isinstance(row,dict):continue
        alt=choices(row.get("candidates"),"matras_per_minute","matras_per_cycle","cycle_period_s",
                    "score","compatible_taal_examples","named_taal_selected","laya_hypothesis")
        if alt:
            timed("cycle_window","advanced_analysis.learned_rhythm",
                  f"/advanced_analysis/learned_rhythm/windows/{i}",learned_rhythm,row,
                  features={"method":"pitch_event_cycle_hypothesis"}, alternatives=alt)
        # Its arbitrary predicted phase grid is not a set of observed sam events.
    meter=object_or_empty(advanced.get("western_meter"))
    for i,row in enumerate(rows(meter.get("windows"))):
        if not isinstance(row,dict):continue
        alt=choices(row.get("pulse_hypotheses"),"bpm","phase_concentration","beat_interval_s",
                    "autocorrelation_support","combined_support","ratio_to_ranked_pulse")
        if alt:
            timed("pulse_window","advanced_analysis.western_meter",
                  f"/advanced_analysis/western_meter/windows/{i}",meter,row,
                  features={"method":"exploratory_meter_pulse_hypothesis"},alternatives=alt)
    hybrid=object_or_empty(report.get("rhythm_v195"))
    for i,t in enumerate(rows(hybrid.get("standalone_sam_candidates_s"))):
        emit("sam_candidate","rhythm_v195",f"/rhythm_v195/standalone_sam_candidates_s/{i}",hybrid,t,t,
             {"method":"standalone_sam_detector"})
    for i,chain in enumerate(rows(hybrid.get("phase_chains"))):
        if not isinstance(chain,dict):continue
        for j,t in enumerate(rows(chain.get("observed_anchors_s"))):
            emit("phase_anchor","rhythm_v195",f"/rhythm_v195/phase_chains/{i}/observed_anchors_s/{j}",
                 hybrid,t,t,{"chain_index":i,"anchor_index":j})
    for i,row in enumerate(rows(hybrid.get("cycle_hypotheses"))):
        if not isinstance(row,dict):continue
        timed("cycle_hypothesis","rhythm_v195",f"/rhythm_v195/cycle_hypotheses/{i}",hybrid,row,
              features={**fields(row,"count_hypothesis","period_s","native_rate","phase_start","phase_end"),
                        "culture":clean(hybrid.get("culture"))})
    for i,row in enumerate(rows(hybrid.get("tempo_changes"))):
        if isinstance(row,dict):
            emit("tempo_change","rhythm_v195",f"/rhythm_v195/tempo_changes/{i}",hybrid,
                 row.get("time_s"),row.get("time_s"),fields(row,"kind","previous_count","next_count",
                 "previous_period_s","next_period_s"))

    events.sort(key=lambda e:(e["start_s"],e["end_s"],e["kind"],e["source_locator"]))
    count=Counter(e["kind"] for e in events)
    by_domain={}
    for domain in sorted(set(DOMAINS.values())|{"lyric"}):
        n=sum(count[k] for k,d in DOMAINS.items() if d==domain)
        by_domain[domain]={"event_count":n,"status":"projected_evidence" if n else "not_assessed_or_no_timed_evidence"}
    by_domain["instrumental"]["limitation"]="Percussion attack proxy only; no named instrument detection."
    by_domain["structural"]["limitation"]="Analysis partitions and rhythmic sections, not semantic musical form."
    by_domain["lyric"]["limitation"]="Only explicitly supplied V22 timing evidence; proposals are unverified."
    return dict(version=VERSION,recording_sha256=digest,recording_duration_s=float(duration),
                event_id_scope="recording_fingerprint" if digest else "report_local_unverified",
                events=events,counts_by_kind=dict(sorted(count.items())),coverage=by_domain,
                research_only=bool(object_or_empty(report.get("analysis_profile")).get("research_only") or
                                   any(e.get("research_only") for e in events)),
                invalid_timed_rows=dict(sorted(invalid.items())),limitations=list(LIMITATIONS))


def apply(report):
    """Attach V20 only; leave all prior report fields unchanged."""
    result=build(report)
    report["musical_events_v20"]=result
    return result
