"""Replay musical interpretation from saved contours without model inference."""
import copy
import json
from pathlib import Path

import numpy as np

from . import assess
from .audio import RATE, decode
from .evidence import transitions
from .harmony import harmony
from .melody import melody
from .musical import enrich_melody, mark_hypotheses
from .rhythm import interpret_pulse
from .percussion import percussion_evidence
from .evidence import band_onsets
from .provenance import sha256_file
from .p1 import enrich_contour, audio_evidence
from .raga_grammar import attach_grammar, grammar_timeline
from .tonic import interpret_tonic


def reassess_report(path, sa_hz=None, harmony_audio=None, *, inherit_manual_sa=True, vocal_stem=None, drum_stem=None, tonic_strategy="joint", tonic_model=None, tonic_ranker=None, percussion_v19=False):
    source = json.loads(Path(path).read_text())
    try:
        contour = source["melody"]["contour"]
        duration = float(source["duration_s"])
        if contour["hop_s"] != .01 or contour["first_s"] != .04:
            raise ValueError("Expected Shrota's 10 ms contour beginning at 40 ms")
        hz = np.array([0 if f is None else f for f in contour["hz"]], dtype=float)
    except (KeyError, TypeError) as exc:
        raise ValueError("Report needs a saved --contour and valid duration") from exc
    if not len(hz) or not np.isfinite(hz).all() or (hz<0).any() or (hz>1100).any() or abs(len(hz)*.01-duration)>.12:
        raise ValueError("Invalid contour frequencies or duration")
    if sa_hz is not None and not 50<=sa_hz<=1000:
        raise ValueError("Sa must be between 50 and 1000 Hz")
    old_m = source["melody"]
    if inherit_manual_sa and sa_hz is None and old_m.get("sa_source") == "manual":
        sa_hz = old_m["sa_hz"]
    out = copy.deepcopy(source)
    out["schema_version"] = 8
    out.pop("reference_bank",None)
    out.pop("temporal_raga",None)
    out.pop("advanced_analysis",None)
    out.pop("rhythmic_structure",None)
    out.pop("analysis_profile",None)
    r = interpret_pulse(out["rhythm"])
    if harmony_audio:
        recorded_hash = source.get("source_sha256")
        if recorded_hash and sha256_file(harmony_audio) != recorded_hash:
            raise ValueError("Supplied audio does not match the recorded SHA-256 fingerprint")
        audio = decode(harmony_audio)
        if abs(len(audio)/RATE-duration)>.1:
            raise ValueError("Harmony audio duration does not match the report")
        out["harmony"] = harmony(audio,"mix_reassessment")
        if not out.get("percussion"):
            out["percussion"] = percussion_evidence(band_onsets(audio),r,"mix_reassessment_proxy")
    m = interpret_tonic(hz,sa_hz,evidence=old_m.get("tonic_evidence"),
                        harmony=out.get("harmony"),strategy=tonic_strategy,model_path=tonic_model,tonic_ranker=tonic_ranker)
    m["contour"] = contour
    out["melody"] = m
    separated = source.get("analysis_quality",{}).get("isolated_stems",False)
    q = assess(m,r,duration,separated)
    for key in ("separation","pitch_tracker","isolated_stems","invalid_frames_rejected","crepe_model"):
        if key in source.get("analysis_quality",{}):
            q[key] = source["analysis_quality"][key]
    out["analysis_quality"] = q
    for section in out.get("sections", []):
        start,end = section["start_s"],section["end_s"]
        sl = slice(round(start*100),round(end*100))
        local = enrich_melody(melody(hz[sl],m["sa_hz"],start),hz[sl],start)
        if m["sa_hz"]:
            local["sa_source"] = "global"
        beat = interpret_pulse(section["rhythm"])
        quality = assess(local,beat,end-start,separated)
        if "Ambiguous tonic" in q["warnings"]:
            local["raga_candidates"] = []
            mark_hypotheses(local,quality["warnings"]+["Ambiguous global tonic"])
            quality["warnings"].append("Ambiguous global tonic")
            quality["melodic_status"] = "quality_limited"
            quality["status"] = "insufficient_evidence"
        attach_grammar(local,hz[sl],start,shared_tonic=bool(m["sa_hz"]))
        local.pop("notes")
        section.update(melody=local,quality=quality)
    out["pulse_level_changes"] = transitions(out.get("sections",[]))
    enrich_contour(m,hz)
    attach_grammar(m,hz)
    out["raga_grammar_timeline"]=grammar_timeline(out.get("sections",[]))
    def aligned(stem):
        if not stem: return None
        x=decode(stem)
        if abs(len(x)/RATE-duration)>.1:raise ValueError("Stem duration does not match report")
        return x
    lead,drums=aligned(vocal_stem),aligned(drum_stem)
    if drums is not None:
        out["percussion"]=percussion_evidence(band_onsets(drums),r,"user_supplied_drums_stem")
    if percussion_v19:
        from .percussion_v19 import analyze_signal
        if drums is not None:
            out["percussion_v19"]=analyze_signal(drums,"user_supplied_drums")
            out["percussion_v19"]["stem_sha256"]=sha256_file(drum_stem)
            out["percussion_v19"]["stem_identity_check"]="duration_only_user_attested_alignment"
        elif "percussion_v19" not in out:
            raise ValueError("V19 requires stored continuous evidence or --drum-stem on reassessment")
    elif drums is not None:
        # New percussion evidence invalidates an inherited continuous analysis.
        out.pop("percussion_v19",None)
    audio_evidence(out,lead,drums,hz)
    out["reassessment"] = dict(source_report=Path(path).name,
        source_schema=source.get("schema_version"),
        vocal_stem=Path(vocal_stem).name if vocal_stem else None,
        drum_stem=Path(drum_stem).name if drum_stem else None,
        stem_identity_check="duration_only_user_supplied_aligned_stems" if vocal_stem or drum_stem else None, pitch_and_rhythm_extraction_reused=True,
        harmony_audio=Path(harmony_audio).name if harmony_audio else None,
        audio_identity_check=("sha256" if source.get("source_sha256") else "duration_only") if harmony_audio else None,
        limitations="Stored frequencies are quantized to 0.01 Hz; no new pitch tracking or source separation. Optional audio provides mix-level harmony and, when missing, onset accent profiles, not separated stems.")
    return out
