"""Local audio analysis. All times in seconds."""
from pathlib import Path

import numpy as np

from .audio import RATE, decode, features
from .melody import melody
from .rhythm import rhythm, interpret_pulse
from .separation import stems
from .neural import track
from .pretrained import crepe_track
from .evidence import tonal_sources, band_onsets, cycle_evidence, transitions, tonal_bands
from .musical import enrich_melody, mark_hypotheses
from .harmony import harmony
from .percussion import percussion_evidence
from .provenance import sha256_file
from .p1 import enrich_contour, audio_evidence
from .raga_grammar import attach_grammar, grammar_timeline
from .tonic import interpret_tonic


def assess(m, r, duration, separated):
    stable = sum(n["end_s"]-n["start_s"] for n in m["notes"])
    low = sum(n["end_s"]-n["start_s"] for n in m["notes"] if n["median_hz"] < 110)
    warnings = []
    if m["pitched_fraction"] < .35 or stable < .2*duration:
        warnings.append("Sparse stable melody")
    if stable and low > .5*stable and not separated:
        warnings.append("Low register dominates, check bass leakage")
    ranked = m["tonic_candidates"]
    joint = m.get("tonic_estimation")
    if (joint and joint["status"] in ("ambiguous","insufficient_pitch")) or (not joint and len(ranked) > 1 and ranked[1]["relative_support"] >= .85):
        warnings.append("Ambiguous tonic")
    if warnings:
        m["raga_candidates"] = []
    blockers = list(warnings)
    if stable < 2 or sum(v >= .025 for v in m["swara_fraction"].values()) < 5:
        blockers.append("Insufficient stable swara diversity")
    mark_hypotheses(m, blockers)
    melodic_status = ("quality_limited" if blockers else
                      "hypotheses_only" if m.get("raga_hypotheses") else "insufficient_evidence")
    if not r["bpm"]:
        warnings.append("No clear pulse")
    elif len(r["pulse_candidates"]) > 1:
        warnings.append("Multiple pulse levels")
    if not m["raga_candidates"]:
        warnings.append("No supported raga candidate retained")
    if not r["cycle_candidates"]:
        warnings.append("Spectral recurrence detected; accent cycle and taal unconfirmed"
                        if r.get("spectral_cycle_evidence") else "No repeating accent cycle established")
    return dict(status="insufficient_evidence" if not m["raga_candidates"] or
                not r["cycle_candidates"] else "candidates_only",
                stable_fraction=round(stable/duration,4), warnings=warnings,
                melodic_status=melodic_status,
                rhythmic_status="cycle_hypotheses" if r["cycle_candidates"] or r.get("spectral_cycle_evidence") else
                    "pulse_only" if r["bpm"] else "insufficient_evidence",
                raga_confirmed=False, taal_confirmed=False)


def analyze(path, sa_hz=None, *, separation="hpss", stem_dir=None,
            tracker="auto", window_s=30, contour=False, crepe_model="full", progress=None,
            tonic_strategy="joint", tonic_model=None, tonic_ranker=None, percussion_v19=False):
    if sa_hz is not None and not 50 <= sa_hz <= 1000:
        raise ValueError("Sa must be between 50 and 1000 Hz")
    if tracker not in ("auto", "neural", "periodic", "crepe") or not isinstance(window_s,int) or window_s < 4:
        raise ValueError("Choose auto, neural, periodic or crepe and a window of at least 4 seconds")
    if crepe_model not in ("full", "tiny"):
        raise ValueError("CREPE model must be full or tiny")
    def announce(message):
        if progress:
            progress(message)
    announce("[1/6] Decoding audio")
    audio = decode(path)
    duration = len(audio)/RATE
    if stem_dir is not None:
        separation = "stems"
    extra = {}
    announce(f"[2/6] Source separation ({separation}); audio duration {duration:.1f}s")
    lead, drums = stems(path, audio, separation, stem_dir, extra)
    announce("[3/6] Source separation complete; measuring onsets and rhythm")
    hz, flux = features(lead, pitch_enabled=tracker != "crepe")
    if separation == "hpss":
        mix_hz, flux = features(audio)
    mix_rhythm = rhythm(flux)
    if separation != "mix":
        _, drum_flux = features(drums, pitch_enabled=False)
        if separation != "hpss" or not mix_rhythm["bpm"]:
            flux = drum_flux
    announce(f"[4/6] Pitch tracking ({tracker})")
    used = "periodic"
    if tracker == "neural" or (tracker == "auto" and np.mean(hz>0) < .55):
        neural = track(lead)
        if tracker == "auto":
            if separation == "hpss":
                hz = np.where(abs(hz-mix_hz) < .02*hz, hz, 0)
            hz = np.where(neural > 0, neural, hz)
            used = "hybrid"
        else:
            hz = neural
            used = "neural"
    if tracker == "crepe":
        hz = crepe_track(lead, model=crepe_model, progress=progress)
        used = "crepe"
    announce("[5/6] Pitch tracking complete; measuring melodic and tonal evidence")
    invalid = ~np.isfinite(hz) | (hz < 0) | (hz > 1100)
    hz[invalid] = 0
    r = rhythm(flux)
    separated = separation in ("stems", "demucs")
    source_hz = {name: features(signal)[0] for name,signal in extra.items()}
    if separation == "hpss":
        low, upper = tonal_bands(lead)
        tonic_evidence = tonal_sources(hz, features(low)[0],
                                            features(upper)[0], proxy=True)
    else:
        tonic_evidence = tonal_sources(hz, source_hz.get("bass"), source_hz.get("other"))
    harmony_evidence = harmony(extra.get("other", audio), "accompaniment_stem" if "other" in extra else "mix")
    m = interpret_tonic(hz,sa_hz,evidence=tonic_evidence,harmony=harmony_evidence,strategy=tonic_strategy,model_path=tonic_model,tonic_ranker=tonic_ranker)
    bands = band_onsets(drums)
    r["spectral_cycle_evidence"] = cycle_evidence(bands, r["pulse_candidates"])
    interpret_pulse(r)
    quality = assess(m, r, duration, separated)
    quality.update(invalid_frames_rejected=int(invalid.sum()), separation=separation,
                   pitch_tracker=used, isolated_stems=separated)
    if used == "crepe":
        quality["crepe_model"] = crepe_model
    report = dict(schema_version=8, file=Path(path).name, duration_s=round(duration,3),
                  source_sha256=sha256_file(path),
                  analysis_quality=quality, melody=m, rhythm=r, sections=[],
                  percussion=percussion_evidence(bands,r,"drums_stem" if separated else
                                                "hpss_percussive_proxy" if separation=="hpss" else "mix_proxy"),
                  harmony=harmony_evidence,
                  limitations=[
                      "Automatic Sa is a pitch-class hypothesis; joint scores are not calibrated confidence. Check against the recording.",
                      "HPSS separates harmonic and transient energy. Instruments can dominate.",
                      "Note sets and limited phrase matches cannot establish raga identity.",
                      "BPM bands approximate laya. Group boundaries do not verify theka or sam.",
                      "Window-level pulse changes alone cannot establish taal changes."])
    if separation == "hpss":
        r["percussive_estimate"] = rhythm(drum_flux)
    announce("[6/6] Analyzing time windows and rhythmic cycles")
    for start in range(0, len(hz), window_s*100):
        sl = slice(start, start+window_s*100)
        end = duration if sl.stop >= len(hz) else sl.stop/100
        local = enrich_melody(melody(hz[sl], m["sa_hz"], start/100), hz[sl], start/100)
        if m["sa_hz"]:
            local["sa_source"] = "global"
        beat = rhythm(flux[sl])
        beat["spectral_cycle_evidence"] = cycle_evidence(bands[sl],beat["pulse_candidates"])
        interpret_pulse(beat)
        if separation == "hpss":
            beat["percussive_estimate"] = rhythm(drum_flux[sl])
            beat["percussive_estimate"]["spectral_cycle_evidence"] = cycle_evidence(
                bands[sl], beat["percussive_estimate"]["pulse_candidates"])
        q = assess(local, beat, end-start/100, separated)
        if "Ambiguous tonic" in quality["warnings"]:
            local["raga_candidates"] = []
            mark_hypotheses(local, q["warnings"]+["Ambiguous global tonic"])
            q["warnings"].append("Ambiguous global tonic")
            q["status"] = "insufficient_evidence"
            q["melodic_status"] = "quality_limited"
        attach_grammar(local,hz[sl],start/100,shared_tonic=bool(m["sa_hz"]))
        local.pop("notes")
        report["sections"].append(dict(start_s=start/100, end_s=round(end,3),
                                       melody=local, rhythm=beat, quality=q))
    report["pulse_level_changes"] = transitions(report["sections"])
    announce("Measuring P1 ornaments, contour alignments and isolated-stem acoustic features")
    enrich_contour(m,hz)
    attach_grammar(m,hz)
    report["raga_grammar_timeline"]=grammar_timeline(report["sections"])
    audio_evidence(report,lead if separated else None,drums if separated else None,hz)
    if percussion_v19:
        from .percussion_v19 import analyze_signal
        announce("V19.1: measuring continuous percussion onsets and cycles")
        source = {"demucs":"demucs_drums","stems":"user_supplied_drums",
                  "hpss":"hpss_percussive_proxy","mix":"mix_proxy"}[separation]
        report["percussion_v19"] = analyze_signal(drums,source)
    if contour:
        m["contour"] = dict(first_s=.04, hop_s=.01,
                            hz=[round(float(f), 2) if f else None for f in hz])
    return report
