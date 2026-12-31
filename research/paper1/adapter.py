"""Local Paper 1 pilot adapters. Read only the inputs assigned to a mode."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
from shrota import audio, phrase_pipeline, pretrained, raga_model
from shrota.melody import NOTES, tonic_candidates
from shrota.rhythm import CYCLES
from shrota import music_knowledge, rhythm_learning, rhythm_window, sam_model, taal_model

MODEL = Path(__file__).resolve().parents[2] / "models"
LLM = "llama3.1:8b"
MODES = ("metadata", "audio", "features", "full", "no_phrases", "no_rhythm", "no_retrieval", "no_verification")
ALIASES = {"Bageshree": "Bageshri", "Miya malhar": "Miyan Malhar", "Bhairabi": "Bhairavi",
           "Bhimpalas": "Bhimpalasi", "Bhimapalās": "Bhimpalasi", "Dhanī": "Dhani",
           "Jhaptaal": "Jhaptal", "Keherwa": "Keharwa"}


def label_id(label):
    return hashlib.sha256(label.encode()).hexdigest()[:20]


def local_llm(questions, observations):
    prompt = ("Answer each question using the supplied observations. Return null if unsupported. "
              "Use short canonical names or integers as strings. Give one concise assessment of evidence. "
              "Questions: " + json.dumps(questions) + "\nObservations: " + json.dumps(observations))
    fields = {q["id"]: {"type": ["string", "null"]} for q in questions}
    fields["assessment"] = {"type": "string"}
    payload = {"model": LLM, "prompt": prompt, "stream": False,
               "options": {"temperature": 0, "seed": 42, "num_predict": 220},
               "format": {"type": "object", "properties": fields, "required": list(fields)}}
    request = urllib.request.Request("http://127.0.0.1:11543/api/generate",
                                     data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        raw = json.load(response)
    if not raw["done"] or raw.get("done_reason") == "length":
        raise ValueError("Incomplete local model response")
    return json.loads(raw["response"])


def observations(pitch):
    voiced = pitch[pitch > 0]
    if len(voiced) < 100:
        return None, {}
    sa = tonic_candidates(voiced)[0]["hz"]
    bins = np.rint(12 * np.log2(voiced / sa)).astype(int) % 12
    hist = np.bincount(bins, minlength=12) / len(voiced)
    histogram = {s: round(float(x), 3) for s, x in zip(NOTES, hist)}
    return sa, histogram


def select_taal(candidates, acoustic_count, mode):
    """Adapt thresholded multilabel outputs to the pilot's single-hypothesis question."""
    names = [ALIASES.get(c["label"].title(), c["label"].title()) for c in candidates]
    if not names:
        return None, "no_passing_candidate"
    if len(names) == 1:
        return names[0], "sole_passing_candidate"
    if mode == "no_verification":
        return names[0], "leading_unverified_candidate"
    if acoustic_count is not None and mode != "no_retrieval":
        compatible = [name for name in names if name in CYCLES.get(int(acoustic_count), [])]
        if len(compatible) == 1:
            return compatible[0], "cycle_count_agreement"
    return None, "unresolved_multiple_candidates"


def predict(row, mode, feature_dir):
    questions = row["questions"]
    evidence = []
    perception = {}
    values = {}
    support = {}

    def cite(detail):
        token = f"e{len(evidence)+1}"
        evidence.append({"id": token, "detail": detail})
        return token

    if mode == "metadata":
        if "audio" in row:
            raise ValueError("Metadata-only input contains audio")
        obs = row["metadata"]
        model_output = local_llm(questions, obs)
        ref = cite(obs)
    else:
        if mode == "audio":
            if "metadata" in row:
                raise ValueError("Audio-only input contains metadata")
            import torch
            torch.set_num_threads(2)
            wave = audio.decode(row["audio"])
            pitch = pretrained.crepe_track(wave, model="tiny")
            clock = .04 + np.arange(len(pitch)) * .01
        else:
            with np.load(feature_dir / (row["id"] + "-pitch.npz"), allow_pickle=False) as data:
                pitch, clock = data["hz"], data["times"]
        sa, histogram = observations(pitch)
        perception["tonic_hz"] = sa
        pitch_ref = cite({"estimated_tonic_hz": sa, "swara_fractions": histogram})
        if mode == "features":
            with np.load(feature_dir / (row["id"] + "-rhythm.npz"), allow_pickle=False) as data:
                from shrota.rhythm_joint import pulse_candidates
                pulse = pulse_candidates(data["onset_flux"])
            obs = dict(metadata=row["metadata"], **evidence[0]["detail"],
                       pulse_candidates_bpm=[p["bpm"] for p in pulse[:3]])
            ref = cite(obs)
            model_output = local_llm(questions, obs)
        elif mode == "audio":
            if sa:
                feats, _ = raga_model.recording_features(clock, pitch, sa)
                if feats is not None:
                    ranks = raga_model.rank_features(feats, raga_model.load_model(MODEL / "raga-hmd-v16.json"))
                    values["raga"] = ranks[0]["raga"]
                    support["raga"] = [pitch_ref, cite({"ranked_ragas": [x["raga"] for x in ranks[:3]]})]
            rhythm_report = {"melody": {"contour": {"hz": pitch.tolist(), "first_s": .04, "hop_s": .01}}}
            rhythm_out = rhythm_learning.apply(rhythm_report, MODEL / "rhythm-saraga-v18.json", "indian_classical")
            if rhythm_out["windows"]:
                top = rhythm_out["windows"][0]["candidates"][0]
                values["count"] = str(top["matras_per_cycle"])
                perception["tempo_bpm"] = float(top["matras_per_minute"])
                support["count"] = [cite({"pitch_event_cycle_count": values["count"], "matras_per_minute": perception["tempo_bpm"]})]
        else:
            report = {"melody": {"sa_hz": sa, "contour": {"hz": raga_model.resample(clock, pitch).tolist(),
                                                          "first_s": 0., "hop_s": .02}}}
            hits = {}
            if mode != "no_phrases" and sa:
                result = phrase_pipeline.apply_model(report, MODEL / "phrase-pipeline-v173.json")
                perception["phrases"] = [dict(start_s=p["start_s"], end_s=p["end_s"], label=label_id(p["swara_pattern"]))
                                         for p in result["decoded_phrases"]]
                hits = {ALIASES.get(x["raga"], x["raga"]): x["score"] for x in result["raga_context"]["ranking"]}
            if sa:
                features, windows = raga_model.recording_features(clock, pitch, sa)
                if features is not None:
                    model = raga_model.load_model(MODEL / "raga-hmd-v16.json")
                    ranked = raga_model.rank_features(features, model)
                    leader = ranked[0]["raga"]
                    votes = Counter(raga_model.rank_features(f, model)[0]["raga"] for _, _, f in windows)
                    replicated = len(windows) >= 2 and votes[leader] > len(windows) / 2
                    phrase_leaders = [name for name, score in hits.items() if score == max(hits.values())]
                    corroborated = phrase_leaders == [leader]
                    why = cite({"ranked_ragas": [c["raga"] for c in ranked[:3]],
                                "window_wins": dict(votes), "usable_windows": len(windows),
                                "phrase_leaders": phrase_leaders,
                                "decision": "window_majority" if replicated else
                                            "phrase_agreement" if corroborated else "uncorroborated"})
                    if replicated or corroborated or mode == "no_verification":
                        values["raga"], support["raga"] = leader, [pitch_ref, why]
            if mode != "no_rhythm":
                with np.load(feature_dir / (row["id"] + "-rhythm.npz"), allow_pickle=False) as data:
                    flux, times = data["onset_flux"], data["time_s"]
                model = json.loads((MODEL / "taal-v193-hindustani-r1.json").read_text())
                candidates = taal_model.infer_recording(flux, model, culture="hindustani", source="demucs_drums")["candidates"]
                count_model = json.loads((MODEL / "rhythm-window-60s.json").read_text())
                estimate = rhythm_window.infer(flux, count_model)
                if estimate is not None:
                    perception["tempo_bpm"] = estimate["matras_per_minute"]
                    values["count"] = str(estimate["count"])
                    support["count"] = [cite({"drum_window_estimate": estimate})]
                selected, reason = select_taal(candidates, values.get("count"), mode)
                why = cite({"threshold_passing_candidates": candidates, "decision": reason})
                if selected:
                    values["taal"] = selected
                    support["taal"] = [why]
                    if reason == "cycle_count_agreement":
                        support["taal"] += support["count"]
                        support["taal"].append(cite({"cycle_reference": selected, "matras": int(values["count"])}))
                # Fixed accent baseline from the stored validation threshold.
                cutoff = json.loads((MODEL / "sam-v192-hindustani/model.json").read_text())["validation"]["accent"]["threshold"]
                perception["sam_s"] = times[sam_model.peaks(sam_model.accent_scores(flux), cutoff)].tolist()
            if mode != "no_retrieval" and values.get("raga"):
                cards = music_knowledge.retrieve(music_knowledge.builtins(), values["raga"], limit=1)
                if cards and cards[0]["title"].casefold() == values["raga"].casefold():
                    card = cards[0]
                    cite({"reference_title": card["title"], "kind": card["source_kind"],
                          "reference_scope": "Context for the candidate; recording identity remains uncertain."})
            if mode != "no_retrieval" and values.get("taal") and "count" not in values:
                for count, names in CYCLES.items():
                    if values["taal"] in names:
                        values["count"] = str(count)
                        support["count"] = support["taal"] + [cite({"cycle_reference": values["taal"], "matras": count})]
    if mode in ("metadata", "features"):
        values = {q["id"]: model_output[q["id"]] for q in questions}
        values = {k: None if v is None or str(v).strip().casefold() in
                  {"", "null", "unknown", "insufficient evidence", "undetermined", "none"} else v
                  for k, v in values.items()}
        support = {k: [ref] for k, v in values.items() if v is not None}
        analysis = model_output["assessment"]
    else:
        claims = [f"The leading {k} hypothesis is {v}." for k, v in values.items() if k in ("raga", "taal")]
        if values.get("count"):
            claims.append(f"The estimated cycle has {values['count']} matras.")
        if not values.get("raga"):
            claims.append("The pitch evidence leaves the raga unresolved.")
        if not values.get("taal"):
            claims.append("The rhythmic evidence leaves the named taal unresolved.")
        analysis = " ".join(claims)
    for k in ("raga", "taal"):
        if values.get(k):
            raw = str(values[k]).strip()
            values[k] = ALIASES.get(raw, raw)
            perception[k] = values[k]
    return {"id": row["id"], "perception": perception, "analysis": analysis, "evidence": evidence,
            "answers": [{"id": q["id"], "answer": values.get(q["id"]), "evidence_ids": support.get(q["id"], [])}
                        for q in questions]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=MODES)
    for name in ("inputs", "output", "features"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.inputs.open() as src, args.output.open("x") as dest:
        for line in src:
            dest.write(json.dumps(predict(json.loads(line), args.mode, args.features), allow_nan=False) + "\n")
