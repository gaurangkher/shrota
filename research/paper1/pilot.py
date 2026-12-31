"""Prepare and run the local 60-second Saraga validation pilot with the supplied bench.py."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import sys

import numpy as np
from adapter import ALIASES, LLM, MODES, label_id

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "artifacts/shrota-paper1-experiments"
sys.path.insert(0, str(ARCHIVE))
import bench

QUESTIONS = {"raga": "Which raga is performed?", "taal": "Which named taal is supported?",
             "count": "How many matras are in the rhythmic cycle here? Answer with an integer."}


def prepare(out):
    pitch_dir = ROOT / "datasets/saraga-v16-full/corpus"
    drums = ROOT / "datasets/saraga-rhythm-hindustani-full"
    scores = bench.load(pitch_dir / "manifest.json")
    corpus = bench.load(drums / "manifest.json")
    pitch_rows = {r["mbid"]: r for r in scores["recordings"]}
    source = ROOT / "datasets/saraga-audio/saraga1.5_hindustani"
    paths = {bench.load(p)["mbid"]: p for p in source.rglob("*.json")}
    for name in ("features", "audio", "private"):
        (out / name).mkdir(parents=True, exist_ok=True)
    rows, inventory = [], []
    for drum in sorted(corpus["recordings"], key=lambda r: r["mbid"]):
        if drum["split"] != "validation":
            continue
        mbid = drum["mbid"]
        rid = "r" + hashlib.sha256(mbid.encode()).hexdigest()[:12]
        p = pitch_rows[mbid]
        path = paths[mbid]
        metadata = bench.load(path)
        audio = next(f for f in (path.with_suffix(".mp3"), path.with_suffix(".mp3.mp3")) if f.exists())
        if bench.sha(audio) != drum["recording_sha256"] or bench.sha(drums / drum["feature_file"]) != drum["feature_sha256"]:
            raise ValueError("Source identity mismatch")
        start = int((drum["duration_s"] - 60) // 2)
        end = start + 60
        clip = out / "audio" / (rid + ".wav")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-n", "-ss", str(start), "-i", str(audio),
                        "-t", "60", "-map_metadata", "-1", "-ac", "1", "-ar", "12000", str(clip)], check=True)
        with np.load(pitch_dir / p["file"], allow_pickle=False) as data:
            t = data["times"]
            mask = (t >= start) & (t < end)
            np.savez(out / "features" / (rid + "-pitch.npz"), times=t[mask]-start, hz=data["hz"][mask])
        with np.load(drums / drum["feature_file"], allow_pickle=False) as data:
            t = data["time_s"]
            mask = (t >= start) & (t < end)
            np.savez(out / "features" / (rid + "-rhythm.npz"), time_s=t[mask]-start, onset_flux=data["onset_flux"][mask])
        ref = dict.fromkeys(bench.TASKS)
        ragas = metadata["raags"]
        if len(ragas) == 1:
            name = ragas[0]["common_name"]
            ref["raga"] = ALIASES.get(name, name)
        taals = drum["recording_taal_labels"]
        segments = [s for s in drum["tempo_segments"] if s["start_s"] <= start and s["end_s"] >= end and s["matras_per_minute"]]
        count = None
        if len(segments) == 1:
            seg = segments[0]
            ref["tempo_bpm"] = seg["matras_per_minute"]
            count = seg["matras_per_cycle"]
            if len(taals) == 1:
                ref["taal"] = ALIASES.get(taals[0], taals[0])
            times = p["annotations"].get("sama", [])
            if times and times[0] <= start and times[-1] >= end:
                ref["sam_s"] = [v-start for v in times if start <= v < end]
        # Sparse phrase annotations cannot establish exhaustive coverage for event precision.
        targets = {"raga": ref["raga"], "taal": ref["taal"], "count": str(int(count)) if count else None}
        qs = [{"id": k, "question": QUESTIONS[k], "accepted_answers": [v]} for k, v in targets.items() if v is not None]
        rows.append(dict(id=rid, audio=str(clip), split="dev", reference=ref, questions=qs,
                         artist_ids=[a["artist"]["mbid"] for a in metadata["artists"]],
                         composition_id=sorted(w["mbid"] for w in metadata["works"]),
                         source_group=metadata["release"][0]["mbid"], annotation_source=corpus["doi"],
                         license=corpus["license"], public_metadata={"tradition": "Hindustani", "duration_seconds": 60}))
        inventory.append(dict(id=rid, mbid=mbid, start_s=start, end_s=end, audio_sha256=drum["recording_sha256"],
                              clip_sha256=bench.sha(clip), feature_sha256=drum["feature_sha256"],
                              pitch_file_sha256=bench.sha(pitch_dir / p["file"])))
    if not rows:
        raise ValueError("Empty validation cohort")
    bench.writel(out / "private/manifest.jsonl", rows)
    bench.dump(out / "private/sources.json", inventory)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = prepare(out)
    cfg = bench.load(ARCHIVE / "templates/config.json")
    code = Path(__file__).with_name("adapter.py").resolve()
    for mode in MODES:
        cfg["systems"][mode] = {"version": bench.sha(code) + ("/" + LLM if mode in ("features","metadata") else ""),
                                "command": [sys.executable, str(code), "{mode}", "{input}", "{output}", str(out/"features")]}
    bench.dump(out / "config.json", cfg)
    bench.execute(cfg, rows, out / "runs")
    bench.evaluate(rows, out/"runs", out/"results", cfg["tolerances"], 42)
    # D compares the four B systems. Never put the decoding key in the reviewer directory.
    stage = out/"private/blinding"
    for mode in ("full", "audio", "metadata", "features"):
        (stage/mode).mkdir(parents=True)
        (stage/mode/"predictions.jsonl").symlink_to(out/"runs"/mode/"predictions.jsonl")
    review = out/"review"
    seed = secrets.randbits(64)
    bench.blind(rows, stage, out/"private/packets", seed)
    review.mkdir()
    packets = bench.readl(out/"private/packets/review_packets.jsonl")
    for row in packets:
        row["audio"] = "audio/" + Path(row["audio"]).name
    bench.writel(review/"review_packets.jsonl", packets)
    shutil.copytree(out/"audio", review/"audio")
    for i in (1, 2):
        shutil.copy(out/"private/packets/ratings.csv", review/f"reviewer-{i}.csv")
    shutil.copy(ARCHIVE/"templates/EXPERT_RUBRIC.md", review/"rubric.md")
    keys = bench.readl(out/"private/packets/PRIVATE_blind_key.jsonl")
    assert len(set(k["candidate_id"] for k in keys)) == len(packets) == 4*len(rows)
    assert all((review/r["audio"]).is_file() for r in packets)
    bench.dump(out/"private/provenance.json", dict(seed=seed, commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                   checksums={str(p.relative_to(ROOT)):bench.sha(p) for p in [code, Path(__file__).resolve(), ARCHIVE/"bench.py",
                   *[ROOT/"models"/name for name in ("raga-hmd-v16.json","rhythm-saraga-v18.json","rhythm-window-60s.json","phrase-pipeline-v173.json",
                   "taal-v193-hindustani-r1.json","sam-v192-hindustani/model.json")]]}))


if __name__ == "__main__":
    main()
