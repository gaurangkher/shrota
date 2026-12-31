"""Audit pilot inputs and packets, and score recall on sparsely annotated phrases."""
import csv
import json
import platform
import sys
import importlib.metadata
from pathlib import Path

from reviewer_page import render
from adapter import MODES, label_id
from pilot import ROOT, bench
from shrota.phrase_model import pattern_label


def audit(out):
    metadata = bench.load(ROOT / "datasets/saraga-v16-full/corpus/manifest.json")
    by_mbid = {r["mbid"]: r for r in metadata["recordings"]}
    sources = bench.load(out / "private/sources.json")
    annotations = {}
    for row in sources:
        a, b = row["start_s"], row["end_s"]
        annotations[row["id"]] = [dict(label=label_id(p["notes"]), start_s=p["start_s"]-a, end_s=p["end_s"]-a)
                                  for p in by_mbid[row["mbid"]]["annotations"].get("phrases", [])
                                  if a <= p["start_s"] and p["end_s"] <= b and pattern_label(p.get("notes"))]
    correct = {}
    for mode in MODES:
        dest = out / "runs" / mode
        rows = bench.readl(dest / "inputs.jsonl")
        for r in rows:
            assert set(r) == ({"id","questions"} | ({"audio"} if mode != "metadata" else set())
                              | ({"metadata"} if mode != "audio" else set()))
            assert all(set(q) == {"id","question"} for q in r["questions"])
        pred = bench.indexed(bench.readl(dest / "predictions.jsonl"))
        assert set(pred) == set(annotations)
        for p in pred.values():
            assert all(i in {e["id"] for e in p["evidence"]} for a in p["answers"] for i in a["evidence_ids"])
            if mode == "no_phrases":
                assert "phrases" not in p["perception"]
            if mode == "no_rhythm":
                assert not {"taal","sam_s","tempo_bpm"}.intersection(p["perception"])
            if mode == "no_retrieval":
                assert all("cycle_reference" not in e["detail"] for e in p["evidence"])
        correct[mode] = sum(bench.label_events(gold, pred[rid]["perception"].get("phrases", []), .25)
                            for rid, gold in annotations.items())
    packets = bench.readl(out/"review/review_packets.jsonl")
    key = bench.indexed(bench.readl(out/"private/packets/PRIVATE_blind_key.jsonl"), "candidate_id")
    assert len(packets) == len(key) == len(annotations)*4
    for p in packets:
        rid = p["recording_id"]
        assert key[p["candidate_id"]]["recording_id"] == rid
        assert p["audio"] == f"audio/{rid}.wav"
        assert "system" not in json.dumps(p).lower().split('"')
        assert not any(token in json.dumps(p).lower() for token in ["llama3", "ollama", "shrota", "no_retrieval", "no_phrases"])
    for path in (out/"review").glob("*.csv"):
        with path.open() as f:
            rows = list(csv.DictReader(f))
        assert {r["candidate_id"] for r in rows} == set(key)
        assert all(not any(v for k,v in r.items() if k != "candidate_id") for r in rows)
    render(out/"review")
    total = sum(map(len,annotations.values()))
    ollama_manifest = Path.home()/".ollama/models/manifests/registry.ollama.ai/library/llama3.1/8b"
    import torchcrepe
    assets = Path(torchcrepe.__file__).parent/"assets/tiny.pth"
    environment = dict(python=sys.version, machine=platform.machine(), platform=platform.platform(),
                       packages={k:importlib.metadata.version(k) for k in ("numpy","torch","torchcrepe")},
                       ollama_manifest_sha256=bench.sha(ollama_manifest), crepe_tiny_sha256=bench.sha(assets))
    bench.dump(out/"results/pilot-audit.json",dict(environment=environment, systems=len(MODES), recordings=len(annotations),
               review_candidates=len(packets), sparse_phrase_recall=dict(tolerance_s=.25, annotated_phrases=total,
               recordings_with_annotations=sum(bool(g) for g in annotations.values()), matched=correct),
               note="Only known, fully contained supported labels enter phrase recall. Unmarked intervals have unknown status."))


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())
