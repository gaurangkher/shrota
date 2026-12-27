import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from shrota.annotator import ReviewStore, sha, validate_annotation
from shrota.benchmark_p0 import evaluate, export_consensus, event_counts, inventory
from shrota.percussion_corpus import prepare, targets


class P0Tests(unittest.TestCase):
    def test_event_counts_and_targets(self):
        self.assertEqual(event_counts([1,1.2],[1.1],.25),(1,2,1))
        times=np.array([.1,1.,1.1,2.,3.])
        ann={"rhythm_segments":[{"start_s":0,"end_s":3,"kind":"taal","sam_s":[1.,2.8],
                                 "beats_s":[.1],"complete_events":["sam_s"]}]}
        y,seg,meta=targets(times,ann)
        self.assertEqual(y[:,0].tolist(),[0,1,0,0,-1])
        self.assertEqual(y[:,2].tolist(),[1,-1,-1,-1,-1])
        self.assertEqual(meta[0]["reference_counts"]["sam_s"],{"total":2,"matched_transients":1})
        self.assertEqual(seg[-1],-1)

    def test_validation(self):
        with self.assertRaises(ValueError):validate_annotation({"raga_applicability":"not_applicable","ragas":["Yaman"]},20)
        for segment in (
            {"kind":"taal","sam_s":[2,1]},
            {"kind":"meter","sam_s":[1]},
            {"kind":"taal","sam_s":[10]},
            {"kind":"taal","bpm":60},
            {"kind":"taal","complete_events":["sam_s"]},
        ):
            with self.assertRaises(ValueError):
                validate_annotation({"rhythm_segments":[dict(start_s=0,end_s=10,**segment)]},20)
        valid=validate_annotation({"framework":"harmonic","raga_applicability":"not_applicable","key":{"tonic":"Db","mode":"major"}},20)
        self.assertEqual(valid["key"]["tonic"],"Db")

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root); audio=p/"song.mp3";audio.write_bytes(b"test fixture, not audio")
            digest=sha(audio)
            report={"source_sha256":digest,"duration_s":10,"analysis_quality":{"isolated_stems":True,"separation":"demucs"},
                    "tabla":{"strokes":[{"time_s":t,"features":[1.]*36} for t in [1.,2.,3.,4.]]},
                    "advanced_analysis":{"framework":{"automatic_route":"harmonic"},"open_raga":{"selected":"Yaman"}}}
            (p/"report.json").write_text(json.dumps(report))
            song=dict(id="one",title="One",domain="fusion",group="artist",split="blind_test",development_exposed=False,
                      status="pending_review",audio_file="song.mp3",report="report.json",recording_sha256=digest,
                      training_rights="authorized",rights_basis="test fixture")
            data=dict(version=1,benchmark_protocol="p0",songs=[song])
            m=p/"m.json";m.write_text(json.dumps(data))
            self.assertEqual(evaluate(m)["reviewed"],0)
            s=ReviewStore(m,p,p/"reviews");self.assertTrue(s.queue()[0]["ready"])
            ann={"framework":"fusion","raga_applicability":"not_applicable",
                 "rhythm_segments":[{"start_s":0,"end_s":10,"kind":"taal","matras_per_cycle":8,"taal":"Keharwa",
                                      "sam_s":[1.,3.],"complete_events":["sam_s"]}]}
            for reviewer in ("a","b"):
                s.submit(dict(id="one",reviewer=reviewer,review_method="fixture",blind=True,recording_sha256=digest,annotation=ann))
            choice={"one":{"reviewers":["a","b"],"curator":"c","rationale":"fixture","annotation":ann}}
            with self.assertRaises(ValueError):s.export(choice,p/"old.json")
            with self.assertRaises(ValueError):
                export_consensus(s,{"one":dict(choice["one"],reviewers=["a","a"])},p/"bad.json")
            with self.assertRaises(ValueError):
                export_consensus(s,{"one":dict(choice["one"],annotation=dict(ann,framework="harmonic"))},p/"bad.json")
            gold=export_consensus(s,choice,p/"gold.json")
            metrics=evaluate(gold)["by_domain"]["all"]
            self.assertEqual(metrics["non_raga_false_acceptance"]["fraction"],1)
            self.assertEqual(metrics["sam_s_recall"]["fraction"],0)
            self.assertIsNone(metrics["sam_s_precision"]["fraction"])
            corpus=prepare(gold,p,p/"corpus",p/"reviews")
            self.assertEqual(corpus["by_split"]["blind_test"]["sam_positive"],2)
            self.assertFalse(corpus["minimum_split_gate_met"])
            self.assertFalse(corpus["recordings"][0]["training_eligible"])
            # No diagnostic or non-reviewed input becomes training data.
            pending=prepare(m,p,p/"pending",p/"reviews")
            self.assertEqual(pending["recordings"],[])
            data["songs"].append(dict(song,id="two",split="train",recording_sha256="b"))
            with self.assertRaises(ValueError):inventory(data)
