import copy
import json
from pathlib import Path
import tempfile
import unittest

from shrota import rhythm_benchmark as rb, benchmark_p0 as p0


class V196(unittest.TestCase):
    def test_context_labels(self):
        s=dict(start_s=0,end_s=10,kind="taal",theka="reviewer pattern label",laya="madhya",
               matras_per_cycle=8,taal="Keharwa",tali_s=[1.,5.],khali_s=[3.,7.],complete_events=["tali_s","khali_s"])
        self.assertEqual(p0.validate_extended({"rhythm_segments":[s]},10)["rhythm_segments"][0],s)
        native=dict(start_s=0,end_s=10,kind="taal",published_beats_per_cycle=32,subdivisions=4,bpm=100,pulse_unit="beat")
        self.assertEqual(p0.validate_extended({"rhythm_segments":[native]},10)["rhythm_segments"][0],native)
        with self.assertRaises(ValueError):p0.validate_extended({"rhythm_segments":[dict(native,matras_per_cycle=8)]},10)
        with self.assertRaises(ValueError):p0.validate_extended({"rhythm_segments":[dict(s,kind="meter")]},10)

    def test_frozen_independent_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);digest="1"*64
            report=dict(source_sha256=digest,duration_s=10.,rhythm_v195=dict(version="19.5",status="parallel_phase_hypotheses",
                standalone_sam_candidates_s=[1.,2.,3.,5.],phase_chains=[{"observed_anchors_s":[1.,3.,5.]}],
                cycle_hypotheses=[dict(start_s=1.,end_s=3.,count_hypothesis="8",native_rate={"matras_per_minute":240.})]))
            rpath=p/"report.json";rpath.write_text(json.dumps(report))
            song=dict(id="song",domain="fusion",group="artist",split="blind_test",development_exposed=False,
                      recording_sha256=digest,report="report.json",status="pending_review")
            source=dict(version=1,benchmark_protocol="p0",songs=[song]);manifest=p/"manifest.json";manifest.write_text(json.dumps(source))
            exp=p/"exposure.json";exp.write_text(json.dumps({"recordings":[{"recording_sha256":"2"*64}]}))
            frozen=p/"frozen.json"
            with self.assertRaisesRegex(ValueError,"manual exposure"):rb.freeze(manifest,"blind_test",[exp],frozen)
            exp.write_text(json.dumps({"recordings":[{"recording_sha256":digest}]}))
            with self.assertRaisesRegex(ValueError,"unseen"):rb.freeze(manifest,"blind_test",[exp],frozen,True)
            exp.write_text(json.dumps({"recordings":[{"recording_sha256":"2"*64}]}))
            rb.freeze(manifest,"blind_test",[exp],frozen,True)
            self.assertEqual(rb.evaluate(manifest,frozen)["reviewed"],0)
            ann=dict(rhythm_segments=[dict(start_s=0,end_s=6,kind="taal",sam_s=[1.,3.,5.],
                complete_events=["sam_s"],matras_per_cycle=8,bpm=240.,pulse_unit="matra")])
            song.update(status="reviewed",annotation=ann,consensus=dict(curator="c",rationale="agreed",
                reviewers=[dict(reviewer=i,review_sha256=i,review_method="listening",annotation=ann) for i in ("a","b")]))
            manifest.write_text(json.dumps(source))
            result=rb.evaluate(manifest,frozen);overall=result["overall"]
            self.assertEqual(result["reviewed"],1)
            self.assertEqual(overall["sam"]["v195_phase"]["by_tolerance_ms"]["70"]["f1"],1.)
            self.assertAlmostEqual(overall["sam"]["v195_standalone"]["by_tolerance_ms"]["70"]["f1"],6/7)
            self.assertEqual(overall["cycle_pairs"]["matched"],1)
            self.assertEqual(overall["cycle_count"]["accuracy"],1.)
            self.assertIsNone(overall["sam"]["acoustic_accent"]["by_tolerance_ms"]["70"]["precision"])
            rpath.write_text(json.dumps(report)+"\n")
            with self.assertRaisesRegex(ValueError,"changed"):rb.evaluate(manifest,frozen)

    def test_incomplete_reference_not_scored(self):
        p=dict(methods={k:dict(available=True,times_s=[1.],reason="test") for k in rb.METHODS},cycle_hypotheses=[])
        row=rb.score_record({"id":"a","group":"g","domain":"film_series"},{"rhythm_segments":[{"start_s":0,"end_s":4,"kind":"taal","sam_s":[1.]}]},p)
        self.assertEqual(rb.summarize([row])["sam"]["v195_phase"]["recordings_with_complete_sam"],0)
