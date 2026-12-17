import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from shrota.tonic_model import features, DIM, rank
from shrota.grammar_profiles import PROFILES, offsets, evidence
from shrota.melody import melody, SCALES, NOTES
from shrota.temporal import persistent_changes, attach_temporal
from shrota.song_benchmark import evaluate

class V11Tests(unittest.TestCase):
    def test_tonic_equivariance(self):
        h=np.repeat(164.8*2**(np.array([0,2,4,7,9,7,4,2,0])/12),50)
        x=features(h)
        self.assertEqual(x.shape,(12,DIM))
        # One semitone transposition rotates the candidate rows.
        np.testing.assert_allclose(np.roll(x,1,axis=0),features(h*2**(1/12)),atol=.03)
        self.assertIsNone(features(np.zeros(100)))
    def test_grammar_catalogue(self):
        for name,p in PROFILES.items():
            self.assertTrue(p["source"].startswith("https://"))
            for motif in p["pakad"]:
                self.assertTrue(all(NOTES[x%12] in SCALES[name] for x in offsets(motif)),name)
        self.assertEqual(offsets("N, R G S'"),(-1,2,4,12))
        h=np.repeat(196*2**(np.array([-1,2,4,6,7,9,11,12])/12),20)
        rows=evidence(melody(h,196),{})
        self.assertGreater(next(r for r in rows if r["name"]=="Yaman")["phrase_hits"],0)
    def test_persistence_and_uncertainty(self):
        def windows(labels):
            return [dict(start_s=i*10,end_s=i*10+20,center_s=i*10+10,preferred=r) for i,r in enumerate(labels)]
        self.assertFalse(persistent_changes(windows(["A","A","B","A","A"]))["transition_hypotheses"])
        t=persistent_changes(windows(["A","A",None,"B","B"]))
        self.assertTrue(t["multiple_raga_hypothesis"])
        self.assertEqual(t["transition_hypotheses"][0]["boundary_interval_s"],[20,40])
        self.assertFalse(t["confirmed"])
        report=dict(melody=dict(sa_hz=196,tonic_estimation=dict(status="ambiguous")),duration_s=60)
        self.assertEqual(attach_temporal(report)["temporal_raga"]["status"],"insufficient_tonic_or_contour")
    def test_synthetic_transition_end_to_end(self):
        a=np.tile(np.repeat(196*2**(np.array([-4,-2,0,3,5,10,8,5,3,0])/12),40),15)
        b=np.tile(np.repeat(196*2**(np.array([0,1,4,5,8,7,11,12,4,5,1,0])/12),40),13)
        h=np.r_[a,b]
        report=dict(duration_s=len(h)/100,melody=dict(sa_hz=196,contour=dict(first_s=.04,hop_s=.01,hz=h.tolist())))
        temporal=attach_temporal(report)["temporal_raga"]
        change=temporal["transition_hypotheses"][0]
        self.assertEqual((change["from_raga"],change["to_raga"]),("Malkauns","Bhairav"))
        self.assertLessEqual(change["boundary_interval_s"][0],len(a)/100)
        self.assertGreaterEqual(change["boundary_interval_s"][1],len(a)/100)
        self.assertFalse(change["confirmed"])
    def test_independent_review_required(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);b=p/"b.json";r=p/"report.json"
            r.write_text(json.dumps(dict(source_sha256="x",melody=dict(sa_hz=196,raga_hypotheses=[dict(name="Yaman",heuristic_rank_score=.9)]))))
            entry=dict(id="a",domain="ghazal",status="pending_review",documentary_raga_lead=["Yaman"],report="report.json")
            def save():b.write_text(json.dumps(dict(version=1,songs=[entry])))
            save();self.assertEqual(evaluate(b)["reviewed"],0)
            entry.update(status="reviewed",reviewer="Independent",review_method="Listening and transcription",recording_sha256="bad",annotation=dict(ragas=["Yaman"],sa_hz=196))
            save()
            with self.assertRaisesRegex(ValueError,"hash mismatch"):evaluate(b)
            entry["recording_sha256"]="x";save();out=evaluate(b)
            self.assertEqual(out["by_domain"]["ghazal"]["grammar_top1"]["correct"],1)
