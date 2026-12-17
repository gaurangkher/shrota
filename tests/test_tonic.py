import json
import tempfile
from pathlib import Path
import unittest
import numpy as np

from shrota import assess
from shrota.melody import melody
from shrota.tonic import joint_tonic, interpret_tonic, cents_distance
from shrota.reanalysis import reassess_report

def contour(sa,steps):
    return np.repeat(sa*2**(np.array(steps)/12),50)

def sources(sa):
    return {n:dict(coverage=.8,candidates=[dict(hz=sa,relative_support=1.)])
            for n in ("bass","accompaniment")}

def rhythm():
    return dict(bpm=None,pulse_candidates=[],cycle_candidates=[])

class JointTonicTests(unittest.TestCase):
    def test_dominant_non_tonic_corrected_by_stems(self):
        # Deliberately bias melody toward Ni; Sa is present in other stems.
        for sa in (137.4,164.8,205.3):
            h=contour(sa,[0,2,4,6,7,9]+[11]*8)
            self.assertGreater(cents_distance(melody(h,None)["sa_hz"],sa),50)
            joint=joint_tonic(h,sources(sa))
            self.assertEqual(len(joint["candidates"]),12)
            self.assertEqual(len({c["pitch_class"] for c in joint["candidates"]}),12)
            self.assertLess(cents_distance(joint["selected_sa_hz"],sa),15)
            self.assertFalse(joint["confirmed"])

    def test_ambiguity_withholds_raga_candidates(self):
        # Balanced tritone: neither pitch alone establishes Sa.
        h=contour(164.8,[0,6]*8)
        m=interpret_tonic(h)
        self.assertEqual(m["tonic_estimation"]["status"],"ambiguous")
        q=assess(m,rhythm(),len(h)/100,True)
        self.assertIn("Ambiguous tonic",q["warnings"])
        self.assertFalse(q["raga_confirmed"])
        self.assertFalse(m["raga_candidates"])

    def test_sparse_and_manual(self):
        result=joint_tonic(np.zeros(400))
        self.assertIsNone(result["selected_sa_hz"])
        self.assertEqual(result["status"],"insufficient_pitch")
        h=contour(164.8,[0,2,4,6,7,9,11,0])
        m=interpret_tonic(h,220,evidence=sources(164.8))
        self.assertEqual(m["sa_hz"],220)
        self.assertEqual(m["sa_source"],"manual")
        self.assertEqual(m["tonic_estimation"]["status"],"manual")

    def test_reestimate_manual_and_sections(self):
        h=contour(164.8,[0,2,4,6,7,9]+[11]*8)
        duration=len(h)/100
        original=dict(schema_version=8,file="test.wav",duration_s=duration,
                      melody=dict(sa_source="manual",sa_hz=155,
                          contour=dict(first_s=.04,hop_s=.01,hz=h.tolist()),
                          tonic_evidence=sources(164.8)),analysis_quality=dict(isolated_stems=True),
                      rhythm=rhythm(),sections=[dict(start_s=0,end_s=duration,rhythm=rhythm())])
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"report.json";p.write_text(json.dumps(original))
            self.assertEqual(reassess_report(p)["melody"]["sa_hz"],155)
            report=reassess_report(p,inherit_manual_sa=False)
            m=report["melody"]
            self.assertLess(cents_distance(m["sa_hz"],164.8),15)
            self.assertEqual(m["sa_source"],"estimated_joint")
            self.assertEqual(report["sections"][0]["melody"]["sa_hz"],m["sa_hz"])
            self.assertEqual(m["contour"],original["melody"]["contour"])
            json.dumps(report,allow_nan=False)
