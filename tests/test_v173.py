import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from shrota import phrase_pipeline as p
from shrota import saraga


class PhrasePipelineTests(unittest.TestCase):
    def contour(self):
        # Numeric fixture: voiced/unvoiced pitch measurements, not audio.
        t=np.arange(250)*p.HOP
        h=np.zeros(len(t));h[25:75]=150;h[75:125]=150*2**(2/12);h[150:200]=150*2**(4/12)
        return t,h

    def test_clock_and_boundary_matching(self):
        t,h=self.contour();clock,pitch=p.uniform(t,h,150)
        self.assertTrue(np.isnan(pitch[:25]).all())
        grid,x=p.boundary_features(clock,pitch)
        self.assertEqual(x.shape,(len(grid),24))
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(p.match_points([1.,1.2],[1.1]),1)
        self.assertEqual(p.match_intervals([(1,3),(3,5)],[(1,3)]),1)
        self.assertEqual(p.match_intervals([(1,3)],[(0,1)]),0)
        with self.assertRaises(ValueError):p.uniform(t[::-1],h,150)

    def test_open_vocabulary_and_gap(self):
        _,h=self.contour();v=np.full(len(h),np.nan);mask=h>0;v[mask]=12*np.log2(h[mask]/150)
        self.assertEqual(p.decode(v,p.STABLE_BASELINE),"SRG")
        self.assertEqual(p.decode(v+5,p.STABLE_BASELINE),"mPD")
        self.assertEqual(p.edit_distance("SRG","SR"),1)
        self.assertEqual(p.edit_distance("SRG",""),3)
        self.assertEqual(p.decode(np.full(100,np.nan),p.STABLE_BASELINE),"")
        # Fit on symbolic labels of two artists, not a stored phrase vocabulary.
        sample=[dict(artist=a,label="SRG",errors=[0 if c==p.STABLE_BASELINE else 1 for c in p.CONFIGS]) for a in ("a","b")]
        self.assertEqual(p.decoder_fit(sample),p.STABLE_BASELINE)

    def test_raga_training_support(self):
        phrases=[dict(artist="a",raga="One",label="SRG"),dict(artist="b",raga="One",label="SRG"),
                 dict(artist="c",raga="Two",label="GRS"),dict(artist="d",raga="Two",label="GRS"),
                 dict(artist="a",raga="Excluded",label="SRS"),dict(artist="a",raga=None,label="GSR")]
        m=p.raga_fit(phrases,2)
        self.assertEqual(set(m),{"One","Two"})
        self.assertEqual(p.raga_rank(["SRG"],m)[0]["raga"],"One")
        self.assertEqual(p.raga_rank(["GRS"],m)[0]["raga"],"Two")
        self.assertEqual(p.raga_rank([],m),[])

    def test_report_replay_preserves_existing_analysis(self):
        t,h=self.contour();clock,pitch=p.uniform(t,h,150);grid,x=p.boundary_features(clock,pitch)
        records=[dict(grid=grid,bx=x,intervals=[(.5,2.5),(3.,4.)])]
        boundary=p.boundary_fit(records)
        self.assertTrue(all(np.isfinite(m["weights"]).all() for m in boundary))
        model=dict(version=p.VERSION,license=saraga.LICENSE,research_only=True,boundary=boundary,
                   decoder_config=p.STABLE_BASELINE,raga={})
        report=dict(melody=dict(sa_hz=150.,raga_hypotheses=[dict(name="Yaman")],
                               contour=dict(first_s=0,hop_s=p.HOP,hz=h.tolist())))
        saved=copy.deepcopy(report)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.json";path.write_text(json.dumps(model))
            out=p.apply_model(report,path)
            self.assertFalse(out["confirmed"])
            self.assertFalse(out["raga_context"]["existing_top_raga_represented"])
            self.assertIsNone(out["raga_context"]["selected"])
            self.assertTrue(all(not item["confirmed"] for item in out["decoded_phrases"]))
        report["melody"].pop("phrase_pipeline")
        self.assertEqual(report,saved)


if __name__=="__main__":
    unittest.main()
