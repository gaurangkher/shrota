import unittest
import tempfile
import json
from pathlib import Path
from shrota.references import apply_references
import numpy as np
from shrota.ornaments import ornaments
from shrota.contour_dtw import search_reference
from shrota.acoustic import classify, anonymous_groups, vector
from shrota.tabla import THEKAS,theka_matches
from shrota.evaluate_p1 import event_counts,singer_seconds,metrics
from shrota.audio import RATE

class P1Tests(unittest.TestCase):
    def test_ornaments(self):
        h=200*2**(np.linspace(0,400,80)/1200)
        self.assertGreater(ornaments(h,200)["counts"]["meend_like"],0)
        steady=np.full(100,200.)
        self.assertEqual(ornaments(steady,200)["events"],[])
        jump=np.r_[steady,steady*2]
        self.assertEqual(ornaments(jump,200)["events"],[])
        t=np.arange(100)/100
        for kind,rate,amp in (("andolan_like",2.5,70),("gamak_like",7,110)):
            wave=200*2**(amp*np.sin(2*np.pi*rate*t)/1200)
            self.assertIn(kind,ornaments(wave,200)["counts"])
        turn=200*2**(np.r_[np.linspace(0,250,10),np.linspace(250,0,10)]/1200)
        self.assertIn("murki_like",ornaments(turn,200)["counts"])
    def test_contour_reference(self):
        ref=200*2**(np.r_[np.linspace(0,300,40),np.linspace(300,0,40)]/1200)
        result=search_reference(np.r_[np.zeros(50),ref*1.5,np.zeros(30)],300,ref,200,
                                reference_id="x",raga="test")
        self.assertTrue(result["matches"])
        self.assertLess(result["matches"][0]["mean_cost_cents"],1)
        self.assertAlmostEqual(result["matches"][0]["start_s"],.54,places=2)
    def test_reference_bank_excludes_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank=Path(tmp)/"refs.json"
            h=(200*2**(np.linspace(0,300,80)/1200)).tolist()
            q=dict(source_sha256="a"*64,melody=dict(sa_hz=200,contour=dict(hz=h),contour_dtw={}),
                   vocalists={},tabla={})
            phrase=dict(id="p",raga="test",sa_hz=200,hz=h,recording_sha256="a"*64)
            bank.write_text(json.dumps(dict(phrases=[phrase,dict(phrase,id="independent",recording_sha256="b"*64)])))
            apply_references(q,bank)
            self.assertEqual(q["reference_bank"]["same_recording_references_skipped"],1)
            self.assertEqual(q["reference_bank"]["phrase_references_searched"],1)
            self.assertTrue(q["melody"]["contour_dtw"]["matches"][0]["matches"])
    def test_classification_abstention(self):
        refs=[dict(label=k,features=[v,v+.02]) for k,a in (("A",0),("B",4)) for v in (a,a+.03)]
        rows=[dict(features=[0,.02]),dict(features=[100,100])]
        self.assertEqual([r["label"] for r in classify(rows,refs)],["A",None])
        self.assertIsNone(classify(rows,refs[:2])[0]["label"])
        self.assertIsNone(classify([dict(features=[0,0],label="old")],[])[0]["label"])
        self.assertEqual(len(vector(np.sin(2*np.pi*200*np.arange(RATE)/RATE))),36)
        self.assertTrue(all(r["cluster"] is None for r in anonymous_groups([dict(features=[1,1])]*8)))
    def test_theka(self):
        pattern=THEKAS["Dadra"].split()
        rows=[dict(time_s=.04+i*.5,label=pattern[i%6]) for i in range(24)]
        profile=dict(period_s=3,pulses=6,cycles_measured=4,grid_offset_s=0)
        r=theka_matches(rows,[profile])
        self.assertEqual(r["preferred"]["taal"],"Dadra")
        self.assertEqual(r["preferred"]["sam_hypotheses_s"][0],.04)
        self.assertFalse(r["confirmed"])
        self.assertIsNone(theka_matches(rows[:3],[profile])["preferred"])
    def test_evaluation(self):
        a=[dict(time_s=1,label="dha"),dict(time_s=1.03,label="dha")]
        b=[dict(time_s=1,label="dha")]
        self.assertEqual(event_counts(a,b,.07,"label"),[1,1,0])
        self.assertAlmostEqual(metrics([1,1,0])["f1"],2/3)
        self.assertEqual(singer_seconds([dict(start_s=0,end_s=1,label="A")],
                                        [dict(start_s=0,end_s=2,label="A")]),[1,1,2])
