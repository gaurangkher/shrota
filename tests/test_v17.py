import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from shrota import phrase_model as pm
from shrota import saraga
from shrota.corpus_manager import pitch_fingerprint


class PhraseV17Tests(unittest.TestCase):
    def example(self, reverse=False, sa=150.):
        # Numeric pitch-class test fixture; no audio is synthesized.
        t = np.arange(200)*.01
        offsets = [0,2] if not reverse else [2,0]
        h = sa*2**(np.repeat(offsets,100)/12)
        return t,h

    def x(self, reverse=False, sa=150.):
        t,h=self.example(reverse,sa)
        return pm.features(t,h,sa,0.,2.)

    def test_transposition_and_order(self):
        x,y=self.x(),self.x(True)
        self.assertEqual(len(x),pm.DIM)
        np.testing.assert_allclose(x,self.x(sa=220.))
        np.testing.assert_allclose(x[:12],y[:12])
        cost=pm.alignment_costs([x,y],["SR","RS"])
        self.assertLess(cost[0,0],cost[0,1])
        self.assertLess(cost[1,1],cost[1,0])
        self.assertIsNone(pm.features(np.arange(200)*.01,np.zeros(200),150,0,2))

    def rows(self):
        return [dict(artist=a,recording=a,label=l,flag=2,x=self.x(l=="RS"))
                for a in ["A","B","C"] for l in ["SR","RS"]]

    def test_artist_holdout_and_unseen_vocabulary(self):
        rows=self.rows()
        rows.append(dict(artist="C",recording="C",label="SP",flag=0,x=self.x()))
        model=pm.fit(rows)
        self.assertEqual(model["labels"],["RS","SR"])
        predictions=pm.crossfit(rows)
        self.assertEqual(pm.metrics(predictions)["supported"],6)
        self.assertEqual(pm.metrics(predictions)["top1"],6)
        self.assertIsNone(pm.choose_gate(predictions))
        self.assertIsNone(pm.pattern_label("S?R"))

    def test_manifest_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            records=[]
            for i,a in enumerate(["A","B","C"]):
                t,h=self.example(sa=150+i*5)
                h=h.astype(np.float32)
                file=f"{i}.npz"
                np.savez(p/file,times=t,hz=h)
                records.append(dict(id=str(i),artist=a,file=file,sa_hz=150+i*5,sa_source="derived_saraga",
                                    normalized_pitch_sha256=pitch_fingerprint(t,h),
                                    annotations={"phrases":[dict(start_s=0,end_s=1.99,notes="SR",source_flag=0)]}))
            manifest=p/"manifest.json"
            data=dict(source=saraga.SOURCE,license=saraga.LICENSE,complete=True,recordings=records)
            manifest.write_text(json.dumps(data))
            rows,excluded=pm.collect(manifest)
            self.assertEqual(len(rows),3)
            self.assertFalse(excluded)
            data["recordings"][1]["normalized_pitch_sha256"]="invalid"
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                pm.collect(manifest)
            model=pm.fit(self.rows())
            path=p/"model.json"
            path.write_text(json.dumps(dict(version=pm.VERSION,license=saraga.LICENSE,research_only=True,
                                              labels=model["labels"],centroids=model["centroids"].tolist(),
                                              support=model["support"],margin_threshold=None)))
            t,h=self.example()
            report={"melody":{"sa_hz":150.,"raga_candidates":["existing"],"contour":{"first_s":0.,"hop_s":.01,
                     "hz":np.tile(h,3).tolist()}}}
            original=copy.deepcopy(report)
            result=pm.apply_model(report,path)
            self.assertGreater(len(result["windows"]),0)
            self.assertEqual(result["accepted_windows"],0)
            self.assertFalse(result["confirmed"])
            report["melody"].pop("learned_phrases")
            self.assertEqual(report,original)

if __name__=="__main__":
    unittest.main()
