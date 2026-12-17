import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from shrota.corpus import balanced_split
from shrota.raga_model import recording_features,train_model,apply_model,DIM

class CorpusModelTests(unittest.TestCase):
    def test_artist_disjoint(self):
        rows=[dict(id=f"{l}-{i}",artist=f"a{i}",raga=l) for l in ("A","B") for i in range(10)]
        selected=balanced_split(rows,limit=5)
        self.assertEqual(len(selected),10)
        assignments={}
        for r in selected:
            self.assertEqual(assignments.setdefault(r["artist"],r["split"]),r["split"])
        self.assertEqual({r["split"] for r in selected if r["raga"]=="A"},{"train","validation","test"})

    def test_sequence_direction(self):
        h=200*2**(np.repeat([0,2,4,7,9,7,4,2]*10,10)/12)
        # Two paths with identical histograms and different order.
        h2=200*2**(np.repeat([0,4,2,9,7,2,4,7]*10,10)/12)
        times=np.arange(len(h))*.02
        a,_=recording_features(times,h,200);b,_=recording_features(times,h2,200)
        self.assertEqual(len(a),DIM)
        self.assertGreater(np.linalg.norm(a[120:]-b[120:]),.2)

    def test_train_and_model(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); rows=[]
            for l,steps in (("A",[0,2,4,7,9,7,4,2]),("B",[0,4,2,9,7,2,4,7])):
                for i,s in enumerate(("train","train","validation","test")):
                    h=200*2**(np.repeat(steps*10,10)/12); t=np.arange(len(h))*.02
                    name=f"{l}{i}"
                    np.savez(p/(name+".npz"),times=t,hz=h)
                    rows.append(dict(id=name,raga=l,artist=name,split=s,file=name+".npz",sa_hz=200,feature_sha256=name))
            manifest=p/"manifest.json";manifest.write_text(json.dumps(dict(recordings=rows)))
            model=p/"model.json";bench=p/"bench.json"
            result=train_model(manifest,model,bench)
            self.assertEqual(result["sequence_test"]["top1"],1)
            self.assertIsNone(result["selective_threshold"])
            with np.load(p/"A0.npz") as a:
                h=a["hz"].tolist()
            report={"melody":{"sa_hz":200,"contour":{"first_s":0,"hop_s":.02,"hz":h}}}
            apply_model(report,model)
            self.assertEqual(report["melody"]["learned_raga"]["ranking"][0]["raga"],"A")
            self.assertIsNone(report["melody"]["learned_raga"]["preferred"])
            rows[-1]["artist"]=rows[0]["artist"];manifest.write_text(json.dumps(dict(recordings=rows)))
            with self.assertRaisesRegex(ValueError,"Artist leakage"):
                train_model(manifest,p/"bad.json",p/"bad-bench.json")
