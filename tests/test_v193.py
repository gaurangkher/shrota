import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from shrota import sam_cycle as cycle, sam_model as sam, taal_model as taal
from shrota.provenance import sha256_file


class CycleTests(unittest.TestCase):
    def test_periodic_peaks_and_abstention(self):
        scores=np.zeros(4500)
        expected=np.arange(123,4500,300)
        scores[expected]=.9
        windows=cycle.prepare_windows(scores)
        actual=cycle.decode(scores,windows,np.ones(len(cycle.LAGS)),(.5,0.,.08))
        np.testing.assert_array_equal(actual,expected)
        silence=np.zeros(4500)
        self.assertEqual(len(cycle.decode(silence,cycle.prepare_windows(silence),
                                         np.ones(len(cycle.LAGS)),(.5,0.,.08))),0)
        # Removing an observed peak cannot cause a synthesized event.
        scores[expected[4]]=0
        actual=cycle.decode(scores,cycle.prepare_windows(scores),
                            np.ones(len(cycle.LAGS)),(.5,0.,.08))
        self.assertTrue(set(actual)<=set(np.flatnonzero(scores)))

    def test_prior_uses_training_only(self):
        from unittest.mock import patch
        rows=[dict(split="train"),dict(split="validation"),dict(split="development_test")]
        y=np.zeros(1000,dtype=int)
        y[[100,300,600]]=1
        with patch.object(sam,"arrays",return_value=(None,y,None,None)) as mock:
            prior,n=cycle.period_prior(rows)
        self.assertEqual(mock.call_count,1)
        self.assertEqual(n,2)
        self.assertTrue(np.isfinite(prior).all())


class TaalTests(unittest.TestCase):
    def test_calibration_and_unsupported_labels(self):
        y=np.array([[1,1,0],[0,1,0],[1,1,0]])
        scores=np.array([[.9,.7,.9],[.3,.9,.9],[.8,.7,.8]])
        th=taal.decision_thresholds(scores,y)
        self.assertIsNone(th[1])
        self.assertIsNone(th[2])
        p=taal.predict_sets(scores,["a","b","c"],th)
        self.assertEqual(p,[{"a"},set(),{"a"}])
        r=taal.score_sets(p,[{"a","b"},{"b"},{"a","c"}],{"a"})
        self.assertEqual(r["reference_labels_without_calibrated_head"],3)
        self.assertEqual(r["calibrated_labels_only"]["f1"],1.)
        self.assertLess(r["all_labels"]["f1"],1.)

    def test_training_and_frozen_evaluation(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); corpus=root/"corpus";corpus.mkdir()
            rows=[]
            for split,n in [("train",6),("validation",4),("development_test",4)]:
                for i in range(n):
                    key=f"{split}-{i}"
                    frames=4000
                    x=np.zeros((frames,6),dtype=float)
                    x[::(40 if i%2 else 80),i%2]=2
                    t=sam.FIRST+np.arange(frames)*sam.CLOCK
                    y=np.zeros(frames,dtype=np.int8)
                    y[::400]=1
                    path=corpus/(key+".npz")
                    np.savez_compressed(path,onset_flux=x,time_s=t,sam_target=y,sam_reference_s=t[y==1])
                    rows.append(dict(mbid=key,culture="hindustani",source="synthetic",split=split,
                                     group=split,recording_sha256=key,feature_file=path.name,
                                     feature_sha256=sha256_file(path),frames=frames,
                                     positive=10,negative=3990,unknown=0,reference_sam_count=10,
                                     recording_taal_labels=["A" if i%2 else "B"]))
            manifest=corpus/"manifest.json"
            manifest.write_text(json.dumps(dict(version=1,license=sam.LICENSE,research_only=True,
                complete=True,inventory_sha256="synthetic",clock=dict(first_s=sam.FIRST,hop_s=sam.CLOCK,bands_hz=sam.BANDS),
                target_encoding=dict(unknown=-1,negative=0,positive=1),recordings=rows)))
            model=root/"model.json"
            m=taal.train([corpus],"hindustani",model)
            self.assertEqual(m["calibrated_labels"],["a","b"])
            self.assertFalse(taal.infer_recording(np.zeros((4000,6)),m,culture="hindustani",source="synthetic")["taal_confirmed"])
            with self.assertRaisesRegex(ValueError,"mismatch"):
                taal.infer_recording(np.zeros((4000,6)),m,culture="carnatic",source="synthetic")
            r=taal.evaluate([corpus],model,root/"report.json")
            self.assertEqual(r["recordings"],4)
            self.assertEqual(set(r["methods"]),{"learned","prior","prior_top_k"})
            manifest.write_text(manifest.read_text()+"\n")
            with self.assertRaisesRegex(ValueError,"Frozen"):
                taal.evaluate([corpus],model,root/"other.json")
