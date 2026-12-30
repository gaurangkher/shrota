import unittest

import numpy as np

from shrota import cycle_embedding as emb, joint_learned as joint, sam_hard


class HardNegativeTests(unittest.TestCase):
    def test_only_known_distant_negatives(self):
        y=np.zeros(700,dtype=np.int8)
        y[100]=1;y[300:400]=-1
        scores=np.zeros(len(y))
        scores[[100,120,200,350,500]]=[.7,.95,.8,1.,.9]
        self.assertEqual(set(sam_hard.hard_peaks(scores,y)),{200,500})


class CycleEmbeddingTests(unittest.TestCase):
    def test_phase_features_and_native_labels(self):
        x=np.zeros((400,6));x[::25,0]=2
        model={"mean":np.zeros(66).tolist(),"basis":np.eye(66)[:8].tolist()}
        r=emb.features(x,model)
        self.assertEqual(r.shape,(92,))
        self.assertTrue(np.isfinite(r).all())
        s=emb.features(np.zeros_like(x),model)
        self.assertTrue(np.isfinite(s).all())
        row=dict(culture="hindustani",tempo_segments=[dict(start_s=0,end_s=10,matras_per_cycle=16)])
        self.assertEqual(emb.native_label(row,1,5),"16")
        self.assertIsNone(emb.native_label(row,1,11))
        row=dict(culture="carnatic",carnatic_tempo=dict(metrical=True,published_beats_per_cycle=32,subdivisions=4))
        self.assertEqual(emb.native_label(row,1,5),"32/4")

    def test_oracle_metrics_penalize_unsupported(self):
        rows=[(None,"16","a"),(None,"12","b"),(None,"7","b")]
        r=emb.count_metrics(["16","16","16"],rows,["16","12"])
        self.assertEqual(r["unsupported_cycles"],1)
        self.assertAlmostEqual(r["accuracy"],1/3)


class JointTests(unittest.TestCase):
    def test_native_rates(self):
        self.assertEqual(joint.rates("16",8,"hindustani"),{"matras_per_minute":120.})
        self.assertEqual(joint.rates("32/4",4,"carnatic"),{"published_units_per_minute":480.,"beats_per_minute":120.})

    def test_count_choice_and_no_fabricated_boundaries(self):
        scores=np.zeros(1000);scores[[100,400,700]]=.9
        p=np.array([100,400,700])
        v=dict(points=p,pairs=[(100,400),(400,700)],lag=300,acoustic=.5)
        windows=[(0,1000,[dict(v,label="12",structure=.2),dict(v,label="16",structure=.9)])]
        peaks,pairs=joint.decode(scores,windows,0.)
        np.testing.assert_array_equal(peaks,p)
        self.assertEqual(pairs,[(100,400,"16"),(400,700,"16")])
        self.assertEqual(len(joint.decode(scores,[(0,1000,[])],1.)[0]),0)

    def test_end_to_end_boundary_and_count(self):
        t=.02+np.arange(1000)*.01
        refs=[(t[100],t[400],"16"),(t[400],t[700],"16"),(t[700],t[900],"16")]
        r=joint.interval_metrics([(100,400,"16"),(400,700,"12")],refs,t,"hindustani")
        a=joint.aggregate_intervals([r])
        self.assertEqual(a["matched_cycles"],2)
        self.assertAlmostEqual(a["end_to_end_count_recall"],1/3)
        self.assertEqual(a["matched_count_accuracy"],.5)
        self.assertAlmostEqual(a["median_matched_native_rate_relative_error"]["matras_per_minute"],.125)
