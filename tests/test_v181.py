import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from shrota import advanced, framework, meter, open_raga, rhythm_learning as rl, saraga
from shrota.raga_model import DIM


class AdvancedTests(unittest.TestCase):
    def report(self):
        windows=[dict(chord=k) for k in ("Bb minor","F# major","C# major","F major") for _ in range(4)]
        windows += [dict(chord=None)]*40
        return dict(duration_s=60,analysis_quality=dict(stable_fraction=.5,isolated_stems=True),
            melody=dict(sa_hz=174.6,sa_source="manual",tonic_estimation=dict(candidates=[dict(pitch_class="Bb",sa_hz=116.54)]),
                        raga_hypotheses=[]),
            harmony=dict(chord_windows=windows,source="accompaniment_stem",key_hypotheses=[
                dict(tonic="Bb",mode="natural_minor",scale_fit=.8,heuristic_score=.7),
                dict(tonic="F",mode="natural_minor",scale_fit=.7,heuristic_score=.65)]),
            rhythm=dict(bpm=141,pulse_correlation=.6,pulse_candidates=[dict(bpm=141,correlation=.6),dict(bpm=70.5,correlation=.59)],
                        pulse_interpretation=dict(preferred_bpm=94,laya_hypothesis="Madhya")),
            tabla=dict(strokes=[dict(time_s=float(t)) for t in np.arange(.1,60,.5)]),sections=[])

    def test_framework_tonal_preserve_and_abstain(self):
        report=self.report();original=copy.deepcopy(report)
        result=advanced.apply(report)
        self.assertEqual(result["framework"]["route"],"harmonic")
        self.assertTrue(result["tonal_centers"]["center_disagreement"])
        self.assertEqual(result["tonal_centers"]["melodic_minus_harmonic_semitones"],7)
        self.assertEqual(result["open_raga"]["status"],"abstain")
        self.assertIsNone(result["rhythmic_interpretation"]["laya_hypothesis"])
        self.assertIsNone(result["rhythmic_interpretation"]["preferred_counting_bpm"])
        self.assertEqual(result["learned_rhythm"]["status"],"not_preferred_for_harmonic_framework")
        report.pop("advanced_analysis")
        self.assertEqual(report,original)
        self.assertEqual(framework.framework(report,"fusion")["route"],"fusion")

    def test_open_gate_mask_and_calibration(self):
        x=np.zeros(DIM);centers=[x.copy(),x.copy(),x.copy()];centers[1][0]=1;centers[2][1]=1
        m=dict(labels=["A","B","C"],centroids=centers)
        self.assertEqual(open_raga.rank(x,m)[0]["raga"],"A")
        self.assertNotIn("A",[v["raga"] for v in open_raga.rank(x,m,"A")])
        known=[dict(distance=.1,margin=.3,correct=True)]*20
        unknown=[dict(distance=.5,margin=.02,correct=False)]*20
        t=open_raga.calibrate(known,unknown)
        self.assertTrue(t)
        self.assertEqual(open_raga.metrics(known,unknown,t)["accepted_masked_unknown"],0)

    def test_meter_grouping_and_silence(self):
        # Numeric density fixture only, no musical audio generation.
        density=np.tile([3,1,1,1],20)
        g=meter.grouping_profile(density,4)
        self.assertGreater(g["recurrence_score"],.9)
        self.assertIsNone(meter.grouping_profile(np.ones(80),4))
        report=self.report()
        result=meter.apply(report,"harmonic")
        self.assertGreater(len(result["global_pulse_hypotheses"]),0)
        self.assertIsNone(result["selected_meter"])
        report["analysis_quality"]["isolated_stems"]=False
        self.assertEqual(meter.apply(report,"harmonic")["status"],"insufficient_evidence")

    def test_rhythm_proxy_and_phase(self):
        t=np.arange(0,40,rl.HOP);h=np.full(len(t),150.);h[:20]=0.
        clock,x=rl.events(t,h)
        self.assertEqual(len(clock),len(x))
        self.assertIsNone(rl.candidates(np.zeros(1000)))
        # Numeric event clock, no sound generation.
        x=np.zeros(len(t));x[::25]=1.
        bpm,counts,f=rl.candidates(x)
        self.assertEqual(f.shape,(len(bpm),rl.DIM))
        target=(bpm==120)&(counts==8)
        row=dict(artist="a",features=f,target=target,count=8,bpm=120.,phase=None)
        model=rl.fit([row])
        self.assertEqual(len(model["weights"]),rl.DIM+1)
        self.assertTrue(rl.rank(f,model))
        self.assertIsNone(rl.phase_predict(t,x,2.,np.ones(rl.BINS)))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.json";path.write_text(json.dumps(dict(version=rl.VERSION,license=saraga.LICENSE,research_only=True,**model)))
            self.assertEqual(rl.load(path)["version"],rl.VERSION)

if __name__=="__main__":unittest.main()
