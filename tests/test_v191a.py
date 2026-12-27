import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from shrota import rhythm_joint as joint
from shrota.analysis_profiles import configure, MODELS, verify_models
from shrota.percussion_v19 import analyze_envelope
from shrota.rhythm_learning import apply as learned


def window(i,bpm=None,other=None):
    cs=[] if bpm is None else [{"bpm":bpm,"support":.9}]
    if other:cs.append({"bpm":other,"support":.85})
    return dict(start_s=i*6,end_s=i*6+12,candidates=cs,representative_bpm=bpm,representative_support=.9)


def cyc(period,score=.8):
    return dict(period_s=period,score=score,alternative_countings=[])


def recurrence(i,*periods):
    return dict(start_s=i*20,end_s=i*20+45,cycle_hypotheses=[cyc(p) for p in periods])


class JointTests(unittest.TestCase):
    def test_direct_hierarchy_and_gaps(self):
        windows=[recurrence(0,1.7),recurrence(1,10.21,1.7),recurrence(2,3.4),recurrence(3),recurrence(4,4.7),recurrence(5,4.7)]
        groups,edges=joint.recurrence_summary(windows)
        self.assertTrue(any(e["period_ratio"] in ([6,1],[1,6]) for e in edges))
        sections=joint.structure_sections(windows)
        self.assertEqual(len(sections),3)
        self.assertEqual(sections[0]["window_indices"],[0,1,2])
        self.assertEqual(sections[1]["status"],"no_cycle_evidence")
        self.assertIsNone(joint.relation(1.7,2.55,integers=True))

    def test_tempo_change_vs_related_levels(self):
        for a,b,kind in [(120,60,"possible_counting_level_change"),(120,100,"possible_tempo_change")]:
            w=[window(i,a if i<2 else b) for i in range(4)]
            result=joint.pulse_changes(w)
            self.assertEqual(result[0]["kind"],kind)
            self.assertFalse(result[0]["confirmed"])
        # No interpolation across a silent gap.
        w=[window(0,120),window(1),window(2,100)];joint.smooth_track(w)
        self.assertIsNone(w[1]["representative_bpm"])
        self.assertEqual(joint.pulse_changes(w),[])

    def test_continuous_inference_and_source_immutability(self):
        x=np.zeros((4500,6))
        for i,t in enumerate(range(25,4500,50)):
            x[t:t+4,:]=[4,1,.4,1,1,1] if i%8==0 else [.3,.8,1,1,1,1]
        v=analyze_envelope(x,"demucs_drums")
        report=dict(duration_s=45.02,percussion_v19=v,analysis_quality={"rhythmic_status":"pulse_only","warnings":["No repeating accent cycle established"]},
                    advanced_analysis={"framework":{"route":"harmonic"}})
        snapshot=copy.deepcopy(v)
        result=joint.apply(report)
        self.assertEqual(v,snapshot)
        self.assertEqual(result["status"],"cycle_hypotheses")
        self.assertTrue(any(abs(g["period_s"]-4)<.05 for g in result["recurrence_families"]))
        self.assertTrue(any(any(abs(c["bpm"]-120)<1 for c in w["candidates"]) for w in result["tempo_track"]))
        self.assertFalse(result["route_gates_acoustic_evidence"])
        self.assertFalse(result["sam_confirmed"])
        self.assertEqual(report["analysis_quality"]["rhythmic_status"],"cycle_hypotheses")
        self.assertNotIn("No repeating accent cycle established",report["analysis_quality"]["warnings"])
        self.assertEqual(report["analysis_quality"]["legacy_rhythmic_status"],"pulse_only")
        self.assertIsNone(result["joint_windows"][0]["cycles"][0]["pitch_event_correlation"])
        self.assertEqual(result["joint_windows"][0]["joint_cycle_ranking"][0],0)
        json.dumps(report,allow_nan=False)
        with self.assertRaises(ValueError):joint.apply(dict(duration_s=10,percussion_v19={}))
        self.assertEqual(learned({"melody":{}},None,"harmonic")["status"],"not_preferred_for_harmonic_framework")
        self.assertEqual(learned({"melody":{}},None,"harmonic",parallel=True)["framework_gating"],"disabled_for_exploratory_parallel_evidence")

    def test_profile_missing_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def args(profile):
                return argparse.Namespace(profile=profile,models_dir=root,rhythm_v191a=False,percussion_v19=False,
                    advanced=False,temporal=False,contour=False,framework="auto",tracker="auto",tonic_strategy="joint",
                    separation="hpss",stems=None,reassess=True,**{k:None for k in MODELS})
            with self.assertRaisesRegex(ValueError,"Missing model"):configure(args("research-full"))
            for file in MODELS.values():(root/file).write_text("{}")
            a=args("research-full");p=configure(a)
            self.assertEqual(len(p["models"]),6)
            self.assertTrue(a.temporal and a.contour and a.rhythm_v191a and a.percussion_v19)
            verify_models(a,p)
            (root/MODELS["tonic_ranker"]).write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,"Model changed"):verify_models(a,p)
            self.assertEqual(configure(args("acoustic"))["model_count"],0)
