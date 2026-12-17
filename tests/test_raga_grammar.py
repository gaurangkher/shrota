import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from shrota.melody import NOTES,melody
from shrota.musical import enrich_melody
from shrota.raga_grammar import pattern_hits,attach_grammar,grammar_timeline,summarize_references
from shrota.reference_builder import build_phrases


def from_steps(steps):
    return np.concatenate([np.full(20,200*2**(s/12)) for s in steps])


def synthetic(steps):
    h=from_steps(steps)
    m=enrich_melody(melody(h,200),h)
    for r in m["raga_hypotheses"]:r["quality_blockers"]=[]
    return m,h


def comparison(m,id):
    return next(p for p in m["raga_grammar"]["comparisons"] if p["id"]==id)


class GrammarTests(unittest.TestCase):
    def test_shared_scale_direction_and_abstention(self):
        for steps,expected in (([5,7,8,10,12]*2,"Jaunpuri"),([5,7,8,12]*2,"Asavari")):
            m,h=synthetic(steps);attach_grammar(m,h)
            self.assertEqual(comparison(m,"asavari-jaunpuri")["preferred"],expected)
            self.assertFalse(comparison(m,"asavari-jaunpuri")["confirmed"])
        m,h=synthetic([5,7,8,10,12]*2+[5,7,8,12]*2)
        attach_grammar(m,h)
        self.assertEqual(comparison(m,"asavari-jaunpuri")["status"],"contrasting_evidence")
        self.assertIsNone(comparison(m,"asavari-jaunpuri")["preferred"])
        m,h=synthetic([5,7,8,10,12]*2)
        for r in m["raga_hypotheses"]:r["quality_blockers"]=["Ambiguous tonic"]
        attach_grammar(m,h)
        self.assertEqual(comparison(m,"asavari-jaunpuri")["status"],"quality_limited")

    def test_pattern_direction_octave_and_gap(self):
        m,h=synthetic([17,19,20,22,24])
        self.assertEqual(len(pattern_hits(m["notes"],[5,7,8,10,12])),1)
        self.assertEqual(pattern_hits(m["notes"],[12,10,8,7,5]),[])
        m["notes"][2]["start_s"]+=.4
        self.assertFalse(pattern_hits(m["notes"],[5,7,8,10,12]))

    def test_swara_treatment_and_rest(self):
        h=np.r_[np.full(45,200),np.zeros(40),np.full(45,200*2**(7/12))]
        m=enrich_melody(melody(h,200),h)
        attach_grammar(m,h)
        ev=m["raga_grammar"]["measurements"]
        self.assertEqual(ev["swara_treatment"]["S"]["rest_candidates"],1)
        self.assertEqual(ev["rest_candidates"][0]["swara"],"S")
        self.assertAlmostEqual(ev["swara_treatment"]["P"]["stable_seconds"],.45)
        self.assertEqual(ev["register"]["voiced_seconds_by_octave"],{"0":.9})

    def test_oscillations_swara_specific(self):
        t=np.arange(80)/100
        # Three separate synthetic komal-Ga oscillations. Actual classification
        # is not validated by the synthetic fixture.
        wave=200*2**((300+65*np.sin(2*np.pi*2.5*t))/1200)
        h=np.r_[np.tile(np.r_[wave,np.zeros(60)],3),from_steps([0,2,5,7,8,10])]
        m=enrich_melody(melody(h,200),h)
        attach_grammar(m,h)
        ev=m["raga_grammar"]["measurements"]["swara_treatment"]["g"]
        self.assertGreaterEqual(ev["ornaments"]["andolan_like"],3)
        self.assertEqual(comparison(m,"kanada")["preferred"],"Darbari Kanada")
        attach_grammar(m,h,shared_tonic=False)
        self.assertIsNone(comparison(m,"kanada")["preferred"])

    def test_timeline_requires_persistence_and_no_gap(self):
        def windows(labels):
            return [dict(start_s=i*15,end_s=(i+1)*15,melody={"raga_grammar":{"comparisons":[dict(id="kanada",preferred=label,status="test")]}}) for i,label in enumerate(labels)]
        a,b="Darbari Kanada","Adana"
        self.assertEqual(grammar_timeline(windows([a,b]))["persistent_hypothesis_changes"],[])
        self.assertEqual(grammar_timeline(windows([a,a,None,b,b]))["persistent_hypothesis_changes"],[])
        changes=grammar_timeline(windows([a,a,b,b]))["persistent_hypothesis_changes"]
        self.assertEqual(changes[0]["boundary_s"],30)
        self.assertFalse(changes[0]["confirmed"])

    def test_reference_builder_and_independence(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)
            h=(200*2**(np.linspace(0,600,80)/1200)).tolist()
            (path/"report.json").write_text(json.dumps(dict(source_sha256="a"*64,melody=dict(contour=dict(first_s=.04,hop_s=.01,hz=h)))))
            row=dict(id="p",report="report.json",raga="Yaman",start_s=.04,end_s=.84,sa_hz=200,annotation_source="human expert fixture")
            annotations=path/"annotations.json"
            annotations.write_text(json.dumps([row]))
            out=build_phrases(annotations)
            self.assertEqual(out["phrases"][0]["hz"],h)
            self.assertEqual(out["phrases"][0]["recording_sha256"],"a"*64)
            annotations.write_text(json.dumps([row,dict(row,id="dup")]))
            with self.assertRaisesRegex(ValueError,"Duplicate"):build_phrases(annotations)
        m={"raga_hypotheses":[dict(name="Yaman",quality_blockers=[])]}
        def ref(hash,start):
            return dict(raga="Yaman",recording_sha256=hash,matches=[dict(start_s=start,end_s=start+1,mean_cost_cents=10)])
        for results,status in (([ref("a",0),ref("a",2)],"limited_reference_evidence"),
                               ([ref("a",0),ref("b",0)],"limited_reference_evidence"),
                               ([ref("a",0),ref("b",2)],"multi_recording_hypothesis")):
            self.assertEqual(summarize_references(m,results)["ragas"][0]["status"],status)
