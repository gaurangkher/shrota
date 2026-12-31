import copy
import json
import unittest

from shrota import raga_intelligence as ri


def candidate(name, *, distinctive=False, outside=.01, examples=None, blockers=None):
    return dict(name=name,scale=dict(duration_fit=1-outside,degree_support=.98,outside_fraction=outside),
                quality_blockers=blockers or [],phrase_evidence=dict(exact_count=3,
                    distinctive_in_catalog=["template-a","template-b"] if distinctive else [],
                    shared_in_catalog=[] if distinctive else ["shared"],exact_examples=examples if examples is not None else
                    [{"start_s":a,"end_s":a+.5} for a in (1,3,5)]))


def report(*candidates, route="fusion"):
    return dict(duration_s=120,analysis_quality=dict(stable_fraction=.65,warnings=[]),
        melody=dict(sa_hz=120,tonic_estimation=dict(status="manual"),raga_hypotheses=list(candidates),
                    swara_fraction={"S":.3,"R":.2,"G":.3,"M":.2},notes=[]),
        advanced_analysis=dict(framework=dict(route=route),tonal_centers=dict(center_disagreement=False)))


def local_window(a,b,label):
    return dict(start_s=a,end_s=b,preferred=label,status="local_hypothesis",
                grammar=[dict(raga=label,phrase_count=2,distinctive_patterns=["template"])])


class RagaIntelligenceTests(unittest.TestCase):
    def test_shared_scale_is_not_identity(self):
        r=report(candidate("Yaman"),candidate("Shuddha Kalyan"))
        result=ri.apply(r)
        self.assertEqual(result["relationship"],"scale_compatible_only")
        self.assertIsNone(result["selected_raga"])
        self.assertFalse(result["raga_confirmed"])
        self.assertTrue(result["related_raga_comparisons"][0]["same_inventory"])
        self.assertEqual(result["related_raga_comparisons"][0]["status"],"not_discriminated")
        self.assertTrue(result["swara_hierarchy"]["measurements"])

    def test_inspired_not_confirmed_and_input_preserved(self):
        r=report(candidate("Bhairav",distinctive=True))
        ordinary=copy.deepcopy(r)
        result=ri.apply(r)
        self.assertEqual(result["relationship"],"raga_inspired_hypothesis")
        self.assertEqual(result["selected_raga"],"Bhairav")
        self.assertFalse(result["strict_raga_confirmed"])
        self.assertEqual({k:v for k,v in r.items() if k!="raga_intelligence_v197"},ordinary)
        # Cue sources resolve to actual input fields.
        for c in result["candidates"]:
            for cue in c["supported_by"]+c["contradicted_by"]:
                v=r
                for part in cue["source"].split("/")[1:]:
                    v=v[int(part)] if isinstance(v,list) else v[part]
                self.assertIsNotNone(v)
        json.dumps(r,allow_nan=False)

    def test_related_pair_conflict_blocks_specific_identity(self):
        r=report(candidate("Darbari Kanada",distinctive=True),candidate("Adana"))
        r["melody"]["raga_grammar"]={"comparisons":[dict(ragas=["Darbari Kanada","Adana"],
                id="kanada",preferred="Adana",status="positive_cue_hypothesis")]}
        v=ri.apply(r)
        self.assertTrue(any(cue["kind"]=="related_raga_competing_cues"
                            for cue in v["candidates"][0]["contradicted_by"]))
        self.assertIsNone(v["selected_raga"])

    def test_no_mixed_influence_from_recording_level_conflict(self):
        r=report(candidate("Bhairav",distinctive=True),candidate("Yaman",distinctive=True))
        v=ri.apply(r)
        self.assertNotEqual(v["relationship"],"mixed_influence_hypothesis")
        self.assertIsNone(v["selected_raga"])

    def test_nonoverlap_temporal_support_and_family_guard(self):
        r=report(candidate("Bhairav",distinctive=True),candidate("Yaman",distinctive=True))
        r["temporal_raga"]={"windows":[local_window(0,10,"Bhairav"),local_window(10,20,"Bhairav"),
                                           local_window(25,35,"Yaman"),local_window(35,45,"Yaman")]}
        v=ri.apply(r)
        self.assertEqual(v["relationship"],"mixed_influence_hypothesis")
        self.assertIsNone(v["selected_raga"])
        self.assertEqual(v["temporally_distinct_influence_pairs"],[["Bhairav","Yaman"]])
        r["temporal_raga"]["windows"][1]=local_window(2,12,"Bhairav")
        self.assertNotEqual(ri.apply(r)["relationship"],"mixed_influence_hypothesis")
        r["temporal_raga"]["windows"]=[local_window(0,10,"Yaman Kalyan"),local_window(10,20,"Yaman Kalyan"),
                                       local_window(25,35,"Yaman"),local_window(35,45,"Yaman")]
        self.assertFalse(ri.apply(r)["temporally_distinct_influence_pairs"])

    def test_open_set_abstention_is_not_proof_of_unknown(self):
        r=report(candidate("Bhairav",distinctive=True))
        r["advanced_analysis"]["open_raga"]=dict(status="abstain",model="test.json",blockers=["validation_gate_not_met"])
        v=ri.apply(r)
        self.assertEqual(v["unknown_raga_status"],"open_set_abstained")
        self.assertFalse(v["unknown_raga_confirmed"])
        self.assertIsNone(v["selected_raga"])
        r["advanced_analysis"]["tonal_centers"]["center_disagreement"]=True
        self.assertEqual(ri.apply(r)["relationship"],"undetermined")

    def test_harmonic_route_and_upstream_quality_gate(self):
        r=report(candidate("Bhairav",distinctive=True),route="harmonic")
        self.assertEqual(ri.apply(r)["relationship"],"scale_compatible_only")
        r["analysis_quality"]["stable_fraction"]=.1
        self.assertEqual(ri.apply(r)["relationship"],"undetermined")
        r=report(candidate("Bhairav",distinctive=True,blockers=["Weak scale evidence"]))
        self.assertEqual(ri.apply(r)["relationship"],"undetermined")

    def test_repeated_overlapping_motif_does_not_make_strong_candidate(self):
        r=report(candidate("Bhairav",distinctive=True,examples=[dict(start_s=0,end_s=1),
                                                        dict(start_s=.1,end_s=1.1),dict(start_s=.2,end_s=1.2)]))
        self.assertEqual(ri.apply(r)["relationship"],"scale_compatible_only")

    def test_strict_compatible_is_still_only_a_hypothesis(self):
        r=report(candidate("Yaman",distinctive=True),route="indian_classical")
        r["melody"]["notes"]=[dict(start_s=i*.25,end_s=i*.25+.2,swara=s,octave=0)
                              for i,s in enumerate(["S","R","G","M","P","D","N","D","P","M","G","R","S"])]
        r["advanced_analysis"]["open_raga"]=dict(status="selective_hypothesis",selected="Yaman",model="synthetic")
        v=ri.apply(r)
        self.assertEqual(v["relationship"],"strict_raga_compatible_hypothesis")
        self.assertFalse(v["strict_raga_confirmed"])
        r["advanced_analysis"]["framework"]["user_override"]="indian_classical"
        self.assertNotEqual(ri.apply(r)["relationship"],"strict_raga_compatible_hypothesis")

    def test_direction_context_and_outside_inventory_tension(self):
        r=report(candidate("Yaman",outside=.1,distinctive=True))
        r["melody"]["notes"]=[dict(start_s=i*.25,end_s=i*.25+.2,swara=s,octave=0)
                              for i,s in enumerate(["S","R","G","M","P","D","N","D","P","M","G","R","S"])]
        v=ri.apply(r)
        c=v["candidates"][0]
        self.assertTrue(any(x["kind"]=="directional_inventory_context" for x in c["supported_by"]))
        self.assertTrue(any(x["kind"]=="outside_inventory" for x in c["contradicted_by"]))
        self.assertIsNone(v["selected_raga"])


if __name__=="__main__":unittest.main()
