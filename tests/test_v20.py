import copy
import json
import math
import unittest

from shrota.musical_events import apply, build


def fixture():
    return dict(duration_s=10.,source_sha256="a"*64,schema_version=8,
                melody={"notes":[dict(start_s=1.,end_s=1.4,swara="S",median_hz=220.)],
                        "phrase_observations":[dict(name="Illustrative",hits=[
                            dict(start_s=1.,end_s=2.,pattern="S G"),
                            dict(start_s=4.,end_s=5.,pattern="S G")])],
                        "ornaments":{"events":[dict(start_s=1.1,end_s=1.3,kind="meend_like",span_cents=100.)]}},
                sections=[dict(start_s=0.,end_s=5.,melody=dict(sa_hz=220.,sa_source="global"))],
                temporal_raga={"windows":[dict(start_s=0.,end_s=5.,preferred=None,
                    grammar=[dict(raga="Illustrative",score=.9,distinctive_patterns=["never copied"])])],
                    "transition_hypotheses":[dict(from_raga="A",to_raga="B",boundary_interval_s=[2.,3.])]},
                harmony={"chord_windows":[dict(start_s=0.,end_s=1.,chord=None,template_fit=.2,margin=.1)]},
                vocalists={"segments":[dict(start_s=2.,end_s=3.,cluster="A",label="Unverified singer")]},
                tabla={"strokes":[dict(time_s=3.,features=[1.,2.],label="Unverified bol")]},
                rhythm_v195=dict(version="19.5",research_only=True,license="CC BY-NC-SA",culture="hindustani",
                                 standalone_sam_candidates_s=[0.,2.,10.],
                                 phase_chains=[dict(observed_anchors_s=[0.,2.])],
                                 cycle_hypotheses=[dict(start_s=0.,end_s=2.,count_hypothesis="8",period_s=2.,native_rate={})],
                                 tempo_changes=[dict(time_s=2.,kind="possible_tempo_change")]))


class EventTests(unittest.TestCase):
    def test_timeline_is_deterministic_and_preserves_source(self):
        r=fixture()
        snapshot=copy.deepcopy(r)
        a=apply(r)
        self.assertEqual(a,apply(r))
        self.assertEqual({k:v for k,v in r.items() if k!="musical_events_v20"},snapshot)
        self.assertTrue(a["research_only"])
        self.assertEqual(a["recording_sha256"],"a"*64)
        self.assertEqual(len({e["id"] for e in a["events"]}),len(a["events"]))
        self.assertEqual([e["start_s"] for e in a["events"]],sorted(e["start_s"] for e in a["events"]))
        self.assertNotEqual(a["events"][0]["id"],build(dict(snapshot,source_sha256="b"*64))["events"][0]["id"])
        for e in a["events"]:
            self.assertFalse(e["confirmed"])
            self.assertIsNone(e["confidence"])
            self.assertTrue(e["source_locator"].startswith("/"))
            self.assertTrue(0<=e["start_s"]<=e["end_s"]<=10)
        json.dumps(a,allow_nan=False)

    def test_unverified_missing_inputs_and_raw_material_omitted(self):
        a=build(fixture())
        encoded=json.dumps(a)
        for forbidden in ("S G","median_hz","Unverified singer","Unverified bol","never copied"):
            self.assertNotIn(forbidden,encoded)
        phrases=[e for e in a["events"] if e["kind"]=="melodic_phrase_hypothesis"]
        self.assertEqual(phrases[0]["features"]["motif_class_id"],phrases[1]["features"]["motif_class_id"])
        self.assertEqual(a["coverage"]["lyric"]["event_count"],0)
        self.assertIn("not_assessed",a["coverage"]["lyric"]["status"])
        self.assertEqual(a["counts_by_kind"]["sam_candidate"],3)
        self.assertEqual(a["counts_by_kind"]["phase_anchor"],2)

    def test_invalid_times_and_no_score_as_probability(self):
        r=fixture()
        r["rhythm_v195"]["standalone_sam_candidates_s"] += [None,True,-1,11,math.inf]
        r["harmony"]["chord_windows"].append(dict(start_s=2.,end_s=1.))
        r["harmony"]["chord_windows"][0]["template_fit"]=float("nan")
        a=build(r)
        self.assertEqual(a["invalid_timed_rows"],{"chord_window":1,"sam_candidate":5})
        json.dumps(a,allow_nan=False)
        chord=next(e for e in a["events"] if e["kind"]=="chord_window")
        self.assertIsNone(chord["confidence"])
        self.assertIsNone(chord["features"]["template_fit"])
        for bad in [None,math.nan,True,-5]:
            with self.assertRaises(ValueError):
                build(dict(duration_s=bad))

    def test_empty_report_no_invented_events(self):
        a=build(dict(duration_s=10.,melody=None))
        self.assertEqual(a["events"],[])
        self.assertEqual(a["event_id_scope"],"report_local_unverified")
        self.assertIsNone(a["recording_sha256"])


if __name__=="__main__":
    unittest.main()
