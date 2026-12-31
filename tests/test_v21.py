import copy
import json
import unittest

from shrota import musical_evidence_graph as graph


SHA = "a" * 64


def ev(ident, kind, a, b, idx, **features):
    return dict(id=ident, kind=kind, start_s=a, end_s=b, source="test_source",
                source_locator=f"/measurements/{idx}", detector_version="fixture-1",
                features=features, confidence=None, confidence_kind="uncalibrated_or_unavailable",
                certainty="hypothesis_only", alternatives=[])


def report(events, measurements=None, **kwargs):
    return dict(duration_s=100, source_sha256=SHA,
                measurements=measurements if measurements is not None else [{} for _ in events],
                musical_events_v20={"version": "20", "recording_sha256": SHA, "events": events},
                **kwargs)


def relations(g, name):
    return [e for e in g["edges"] if e["relation"] == name]


class V21Tests(unittest.TestCase):
    def test_half_open_temporal_relations_and_stable_provenance(self):
        r = report([ev("a", "raga_window", 0., 3., 0),
                    ev("b", "percussion_attack", 2., 2., 1),
                    ev("c", "vocal_segment", 1., 3., 2),
                    ev("d", "percussion_attack", 3., 3., 3),
                    ev("e", "pitch_gesture", 3., 3., 4)])
        before = copy.deepcopy(r)
        g = graph.apply(r)
        self.assertEqual(before, {k: v for k, v in r.items() if k != "musical_evidence_graph_v21"})
        self.assertEqual(g, graph.apply(r))
        self.assertEqual(g["version"], "21")
        self.assertEqual(g["status"], "evidence_graph_available")
        co = {frozenset((e["from_node"], e["to_node"])) for e in relations(g, "co_occurs")}
        self.assertIn(frozenset(("event:a", "event:b")), co)
        self.assertIn(frozenset(("event:d", "event:e")), co)
        self.assertNotIn(frozenset(("event:a", "event:d")), co)
        self.assertEqual(relations(g, "overlaps")[0]["metrics"]["overlap_s"], 2.)
        ids = {n["id"] for n in g["nodes"]}
        for e in g["edges"]:
            self.assertIn(e["from_node"], ids)
            self.assertIn(e["to_node"], ids)
            self.assertTrue(all(graph.pointer(r, p) is not None for p in e["source_locators"]))
        json.dumps(g, allow_nan=False)

    def test_raga_evidence_resolves_polarity_and_skips_missing(self):
        r = report([ev("a", "melodic_phrase_hypothesis", 0., 2., 0)],
                   raga_intelligence_v197={"candidates": [{
                       "raga": "SyntheticRaga", "status": "candidate",
                       "supported_by": [{"kind": "phrase", "source": "/measurements/0",
                                         "intervals": [{"start_s": 0., "end_s": 2.}]}],
                       "contradicted_by": [{"kind": "direction", "source": "/measurements/0"},
                                           {"kind": "unknown", "source": "/not_available"}]
                   }]})
        g = graph.apply(r)
        self.assertEqual(len(relations(g, "supports_raga_hypothesis")), 1)
        self.assertEqual(len(relations(g, "contradicts_raga_hypothesis")), 1)
        self.assertEqual(g["coverage"]["raga_source_links_skipped"], 1)
        self.assertEqual(len(relations(g, "referenced_by_raga_evidence")), 2)
        self.assertTrue(all(e["certainty"] == "source_reported_heuristic_evidence"
                            for e in relations(g, "supports_raga_hypothesis")))

    def test_cross_table_raga_links_need_exact_candidate_and_interval(self):
        r = report([ev("a", "melodic_phrase_hypothesis", 0., 2., 0,
                       raga="Fixture", method="catalogue_pattern_match"),
                    ev("b", "melodic_phrase_hypothesis", 0., 2., 1,
                       raga="Different", method="catalogue_pattern_match"),
                    ev("c", "melodic_phrase_hypothesis", 0., 1., 2,
                       raga="Fixture", method="catalogue_pattern_match")],
                   raga_intelligence_v197={"candidates": [{
                       "raga": "Fixture",
                       "supported_by": [{"kind": "catalogue_phrase_matches", "source": "/separate_evidence",
                                         "intervals": [{"start_s": 0., "end_s": 2.}]}]}]},
                   separate_evidence={"matches": 1})
        g = graph.apply(r)
        links = relations(g, "shares_candidate_evidence_interval")
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["from_node"], "event:a")
        self.assertEqual(links[0]["certainty"], "candidate_and_interval_match_not_independent_confirmation")

    def test_catalogue_and_reference_recurrence_are_distinct_hypotheses(self):
        events = [ev("a", "melodic_phrase_hypothesis", 0., 3., 0, motif_class_id="m",
                     method="catalogue_pattern_match"),
                  ev("b", "melodic_phrase_hypothesis", 1., 4., 1, motif_class_id="m",
                     method="catalogue_pattern_match"),
                  ev("c", "melodic_phrase_hypothesis", 5., 6., 2, motif_class_id="m",
                     method="catalogue_pattern_match"),
                  ev("d", "melodic_phrase_hypothesis", 9., 10., 3, motif_class_id="m",
                     method="learned_boundary_proposal")]
        ref = dict(reference_id="local_fixture", recording_sha256="b"*64,
                   matches=[dict(reference_id="local_fixture", start_s=a, end_s=b,
                                 mean_cost_cents=20.) for a, b in ((0., 1.), (5., 6.))])
        self_ref = dict(ref, recording_sha256=SHA)
        r = report(events, melody={"contour_dtw": {"matches": [ref, self_ref]}})
        g = graph.apply(r)
        self.assertEqual(len(relations(g, "shared_catalogue_class")), 1)
        self.assertEqual(len(relations(g, "shared_independent_reference_match")), 1)
        self.assertEqual(g["coverage"]["invalid_reference_matches_skipped"], 2)
        self.assertEqual(relations(g, "shared_catalogue_class")[0]["certainty"],
                         "candidate_recurrence_not_exact_motif")

    def test_lyric_alignment_requires_review_and_does_not_copy_text(self):
        p = {"source": "user_provided", "timing_verified": True,
             "reviewed": True, "recording_sha256": SHA}
        a = ev("a", "lyric_span", 1., 2., 0, provenance=p)
        fake = ev("b", "lyric_span", 1., 2., 1, provenance=dict(p, reviewed=False))
        r = report([a, fake, ev("orn", "ornament_hypothesis", 1., 2., 2),
                    ev("sam", "sam_candidate", 1.5, 1.5, 3)],
                   measurements=[dict(start_s=1., end_s=2., provenance=p, text="PRIVATE_TEST_TEXT"),
                                 {}, {}, {}])
        g = graph.apply(r)
        self.assertEqual(g["coverage"]["verified_lyric_events"], 1)
        self.assertEqual(g["coverage"]["unverified_lyric_events"], 1)
        self.assertEqual(len(relations(g, "ornament_word_overlap")), 1)
        self.assertEqual(len(relations(g, "rhythm_word_overlap")), 1)
        self.assertFalse(any("event:b" in (e["from_node"], e["to_node"]) for e in g["edges"]))
        self.assertNotIn("PRIVATE_TEST_TEXT", json.dumps(g))
        self.assertFalse(g["capabilities"]["verified_lyric_emphasis_or_interpretation"])

    def test_chord_candidates_are_not_resolution(self):
        r = report([ev("a", "chord_window", 0., 1., 0, chord_candidate="C major"),
                    ev("b", "chord_window", 1., 2., 1, chord_candidate="F major"),
                    ev("c", "chord_window", 2., 3., 2, chord_candidate=None)])
        g = graph.apply(r)
        self.assertEqual(len(relations(g, "adjacent_chord_candidate_change")), 1)
        self.assertFalse(g["capabilities"]["verified_harmonic_resolution"])

    def test_absence_invalid_input_and_density_bound(self):
        self.assertEqual(graph.apply({"duration_s": 10})["status"], "missing_v20_events")
        self.assertEqual(graph.apply(report([]))["status"], "no_timed_events")
        a = ev("a", "pulse_window", 0., 2., 0)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            graph.apply(report([a, a]))
        with self.assertRaisesRegex(ValueError, "interval"):
            graph.apply(report([dict(a, end_s=101.)]))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            r = report([a]); r["musical_events_v20"]["recording_sha256"] = "b"*64
            graph.apply(r)
        events = [ev(str(i), "wide_kind_" + str(i), 0., 10., i) for i in range(50)]
        r = report(events)
        g = graph.apply(r)
        self.assertGreater(g["coverage"]["bounded_overlap_events"], 0)
        self.assertLessEqual(len(relations(g, "overlaps")), len(events) * graph.MAX_OVERLAP_PARTNERS)


if __name__ == "__main__":
    unittest.main()
