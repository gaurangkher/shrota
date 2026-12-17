import json
from pathlib import Path
import tempfile
import unittest
from shrota.corpus import NAMES
from shrota.melody import SCALES, PHRASES
from shrota.musical import SOURCES, hypotheses, mark_hypotheses
from shrota.raga_catalog import extend_catalog

class RagaCatalogTests(unittest.TestCase):
    def test_corpus_labels_and_related_ragas(self):
        self.assertFalse(set(NAMES.values()) - set(SCALES))
        self.assertGreaterEqual(len(SCALES), 50)
        self.assertEqual(SCALES["Bhoopali"], SCALES["Deshkar"])
        self.assertNotEqual(SCALES["Yaman"], SCALES["Yaman Kalyan"])
        self.assertIn("Yaman", SCALES)

    def test_scale_only_does_not_certify_raga(self):
        m = dict(swara_fraction=dict.fromkeys(SCALES["Abhogi"],.2), notes=[])
        m["raga_hypotheses"] = hypotheses(m)
        mark_hypotheses(m, [])
        a = next(x for x in m["raga_hypotheses"] if x["name"]=="Abhogi")
        self.assertEqual(a["evidence_status"], "scale_only")
        self.assertEqual(a["phrase_evidence"]["templates_available"], 0)

    def test_extension_and_reject_collision(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"catalog.json"
            entry = dict(name="Test Profile", scale="SRGPD", source="https://example.org", phrases=[[0,2,4]])
            p.write_text(json.dumps([entry]))
            try:
                extend_catalog(p)
                self.assertEqual(SCALES[entry["name"]], entry["scale"])
                with self.assertRaises(ValueError): extend_catalog(p)
            finally:
                for mapping in (SCALES, PHRASES, SOURCES): mapping.pop(entry["name"],None)
