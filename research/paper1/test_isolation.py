"""Regression checks that disabled pilot modules never see their inputs."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import adapter


class Isolation(unittest.TestCase):
    def setUp(self):
        self.row = {"id": "clip", "metadata": {}, "audio": "/unavailable/clip.wav",
                    "questions": [{"id": "raga", "question": "Which raga is performed?"}]}

    def test_metadata_never_reads_audio_or_feature_arrays(self):
        del self.row["audio"]
        with patch.object(adapter.audio, "decode", side_effect=AssertionError), \
             patch.object(np, "load", side_effect=AssertionError), \
             patch.object(adapter, "local_llm", return_value={"raga": None, "assessment": "Unknown"}):
            result = adapter.predict(self.row, "metadata", Path("/unavailable"))
        self.assertIsNone(result["answers"][0]["answer"])

    def test_audio_rejects_metadata_before_reading_media(self):
        with self.assertRaisesRegex(ValueError, "contains metadata"):
            adapter.predict(self.row, "audio", Path("/unavailable"))

    def test_raga_corroboration_when_inventory_is_uninformative(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = np.arange(6000) * .01
            np.savez(root/"clip-pitch.npz", times=clock, hz=np.full(len(clock), 150.))
            phrase = {"decoded_phrases": [], "raga_context": {"ranking": []}}
            features = ("A", [(0, 15, "A"), (15, 30, "A"), (30, 45, "B")])
            def ranking(feature, model):
                return [{"raga": feature}]
            with patch.object(adapter.phrase_pipeline, "apply_model", return_value=phrase), \
                 patch.object(adapter.raga_model, "recording_features", return_value=features), \
                 patch.object(adapter.raga_model, "load_model", return_value={}), \
                 patch.object(adapter.raga_model, "rank_features", side_effect=ranking):
                result = adapter.predict(self.row, "no_rhythm", root)
                self.assertEqual(result["perception"]["raga"], "A")
                features[1][1] = (15, 30, "B")
                result = adapter.predict(self.row, "no_rhythm", root)
                self.assertNotIn("raga", result["perception"])

    def test_multilabel_taal_uses_only_passing_candidates(self):
        passing = [{"label": "ektaal"}, {"label": "teentaal"}]
        self.assertEqual(adapter.select_taal(passing, "16", "full"), ("Teentaal", "cycle_count_agreement"))
        self.assertIsNone(adapter.select_taal(passing, "10", "full")[0])
        self.assertIsNone(adapter.select_taal(passing, "16", "no_retrieval")[0])
        self.assertEqual(adapter.select_taal(passing, "16", "no_verification")[0], "Ektaal")
        self.assertIsNone(adapter.select_taal([], "16", "full")[0])
        self.assertIsNone(adapter.select_taal([{"label":"dhamar"},{"label":"deepchandi"}], "14", "full")[0])

    def test_disabled_calls(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            n = 6000
            t = .01 * np.arange(n)
            hz = 150 * 2 ** ((np.arange(n)//25 % 12)/12)
            np.savez(path/"clip-pitch.npz", times=t, hz=hz)
            # With no rhythm module, no corresponding file is required.
            with patch.object(adapter.rhythm_window, "infer", side_effect=AssertionError), \
                 patch.object(adapter.taal_model, "infer_recording", side_effect=AssertionError):
                result = adapter.predict(self.row, "no_rhythm", path)
                self.assertNotIn("sam_s", result["perception"])
            np.savez(path/"clip-rhythm.npz", time_s=t, onset_flux=np.zeros((n,6)))
            with patch.object(adapter.phrase_pipeline, "apply_model", side_effect=AssertionError):
                result = adapter.predict(self.row, "no_phrases", path)
                self.assertNotIn("phrases", result["perception"])
            with patch.object(adapter.music_knowledge, "retrieve", side_effect=AssertionError):
                adapter.predict(self.row, "no_retrieval", path)


if __name__ == "__main__":
    unittest.main()
