import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from shrota import sam_model as sam
from shrota.provenance import sha256_file


class SamTests(unittest.TestCase):
    def test_one_to_one_and_unknown(self):
        np.testing.assert_array_equal(sam.event_counts([1., 1.03, 2.3], [1., 2.], .07), [1, 2, 1])
        np.testing.assert_array_equal(sam.event_counts([.95, 1.06], [1., 1.1], .07), [2, 0, 0])
        t = .02 + np.arange(300)*.01
        y = np.full(300, -1)
        y[100] = 1
        y[126:200] = 0
        result = sam.evaluate_indices(np.array([10, 100, 150]), y, t, t[[100]])
        self.assertEqual(result["ignored"], 1)
        np.testing.assert_array_equal(result["counts"][0], [1, 1, 0])

    def test_peak_suppression_is_label_blind(self):
        scores = np.zeros(300)
        scores[[30, 40, 150]] = [.8, .9, .7]
        np.testing.assert_array_equal(sam.peaks(scores, .5), [40, 150])

    def test_chunk_inference(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional torch")
        torch.set_num_threads(1)
        torch.manual_seed(5)
        x = np.random.default_rng(5).random((1200, 6)).astype(np.float32)
        model = sam.network()
        np.testing.assert_allclose(sam.predict(model, x, chunk=256),
                                   sam.predict(model, x, chunk=1200), atol=1e-6)

    def test_manifest_and_training_smoke(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("Optional torch")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corpus = root/"corpus"
            corpus.mkdir()
            rows = []
            for i, split in enumerate(sam.SPLITS):
                t = .02 + np.arange(600)*.01
                x = np.random.default_rng(i).random((600, 6)).astype(np.float32)
                y = np.zeros(600, dtype=np.int8)
                y[[100, 300, 500]] = 1
                y[:50] = -1
                p = corpus/f"{i}.npz"
                np.savez_compressed(p, onset_flux=x, time_s=t, sam_target=y, sam_reference_s=t[y == 1])
                rows.append(dict(mbid=str(i), culture="hindustani", split=split, group=str(i),
                                 recording_sha256=str(i), source="demucs_drums", frames=600,
                                 feature_file=p.name, feature_sha256=sha256_file(p),
                                 positive=3, negative=547, unknown=50, reference_sam_count=3))
            d = dict(version=1, license=sam.LICENSE, research_only=True, complete=True,
                     inventory_sha256="synthetic", clock=dict(first_s=sam.FIRST, hop_s=sam.CLOCK, bands_hz=sam.BANDS),
                     target_encoding=dict(unknown=-1, negative=0, positive=1), recordings=rows)
            path = corpus/"manifest.json"
            path.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                sam.corpus([corpus, corpus], "hindustani")
            rows[1]["group"] = rows[0]["group"]
            path.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError, "leakage"):
                sam.corpus([corpus], "hindustani")
            rows[1]["group"] = "1"
            path.write_text(json.dumps(d))
            model = root/"model"
            report = sam.train([corpus], "hindustani", model, epochs=1, steps=1, batch=2, threads=1)
            self.assertEqual(report["split_counts"], dict.fromkeys(sam.SPLITS, 1))
            result = sam.evaluate([corpus], model, root/"report.json", threads=1, recurrence=True)
            self.assertEqual(result["recordings"], 1)
            self.assertEqual(set(result["methods"]), {"learned", "accent", "v19_accent_grid_proxy"})
            path.write_text(json.dumps(d)+"\n")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                sam.evaluate([corpus], model, root/"another.json", threads=1)
