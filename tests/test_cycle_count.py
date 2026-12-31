import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from shrota import cycle_count

try:
    import scipy  # noqa: F401
except ImportError:
    scipy = None


def drums(count, matra_s, seconds=130, seed=0):
    """Synthetic theka: a low stroke on the first matra and a pattern of high strokes."""
    rng = np.random.default_rng(seed)
    flux = rng.uniform(0, .02, (seconds*100, 6))
    strokes = np.random.default_rng(count).integers(0, 6, count)
    for i, t in enumerate(np.arange(.5, seconds-1, matra_s)):
        k = int(t*100)
        flux[k:k+3, strokes[i % count]] += 1
        if i % count == 0:
            flux[k:k+3, :2] += 2
    return flux.astype(np.float32), np.arange(.5, seconds-1, matra_s*count)


def corpus(root):
    rows = []
    for split, singers in (("train", 3), ("development_test", 1)):
        for singer in range(singers):
            for count in (7, 10, 16):
                name, matra = f"{split}-{singer}-{count}", .3+.01*singer
                flux, sams = drums(count, matra, seed=len(rows))
                path = root/f"{name}.npz"
                np.savez(path, onset_flux=flux, time_s=.02+np.arange(len(flux))*.01, sam_reference_s=sams)
                rows.append(dict(mbid=name, artist=f"{split}-{singer}", split=split, culture="hindustani",
                                 source="demucs_drums", feature_file=path.name,
                                 feature_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 tempo_segments=[dict(start_s=0., end_s=129., matras_per_minute=60/matra, matras_per_cycle=count)]))
    (root/"manifest.json").write_text(json.dumps(dict(complete=True, license="test", clock=dict(hop_s=.01), recordings=rows)))


@unittest.skipUnless(scipy, "training needs scipy")
class CycleCountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        corpus(cls.root)
        cls.path = cls.root/"model.npz"
        cls.check = cycle_count.train(cls.root, cls.path, cls.root/"manifest.json")
        cls.model = cycle_count.load(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_counts_and_tempo_of_unheard_performers(self):
        self.assertEqual((self.check["sections"], self.check["correct"]), (9, 9))
        out = cycle_count.benchmark(self.root, self.path, ("development_test",))
        self.assertEqual((out["sections"], out["correct"]), (3, 3))
        for d in out["details"]:
            self.assertLess(abs(d["predicted_rate"]/d["rate"]-1), .04)

    def test_result_is_an_unconfirmed_hypothesis(self):
        out = cycle_count.infer(drums(10, .31, 60)[0], self.model)
        self.assertEqual((out["count"], out["conventional_taal"], out["confirmed"]), (10, "Jhaptal", False))
        json.dumps(out, allow_nan=False)

    def test_timeline_follows_a_change_of_cycle(self):
        flux = np.concatenate([drums(10, .31, 180)[0], drums(16, .31, 180)[0]])
        windows = cycle_count.timeline(flux, self.model)
        self.assertEqual(len(windows), 11)
        self.assertEqual((cycle_count.pool(windows, 0, 150), cycle_count.pool(windows, 210, 360)), (10, 16))
        self.assertIsNone(cycle_count.pool(windows, 400, 500))

    def test_silence_abstains_and_bad_input_is_rejected(self):
        self.assertIsNone(cycle_count.infer(np.zeros((6000, 6)), self.model))
        for bad in (np.zeros((100, 6)), np.full((6000, 6), np.nan), -np.ones((6000, 6))):
            with self.assertRaises(ValueError):
                cycle_count.infer(bad, self.model)

    def test_benchmark_refuses_training_recordings_and_train_refuses_overwrite(self):
        with self.assertRaisesRegex(ValueError, "used for training"):
            cycle_count.benchmark(self.root, self.path, ("train",))
        with self.assertRaises(ValueError):
            cycle_count.train(self.root, self.path)


if __name__ == "__main__":
    unittest.main()
