import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from shrota import open_corpus, raga_joint
from shrota.tonic import cents_distance

try:
    import scipy  # noqa: F401
except ImportError:
    scipy = None

SCALES = {"A": [0, 2, 4, 7, 9], "B": [0, 1, 5, 7, 8], "C": [0, 3, 5, 6, 10]}


def contour(raga, sa, seed, seconds=40):
    rng = np.random.default_rng(seed)
    notes = []
    while len(notes)*.24 < seconds:
        notes += [0]+list(rng.choice(SCALES[raga], 3))+[0]
    hz = np.repeat(sa*2**(np.array(notes)/12), 12)
    hz = hz*2**(rng.normal(0, .05, len(hz))/12)
    hz[::60] = 0
    return np.arange(len(hz))*.02, hz


def corpus(root):
    rows = []
    for split, count in (("train", 6), ("validation", 2), ("test", 2)):
        for raga in SCALES:
            for i in range(count):
                seed = len(rows)
                sa = 120*2**((seed*5 % 12)/12)
                times, hz = contour(raga, sa, seed)
                np.savez(root/f"{seed}.npz", times=times, hz=hz)
                rows.append(dict(id=str(seed), raga=raga, artist=f"{split}-{i}", split=split, sa_hz=sa,
                                 file=f"{seed}.npz", feature_sha256=hashlib.sha256(hz.tobytes()).hexdigest()))
    path = root/"manifest.json"
    path.write_text(json.dumps(dict(complete=True, source="synthetic", recordings=rows)))
    return path, rows


class FeatureTests(unittest.TestCase):
    def test_transposition_rotates_candidates(self):
        _, hz = contour("A", 150, 1)
        x, t, f = raga_joint.features(hz)
        x2, t2, f2 = raga_joint.features(hz*2**(3/12))
        self.assertEqual(x.shape, (12, raga_joint.MELODY_DIM))
        self.assertEqual(t.shape, (12, raga_joint.TONIC_DIM))
        moved = [int(np.argmin([cents_distance(g, v*2**(3/12)) for g in f2])) for v in f]
        np.testing.assert_allclose(x2[moved], x, atol=1e-6)
        # The last 12 tonic columns encode the absolute octave position of Sa.
        np.testing.assert_allclose(t2[moved, :-12], t[:, :-12], atol=1e-6)

    def test_held_note_phrases_ignore_ornament(self):
        def held(notes):
            midi = np.repeat([60+n for n, _ in notes], [d for _, d in notes]).astype(float)
            return raga_joint._phrases(midi, np.ones(len(midi), dtype=bool))[0]
        plain = held([(0, 20), (4, 20), (7, 20)])
        self.assertEqual(plain[0, 4, 7], 1)
        np.testing.assert_array_equal(held([(0, 20), (2, 4), (4, 20), (5, 4), (7, 20)]), plain)

    def test_sparse_pitch_abstains_and_bad_pitch_is_rejected(self):
        self.assertIsNone(raga_joint.features(np.zeros(2000)))
        with self.assertRaises(ValueError):
            raga_joint.features(np.full(2000, np.nan))


def open_index(root, **changes):
    row = dict(id="open-1", raga="A", artist="new singer", files="one.wav|two.wav", sa_hz="150", sa_source="drone",
               license="CC BY 4.0", source_url="https://example.org/1")
    row.update(changes)
    path = root/"index.csv"
    path.write_text(",".join(row)+"\n"+",".join(row.values())+"\n")
    return path


def open_features(root, name="extra", **changes):
    for n in ("one.wav", "two.wav"):
        (root/n).write_bytes(n.encode())
    pitch = np.repeat(contour("A", 150, 55)[1], 2)
    return open_corpus.build(open_index(root, **changes), root, root/name, extract=lambda _: pitch)


class OpenCorpusTests(unittest.TestCase):
    def test_joins_movements_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            manifest = open_features(Path(temp))
            record = json.loads(manifest.read_text())["recordings"][0]
            self.assertEqual((record["license"], record["sa_source"], record["split"]), ("CC BY 4.0", "drone", "train"))
            self.assertEqual(len(record["audio_sha256"]), 2)
            with np.load(manifest.parent/record["file"]) as z:
                self.assertTrue(np.all(np.diff(z["times"]) > 0))
                self.assertEqual(len(z["times"]), len(z["hz"]))

    def test_rejects_unlicensed_audio(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "not in the open list"):
                open_corpus.read_index(open_index(Path(temp), license="unknown"))


@unittest.skipUnless(scipy, "training needs scipy")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.manifest, cls.rows = corpus(cls.root)
        cls.model = cls.root/"model.npz"
        raga_joint.train(cls.manifest, cls.model)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_recovers_sa_and_raga_on_held_out_artists(self):
        result = raga_joint.benchmark(self.manifest, self.model)
        self.assertEqual(result["recordings"], 6)
        self.assertEqual(result["counts"]["sa_and_raga"], 6)

    def test_version_one_models_still_load(self):
        with np.load(self.model) as z:
            meta, arrays = json.loads(str(z["meta"])), {k: z[k] for k in ("melody", "tonic", "bias")}
        meta["version"] = 1
        arrays["melody"] = arrays["melody"][:raga_joint.BASE_DIM]
        old = self.root/"old.npz"
        np.savez(old, meta=json.dumps(meta), **arrays)
        self.assertIsNotNone(raga_joint.rank(*contour("A", 150, 5), raga_joint.load(old)))
        meta["version"] = 2
        np.savez(self.root/"mixed.npz", meta=json.dumps(meta), **arrays)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            raga_joint.load(self.root/"mixed.npz")

    def test_benchmark_rejects_training_artist(self):
        data = json.loads(self.manifest.read_text())
        for r in data["recordings"]:
            if r["artist"] == "train-0":
                r["split"] = "test"
        changed = self.root/"leak.json"
        changed.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "used for training"):
            raga_joint.benchmark(changed, self.model)

    def test_training_refuses_test_fold_and_overwrite(self):
        with self.assertRaises(ValueError):
            raga_joint.train(self.manifest, self.root/"other.npz", ("train", "test"))
        with self.assertRaises(ValueError):
            raga_joint.train(self.manifest, self.model)

    def test_extra_recordings_train_but_never_share_a_test_artist(self):
        extra = open_features(self.root)
        summary = raga_joint.train(self.manifest, self.root/"extra.npz", extra=[extra])
        self.assertEqual(summary["recordings"], 25)
        self.assertIn("new singer", raga_joint.load(self.root/"extra.npz")[0]["training_artists"])
        with self.assertRaisesRegex(ValueError, "test fold"):
            raga_joint.train(self.manifest, self.root/"bad.npz", extra=[open_features(self.root, "bad", artist="test-0")])

    def test_new_ragas_need_permission(self):
        extra = open_features(self.root, "new-raga", raga="D")
        with self.assertRaisesRegex(ValueError, "not in the main corpus"):
            raga_joint.train(self.manifest, self.root/"refused.npz", extra=[extra])
        raga_joint.train(self.manifest, self.root/"wider.npz", extra=[extra], new_ragas=True)
        self.assertEqual(raga_joint.load(self.root/"wider.npz")[0]["labels"], ["A", "B", "C", "D"])

    def test_balance_gives_each_raga_and_recording_equal_weight(self):
        w = raga_joint._balance(["a", "a", "b", "c"], ["X", "X", "X", "Y"])
        np.testing.assert_allclose(w, [.125, .125, .25, .5])

    def test_report_evidence_is_added_without_changing_existing_fields(self):
        times, hz = contour("B", 200, 99)
        melody = dict(sa_hz=150., raga_hypotheses=[], contour=dict(first_s=0., hop_s=.02, hz=[v or None for v in hz.tolist()]))
        report = raga_joint.apply_model(dict(melody=dict(melody)), self.model)
        added = report["melody"].pop("joint_sa_raga")
        self.assertEqual(report["melody"], melody)
        self.assertEqual(added["raga"], "B")
        self.assertLess(cents_distance(added["sa_hz"], 200), 50)
        self.assertFalse(added["agrees_with_report_sa"])
        self.assertFalse(added["confirmed"])
        json.dumps(report, allow_nan=False)

    def test_missing_contour_abstains(self):
        report = raga_joint.apply_model(dict(melody=dict(sa_hz=None)), self.model)
        self.assertEqual(report["melody"]["joint_sa_raga"]["status"], "insufficient_pitch")


if __name__ == "__main__":
    unittest.main()
