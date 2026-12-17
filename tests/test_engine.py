import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import wave

import numpy as np

from shrota import analyze
from shrota.audio import RATE, features
from shrota.rhythm import rhythm


def scale(sa=165):
    t = np.arange(RATE//2)/RATE
    return np.concatenate([.6*np.sin(2*np.pi*sa*2**(i/12)*t)*np.hanning(len(t))
                           for i in [0, 2, 4, 6, 7, 9, 11, 12, 7, 0, 0]])


def clicks(accents, bpm=100):
    rng = np.random.default_rng(17)
    beat = np.zeros(round(RATE*60/bpm))
    beat[1200:1680] = rng.uniform(-1, 1, 480)*np.hanning(480)
    return np.concatenate([beat*a for a in accents]*6)


class EngineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"demo audio.wav"

    def write(self, signal):
        with wave.open(str(self.path), "wb") as out:
            out.setparams((1, 2, RATE, 0, "NONE", ""))
            out.writeframes((signal*32767).astype("<i2").tobytes())
        return self.path

    def test_silence(self):
        data = analyze(self.write(np.zeros(RATE*6)))
        self.assertIsNone(data["melody"]["sa_hz"])
        self.assertIsNone(data["rhythm"]["bpm"])
        self.assertEqual(data["melody"]["raga_candidates"], [])

    def test_single_tone(self):
        data = analyze(self.write(.4*np.sin(2*np.pi*180*np.arange(RATE*6)/RATE)))
        self.assertAlmostEqual(data["melody"]["sa_hz"], 180, delta=1)
        self.assertFalse(data["melody"]["raga_candidates"])
        self.assertIsNone(data["rhythm"]["bpm"])

    def test_scale(self):
        for sa in (135, 165, 205):
            m = analyze(self.write(scale(sa)))["melody"]
            self.assertAlmostEqual(m["sa_hz"], sa, delta=1)
            self.assertEqual(m["raga_candidates"][0]["name"], "Yaman")
            self.assertEqual([n["swara"] for n in m["notes"][:8]], list("SRGMPDNS"))
            self.assertAlmostEqual(m["notes"][1]["start_s"], .5, delta=.08)

    def test_formats(self):
        self.write(scale())
        for ext in ("mp3", "flac", "m4a"):
            path = self.path.with_suffix("."+ext)
            subprocess.run(["ffmpeg", "-v", "error", "-i", self.path, path], check=True)
            data = analyze(path, sa_hz=165)
            json.dumps(data, allow_nan=False)
            self.assertEqual(data["melody"]["sa_source"], "manual")
            self.assertEqual(data["melody"]["raga_candidates"][0]["name"], "Yaman")

    def test_cycles(self):
        for n in [6, 7, 8, 10, 12, 14, 16]:
            data = rhythm(features(clicks([1]+[.24]*(n-1)))[1])
            self.assertAlmostEqual(data["bpm"], 100, delta=1)
            self.assertEqual(data["cycle_candidates"][0]["beats"], n)

    def test_uniform(self):
        for bpm in (55, 92, 138):
            data = rhythm(features(clicks([1]*6, bpm))[1])
            self.assertAlmostEqual(data["bpm"], bpm, delta=1)
            self.assertFalse(data["cycle_candidates"])

    def test_errors(self):
        self.path.write_text("invalid")
        with self.assertRaises(ValueError):
            analyze(self.path)
        with self.assertRaises(ValueError):
            analyze(self.path, float("nan"))

    def test_mixed_cli(self):
        signal = .32*clicks([1]+[.2]*7, 120)
        self.write(signal + np.resize(scale(), len(signal)))
        import sys
        command = [sys.executable, "-m", "shrota", str(self.path)]
        report = json.loads(subprocess.check_output(command))
        self.assertAlmostEqual(report["melody"]["sa_hz"], 165, delta=1)
        self.assertEqual(report["rhythm"]["bpm"], 120)
        self.assertEqual(report["rhythm"]["cycle_candidates"][0]["beats"], 8)
        original = self.path.read_bytes()
        self.assertNotEqual(subprocess.run(command+["-o", str(self.path)],
                                           capture_output=True).returncode, 0)
        self.assertEqual(self.path.read_bytes(), original)

    def test_no_peak_regression(self):
        from shrota.audio import pitch, WINDOW
        x = np.arange(WINDOW)
        hz = pitch(np.array([x, np.zeros_like(x), np.sin(x*.001)]))
        np.testing.assert_array_equal(hz, 0)

    def test_separation(self):
        from shrota.separation import split
        sound = scale()
        harmonic, percussion = split(sound)
        np.testing.assert_allclose(harmonic+percussion, sound, atol=1e-6)
        self.assertGreater(np.linalg.norm(harmonic), np.linalg.norm(percussion))

    def test_neural_bass(self):
        from shrota.neural import track
        t = np.arange(RATE)/RATE
        tone = sum(np.sin(2*np.pi*240*k*t)/k for k in range(1, 6))
        hz = track(tone + 1.3*np.sin(2*np.pi*90*t))
        self.assertGreater(np.mean(abs(hz-240) < 3), .9)

    def test_phrase(self):
        from shrota.melody import phrase_hits
        notes = [dict(swara=s, octave=o, start_s=i, end_s=i+.9)
                 for i,(s,o) in enumerate(zip("NRG", [-1,0,0]))]
        self.assertTrue(phrase_hits(notes, "Yaman"))
        notes[0]["octave"] = 0
        self.assertFalse(phrase_hits(notes, "Yaman"))

    def test_grouping(self):
        from shrota.rhythm import grouping
        profile = np.zeros(14)
        profile[[0, 5, 7, 10]] = 1
        fits = grouping(np.tile(profile, 5), 14)
        self.assertEqual(fits[0]["name"], "Dhamar")
        self.assertGreater(fits[0]["boundary_fit"], fits[1]["boundary_fit"])

    def test_stem_inputs(self):
        directory = self.path.parent
        self.write(scale()).rename(directory/"vocals.wav")
        self.write(np.zeros(len(scale()))).rename(directory/"drums.wav")
        data = analyze(self.write(scale()), stem_dir=directory, window_s=4, contour=True)
        self.assertTrue(data["analysis_quality"]["isolated_stems"])
        self.assertEqual(len(data["sections"]), 2)
        self.assertIsNone(data["rhythm"]["bpm"])
        self.assertIn("contour", data["melody"])
        self.assertIn("windows", data["vocalists"])
        self.assertEqual(data["tabla"]["strokes"],[])
        self.assertIn("ornaments", data["melody"])
        with self.assertRaises(ValueError):
            analyze(self.write(scale()[:RATE]), stem_dir=directory)

    def test_demucs_wav_writer(self):
        try:
            import torch
            import soundfile as sf
            from demucs.audio import prevent_clip  # noqa: F401
        except ImportError:
            self.skipTest("Optional model dependencies not installed")
        from unittest.mock import patch
        from shrota.demucs_runner import save_wav

        # A stereo stem must survive export without calling the TorchCodec path.
        stem = torch.tensor([[.1, -.2, .3], [-.4, .5, -.6]])
        with patch("torchaudio.save", side_effect=ImportError("TorchCodec missing")):
            save_wav(stem, self.path, 44100, as_float=True)
        samples, rate = sf.read(self.path, dtype="float32", always_2d=True)
        self.assertEqual(rate, 44100)
        self.assertEqual(sf.info(self.path).subtype, "FLOAT")
        np.testing.assert_allclose(samples, stem.numpy().T, atol=1e-7)

    def test_crepe_progress_and_model(self):
        try:
            import torch
            import torchcrepe
        except ImportError:
            self.skipTest("Optional model dependencies not installed")
        from unittest.mock import patch
        from shrota.pretrained import crepe_track

        messages = []
        audio = np.full(RATE, .1, dtype=np.float32)
        def predict(signal, rate, hop, fmin, fmax, **kwargs):
            self.assertEqual(kwargs["model"], "tiny")
            self.assertEqual(kwargs["device"], "cpu")
            count = 1 + signal.shape[-1]//hop
            kwargs["decoder"](torch.zeros(1, 360, count))
            return torch.full((1,count), 220.), torch.ones(1,count)
        with patch.object(torchcrepe, "predict", side_effect=predict), \
                patch.object(torchcrepe.decode, "viterbi", return_value=None):
            hz = crepe_track(audio, model="tiny", progress=messages.append)
        self.assertTrue(np.all(hz == 220.))
        self.assertEqual(len(hz), (RATE-960)//120+1)
        self.assertTrue(any("100.0%" in s for s in messages))

    def test_sparse_withholds_scale_match(self):
        data = analyze(self.write(np.r_[scale(), np.zeros(20*RATE)]), sa_hz=165)
        self.assertIn("Sparse stable melody", data["analysis_quality"]["warnings"])
        self.assertFalse(data["melody"]["raga_candidates"])

    def test_pulse_change(self):
        sound = np.r_[clicks([1,1], 90), clicks([1,1,1], 135)]
        data = analyze(self.write(sound), window_s=8)
        for section, bpm in zip(data["sections"], [90, 135]):
            self.assertAlmostEqual(section["rhythm"]["bpm"], bpm, delta=1)

    def test_spectral_cycle(self):
        from shrota.evidence import cycle_evidence, band_onsets
        t = np.arange(round(RATE*.6))/RATE
        envelope = np.zeros(len(t))
        envelope[1200:1680] = np.hanning(480)
        low = .8*envelope*np.sin(2*np.pi*100*t)
        high = .8*envelope*np.sin(2*np.pi*2000*t)
        data = band_onsets(np.tile(np.concatenate([low]+[high]*7),6))
        hits = cycle_evidence(data, [{"bpm":100}, {"bpm":200}])
        self.assertTrue(any(c["pulses"]==8 for c in hits))
        self.assertTrue(any(a["pulses"]==16 for c in hits for a in c["alternative_countings"]))
        uniform = band_onsets(clicks([1]*8, 100))
        self.assertFalse(cycle_evidence(uniform,[{"bpm":100}]))

    def test_pulse_relationship(self):
        from shrota.evidence import transitions
        changes = transitions([dict(start_s=0,rhythm={"bpm":150.8}),
                               dict(start_s=30,rhythm={"bpm":56.5})])
        self.assertEqual(changes[0]["interpretation"],"related pulse levels")
        self.assertFalse(changes[0]["confirmed_taal_change"])

    def test_tonic_sources(self):
        from shrota.evidence import tonal_sources
        evidence = tonal_sources(np.full(200,220.), np.full(200,98.))
        self.assertEqual(set(evidence), {"melody","bass"})
        self.assertAlmostEqual(evidence["bass"]["candidates"][0]["hz"],196,delta=1)

    def test_bihag_direction(self):
        from shrota.melody import phrase_hits
        notes = [dict(swara=s, octave=0, start_s=.1*i, end_s=.1*(i+1))
                 for i,s in enumerate("PMPGmG")]
        self.assertTrue(phrase_hits(notes,"Bihag"))
        self.assertFalse(phrase_hits(notes[::-1],"Bihag"))
