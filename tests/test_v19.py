import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from shrota.audio import RATE
from shrota.percussion_v19 import BANDS, FIRST, onset_envelope, discover_window, analyze_envelope, analyze_signal
from shrota.cache import cache_identity, measurement_snapshot


def periodic(accented):
    x=np.zeros((4500,len(BANDS)))
    for i,t in enumerate(range(25,len(x)-4,50)):
        x[t:t+4,:]=[4,1,.4,1,1,1] if accented and i%8==0 else [.3,.8,1,1,1,1]
    return x


class V19Tests(unittest.TestCase):
    def test_clock_and_bands(self):
        x=np.zeros(2*RATE)
        x[RATE]=1
        y=onset_envelope(x)
        self.assertEqual(y.shape,(197,6))
        self.assertTrue(np.all(y>=0))
        self.assertLess(abs(FIRST+np.argmax(y.sum(axis=1))*.01-1),.04)
        self.assertEqual(onset_envelope(np.zeros(20)).shape,(0,6))
        self.assertFalse(onset_envelope(np.zeros(RATE)).any())

    def test_independent_cycles_and_ambiguity(self):
        pulses,cycles,status=discover_window(periodic(True))
        self.assertEqual(status,"cycle_hypotheses")
        self.assertTrue(any(abs(c["period_s"]-4)<.05 for c in cycles))
        self.assertTrue(any(abs(p["bpm"]-120)<1 for p in pulses))
        for c in cycles:self.assertTrue(c["alternative_countings"])
        # Flat pulse patterns are not evidence of a longer accent cycle.
        self.assertFalse(discover_window(periodic(False))[1])
        self.assertEqual(discover_window(np.zeros((4500,6)))[2],"insufficient_activity")

    def test_report_and_proxies(self):
        r=analyze_envelope(periodic(True),"hpss_percussive_proxy",window_s=20,hop_s=10)
        self.assertFalse(r["source_isolated"])
        self.assertFalse(r["taal_confirmed"])
        self.assertFalse(r["sam_confirmed"])
        self.assertEqual(r["onset_clock"]["frames"],4500)
        self.assertEqual(len(r["onset_flux"]),4500)
        self.assertEqual(r["windows"][1]["start_s"],10.02)
        json.dumps(r,allow_nan=False)
        with self.assertRaises(ValueError):analyze_envelope(periodic(True),"invalid")
        with self.assertRaises(ValueError):analyze_envelope(np.full((2000,6),np.nan),"mix_proxy")
        with self.assertRaises(ValueError):analyze_envelope(periodic(True),"mix_proxy",hop_s=0)
        r=analyze_signal(np.zeros(RATE),"demucs_drums",include_envelope=False)
        self.assertNotIn("onset_flux",r)
        self.assertEqual(r["status"],"insufficient_evidence")

    def test_cache_opt_in_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"fixture.wav";p.write_bytes(b"fixture")
            args=(p,"mix",None,"periodic","full",30)
            self.assertNotEqual(cache_identity(*args)[0],cache_identity(*args,True)[0])
            self.assertIn("percussion_v19_version",cache_identity(*args,True)[1])
