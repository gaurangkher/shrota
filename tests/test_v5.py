import json
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from shrota.audio import RATE
from shrota.cache import analyze_cached
from shrota.grammar import dtw_distance, dtw_phrase_hits, ordered_anchor_coverage
from shrota.percussion import accent_profile
from shrota.reanalysis import reassess_report
from shrota.evaluate import evaluate


class V5Tests(unittest.TestCase):
    def test_dtw_repeat_and_gap(self):
        self.assertEqual(dtw_distance([3,5,5,2,0],[3,5,2,0]),0)
        self.assertEqual(ordered_anchor_coverage([3,3,5,5,3,0],[3,5,2,0]),.75)
        notes=[dict(swara=s,octave=0,start_s=i*.1,end_s=i*.1+.09)
               for i,s in enumerate(['g','m','m','R','S'])]
        self.assertTrue(dtw_phrase_hits(notes,'Darbari Kanada'))
        notes[-1].update(start_s=3,end_s=3.1)
        self.assertFalse(dtw_phrase_hits(notes,'Darbari Kanada'))

    def test_accent_profile(self):
        bands=np.zeros((2400,3))
        for beat in range(48):
            bands[beat*50+5:beat*50+8]=[1 if beat%4==0 else .15,.4,.8]
        p=accent_profile(bands,2.,4)
        self.assertIsNotNone(p)
        self.assertGreater(p['consistency'],.8)
        self.assertFalse(p['bol_identity_confirmed'])
        self.assertIsNone(accent_profile(np.zeros_like(bands),2.,4))

    def test_generic_cache_and_manual_sa(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp); audio=tmp/'song.wav'; cache=tmp/'cache'
            def write(freq):
                t=np.arange(RATE*5)/RATE
                with wave.open(str(audio),'wb') as f:
                    f.setparams((1,2,RATE,0,'NONE',''))
                    f.writeframes((10000*np.sin(2*np.pi*freq*t)).astype('<i2').tobytes())
            write(196)
            a=analyze_cached(audio,cache_dir=cache,tracker='periodic',separation='mix')
            b=analyze_cached(audio,220,cache_dir=cache,tracker='periodic',separation='mix')
            c=analyze_cached(audio,cache_dir=cache,tracker='periodic',separation='mix')
            self.assertFalse(a['extraction_cache']['hit'])
            self.assertTrue(b['extraction_cache']['hit'])
            self.assertEqual(b['melody']['sa_hz'],220)
            self.assertAlmostEqual(c['melody']['sa_hz'],196,delta=1)
            self.assertEqual(a['extraction_cache']['key'],b['extraction_cache']['key'])
            write(220)
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                reassess_report(cache/(a['extraction_cache']['key']+'.json'),harmony_audio=audio)
            d=analyze_cached(audio,cache_dir=cache,tracker='periodic',separation='mix')
            self.assertFalse(d['extraction_cache']['hit'])
            self.assertNotEqual(a['extraction_cache']['key'],d['extraction_cache']['key'])

    def test_benchmark_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp); report=tmp/'r.json'; manifest=tmp/'manifest.json'
            report.write_text(json.dumps(dict(melody=dict(sa_hz=196,raga_hypotheses=[
                dict(name='Adana',heuristic_rank_score=.9),dict(name='Darbari Kanada',heuristic_rank_score=.9)]),
                rhythm=dict(bpm=56.5,pulse_interpretation=dict(preferred_bpm=113)),
                analysis_quality=dict(taal_confirmed=False))))
            manifest.write_text(json.dumps([dict(report='r.json',tonic_hz=392,raga='Darbari Kanada',bpm=113,taal='Dadra')]))
            result=evaluate(manifest)
            self.assertEqual(result['metrics']['raga_top1']['correct'],1)
            self.assertEqual(result['metrics']['tonic_within_50_cents']['correct'],1)
            self.assertEqual(result['metrics']['taal_confirmed_correct']['correct'],0)
