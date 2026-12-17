import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from shrota import assess
from shrota.audio import RATE
from shrota.harmony import harmony
from shrota.melody import melody
from shrota.musical import enrich_melody, approximate_phrases, pitch_passages
from shrota.rhythm import interpret_pulse
from shrota.reanalysis import reassess_report


def contour(steps, count=50):
    return np.repeat(196*2**(np.asarray(steps)/12), count)


def empty_rhythm():
    return dict(bpm=None, pulse_candidates=[], cycle_candidates=[])


class MusicalTests(unittest.TestCase):
    def test_same_scale_shared_kanada_phrase(self):
        hz = contour([0,2,3,5,7,8,10,3,5,2,0])
        m = enrich_melody(melody(hz,196),hz)
        h = {c['name']:c for c in m['raga_hypotheses']}
        for name in ('Darbari Kanada','Adana','Asavari','Jaunpuri'):
            self.assertEqual(h[name]['scale']['duration_fit'],1.)
        self.assertIn('g m R S',h['Darbari Kanada']['phrase_evidence']['shared_in_catalog'])
        self.assertIn('g m R S',h['Adana']['phrase_evidence']['shared_in_catalog'])
        self.assertFalse(h['Darbari Kanada']['phrase_evidence']['distinctive_in_catalog'])

    def test_retained_weak_hypotheses(self):
        hz = np.r_[contour([0,2,3,5,7,8,10]),np.zeros(3000)]
        m = enrich_melody(melody(hz,196),hz)
        q = assess(m,empty_rhythm(),len(hz)/100,True)
        self.assertFalse(m['raga_candidates'])
        self.assertTrue(m['raga_hypotheses'])
        self.assertEqual(q['melodic_status'],'quality_limited')
        self.assertFalse(q['raga_confirmed'])
        self.assertTrue(all(c['quality_blockers'] for c in m['raga_hypotheses']))

    def test_ornament_tolerant_pattern_and_gap(self):
        ns = [dict(swara=s,octave=0,start_s=i*.1,end_s=i*.1+.09)
              for i,s in enumerate(['g','m','g','R','S'])]
        self.assertTrue(approximate_phrases(ns,'Darbari Kanada'))
        ns[-1].update(start_s=2.,end_s=2.09)
        self.assertFalse(approximate_phrases(ns,'Darbari Kanada'))

    def test_gap_based_passages(self):
        hz = np.r_[np.ones(30)*196,np.zeros(20),np.ones(30)*220,np.zeros(90),np.ones(30)*196]
        self.assertEqual(len(pitch_passages(hz)),2)
        self.assertEqual(pitch_passages(hz)[0]['tracked_seconds'],.6)

    def test_pulse_alias_and_dedup(self):
        r = dict(bpm=56.5,pulse_candidates=[dict(bpm=56.5,correlation=.536),dict(bpm=113.1,correlation=.536)],
                 spectral_cycle_evidence=[dict(period_s=6.37,correlation=.725),dict(period_s=6.38,correlation=.72)])
        interpret_pulse(r)
        self.assertEqual(r['bpm'],56.5)
        self.assertEqual(r['pulse_interpretation']['preferred_bpm'],113.1)
        self.assertFalse(r['pulse_interpretation']['laya_confirmed'])
        self.assertEqual(len(r['recurrence_hypotheses']),1)
        self.assertEqual(r['recurrence_hypotheses'][0]['four_beat_bars_at_preferred_pulse'],3)

    def test_harmony_synthetic_triad(self):
        t=np.arange(RATE*2)/RATE
        x=sum(.2*np.sin(2*np.pi*f*t) for f in (196,233.08,293.66))
        h=harmony(x)
        self.assertEqual(h['chord_windows'][0]['chord'],'G minor')
        self.assertEqual(h['key_hypotheses'][0]['tonic'],'G')
        self.assertEqual(harmony(np.zeros(RATE))['key_hypotheses'],[])

    def test_reassess_uses_saved_contour(self):
        hz=contour([0,2,3,5,7,8,10,3,5,2,0])
        original=dict(schema_version=3,file='test.wav',duration_s=len(hz)/100+.08,
                      melody=dict(sa_source='manual',sa_hz=196,contour=dict(first_s=.04,hop_s=.01,hz=hz.tolist())),
                      analysis_quality=dict(isolated_stems=True,pitch_tracker='crepe'),rhythm=empty_rhythm(),sections=[])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'report.json'
            path.write_text(json.dumps(original))
            report=reassess_report(path)
        self.assertEqual(report['schema_version'],8)
        self.assertTrue(report['reassessment']['pitch_and_rhythm_extraction_reused'])
        self.assertEqual(report['melody']['contour'],original['melody']['contour'])


if __name__ == '__main__':
    unittest.main()
