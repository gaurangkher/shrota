import unittest

import numpy as np

from shrota import rhythm_window as rhythm


class WindowRhythmTests(unittest.TestCase):
    def test_constant_band_envelopes_have_no_periodicity(self):
        for level in (0, 1):
            self.assertIsNone(rhythm.correlations(np.full((rhythm.FRAMES, 6), level)))

    def test_recurrence_tracks_the_input_period(self):
        for lag in (37, 89):
            flux = np.zeros((rhythm.FRAMES, 6))
            flux[::lag] = 1.
            ac = rhythm.correlations(flux)
            self.assertGreater(ac[2, lag], .95)
            self.assertLess(ac[2, lag+1], .1)

    def test_duplicating_a_recording_window_does_not_create_a_class_prior(self):
        def row(rid, count, profile):
            return dict(id=rid, count=count, x=np.array(profile),
                        rate_gram=np.eye(2), rate_rhs=np.ones(2))
        rows = [row("a", 10, [1., 0.]), row("b", 16, [0., 1.])]
        base = rhythm.fit(rows)
        repeated = rhythm.fit(rows + [rows[1]]*15)
        for observation in rows:
            first = rhythm.rank_profile(observation["x"], base)
            second = rhythm.rank_profile(observation["x"], repeated)
            self.assertEqual(first[0][0], observation["count"])
            np.testing.assert_allclose(first, second, atol=1e-10)
