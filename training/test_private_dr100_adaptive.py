import unittest
import numpy as np

from private_dr100_adaptive import adjust, weight
from private_dr100_tone import luminance, recolor


class AdaptiveTests(unittest.TestCase):
    curve = dict(x=[0., .5, 1.], y=[0., .6, 1.], within_session_luma_mae=[[.1, .04]])

    def test_monotone_fade(self):
        weights = [weight(d, self.curve) for d in np.linspace(0, .1, 101)]
        self.assertEqual(weights[0], 1/3)
        self.assertEqual(weights[-1], 0.)
        self.assertTrue(np.all(np.diff(weights) <= 0))
        with self.assertRaises(ValueError):
            weight(float('nan'), self.curve)

    def test_highlight_overshoot_before_clipping(self):
        raw = np.ones((4, 5, 3), dtype=np.float32)
        out, w = adjust(raw, raw * 1.2, self.curve)
        self.assertEqual(w, 0)
        np.testing.assert_array_equal(out, recolor(raw, raw, self.curve))

    def test_shared_weight_and_gamut(self):
        raw = np.random.default_rng(10).random((64, 32, 3), dtype=np.float32)
        base = recolor(raw, raw, self.curve)
        model = base + .01
        model[0, 0] = -2
        model[-1, -1] = 2
        out, w = adjust(raw, model, self.curve)
        self.assertGreater(w, 0)
        self.assertTrue(np.isfinite(out).all())
        self.assertGreaterEqual(out.min(), -1e-6)
        self.assertLessEqual(out.max(), 1+1e-6)
        goal = (1-w)*luminance(base) + w*luminance(model).clip(0,1)
        np.testing.assert_allclose(luminance(out), goal, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
