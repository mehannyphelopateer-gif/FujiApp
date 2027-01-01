import unittest

import numpy as np

from private_dr100_relight import comparison,check


class RelightChecks(unittest.TestCase):
    def test_best_baseline_is_per_photo_and_per_metric(self):
        result=comparison(np.array([
            [[.1,.2],[.2,.1],[.1,.1]],
            [[.2,.1],[.1,.2],[.15,.05]],
        ]))
        self.assertEqual(result['luminance']['recovered'],1)
        self.assertEqual(result['luminance']['tied'],1)
        self.assertEqual(result['luminance']['worse'],1)
        self.assertEqual(result['rgb']['worse'],0)
        self.assertEqual(result['rgb']['recovered'],1)

    def test_detail_loss_rejects_otherwise_passing_run(self):
        result=dict(linear={},decoded_png={},whole={k:dict(higher=0)
            for k in ('light_1','light_2','color_1','color_2')})
        check(result)
        result['whole']['color_2']['higher']=1
        with self.assertRaisesRegex(SystemExit,'color_2'):
            check(result)
