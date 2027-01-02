import unittest

from private_dr100_edges import check,audit_summary


class EdgeChecks(unittest.TestCase):
    def test_any_photo_can_fail_the_gradient_check(self):
        r=dict(linear={},decoded_png={},whole={k:dict(higher=0,worse_than_best=0) for k in
              ('light_1','light_2','color_1','color_2','edge_gradient_error','texture_gradient_error','flat_gradient_error')})
        check(r)
        for key in r['whole']:
            r['whole'][key]['worse_than_best']=1
            with self.assertRaisesRegex(SystemExit,key):
                check(r)
            r['whole'][key]['worse_than_best']=0

    def test_keep_canvas_and_shifted_results_separate(self):
        row=dict(blocks=5,tiles=12,errors=[dict(light=v,color=v) for v in (3,2,1,2)])
        result=audit_summary([row,row])
        self.assertEqual(result['blocks'],10)
        self.assertEqual(result['same_canvas']['light']['lower'],2)
        self.assertEqual(result['independent_matches']['light']['higher'],2)
