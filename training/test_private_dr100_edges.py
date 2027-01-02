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

    def test_recoveries_do_not_cancel_new_losses(self):
        from private_dr100_edges import tile_transitions
        result=tile_transitions([[.3,-.2],[.2,.1],[-.2,.1],[-.4,-.1],[0,0]])
        self.assertEqual(result['recovered'],1)
        self.assertEqual(result['remaining'],1)
        self.assertEqual(result['new_losses'],1)
        self.assertEqual(result['worse_than_best'],3)

    def test_geometry_recovers_known_motion_and_rejects_flat_frames(self):
        from private_dr100_geometry import geometry
        import numpy as np
        flat=np.zeros((320,480),dtype='uint8')
        self.assertEqual(geometry(flat,flat),[])
        guide=np.random.default_rng(1).integers(0,256,size=flat.shape,dtype='uint8')
        source=np.roll(guide,(1,-1),axis=(0,1))
        np.testing.assert_allclose(geometry(source,guide),[-1,1,0,0,0,0],atol=.03)

    def test_tile_loss_blocks_a_clean_result(self):
        with self.assertRaisesRegex(SystemExit,'tiles'):
            check(dict(linear={},decoded_png={},whole={k:dict(higher=0) for k in
                ('light_1','light_2','color_1','color_2')},audit=dict(worse_than_best=1)))

    def test_uniform_guide_has_no_texture_or_color_planes(self):
        from private_dr100_geometry import guide_features
        import numpy as np
        features=guide_features(np.full((60,90,3),.25,dtype='f'))
        np.testing.assert_allclose(features[0],116*.25**(1/3)-16,atol=1e-4)
        np.testing.assert_allclose(features[1],0,atol=1e-4)
        np.testing.assert_allclose(features[2],1,atol=1e-4)

    def test_missing_embedded_preview_does_not_read_past_the_file(self):
        import tempfile
        import struct
        from pathlib import Path
        from private_dr100_geometry import preview
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'missing.raf'
            path.write_bytes(b'FUJIFILMCCD-RAW'.ljust(84,b'\0')+struct.pack('>II',92,200))
            self.assertIsNone(preview(path,1536,1024))
