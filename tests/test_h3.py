import unittest
from studio import h3


class H3Tests(unittest.TestCase):
    def test_independent_motion_fallback(self):
        shot=dict(id="s",motion_prompt="Walk away with a held umbrella.",relation="new_scene",duration=5.54)
        row=dict(id="s",stage="video",decision="repair",guide_sha256="g",sha256="a",video_model="LTX 2.5",
                 checks={"physical_contact":"fail","face_visibility":"fail","frame_continuity":"fail"})
        def retry(*rows,**cfg):
            return h3.retry(dict(reviews=rows),shot,dict(image_pass=True,image={"sha256":"g"}),cfg or {"h3_motion_retries":True})
        self.assertTrue(retry(row))
        self.assertFalse(retry(row,h3_dance_retries=True))
        self.assertFalse(retry(dict(row,checks=dict(row["checks"],opening_contact="fail"))))
        self.assertFalse(retry(row,dict(row,sha256="b",video_model=h3.NAME)))
        self.assertFalse(retry(dict(row,decision="uncertain")))
        single=dict(row,checks={"frame_continuity":"fail"})
        self.assertFalse(retry(single))
        self.assertTrue(retry(single,dict(single,sha256="b")))

    def test_two_distinct_dance_rejections_from_same_guide(self):
        shot=dict(id="s",motion_prompt="The dancer pivots.",relation="new_scene",duration=5)
        row=dict(id="s",stage="video",decision="repair",guide_sha256="guide",sha256="a",
                 checks={"anatomical_motion":"fail"})
        other=dict(row,sha256="b")
        take=dict(image_pass=True,image={"sha256":"guide"})
        def choose(second,model=None,config=None,**change):
            return h3.retry(dict(reviews=[row,second],models={"video":model}),{**shot,**change},
                            take,config or dict(h3_dance_retries=True))
        self.assertTrue(choose(other))
        self.assertTrue(choose(other,motion_prompt="舞者缓慢转身。"))
        for one in (row,dict(other,decision="uncertain"),dict(other,video_model=h3.NAME),
                    dict(other,guide_sha256="new"),dict(other,stage="image"),dict(other,withdrawn=True)):
            self.assertFalse(choose(one))
        for opts in (dict(motion_prompt="A woman walks."),dict(dialogue=["hi"]),dict(relation="continue"),
                     dict(lock_projection=True),dict(duration=3),dict(duration=16),dict(model={"name":"LTX"}),
                     dict(config={"h3_dance_retries":False}),dict(config={"h3_dance_retries":True,"use_custom_loras":True})):
            self.assertFalse(choose(other,**opts))

    def test_native_ref2va_graph(self):
        r=dict(fps=24,width=1024,height=576,seed=11,i2v_prompt="turn",output_prefix="test")
        for seconds,frames in ((4,124),(5,124),(5.5,141),(15,362)):
            g=h3.graph(r,"first.png","track.wav",seconds)
            self.assertEqual(g["reference"]["inputs"]["length"],frames)
            self.assertEqual(g["reference"]["inputs"]["ref_images.ref_image_0"],["still",0])
            self.assertEqual(g["anchor"]["inputs"]["image"],["still",0])
            self.assertEqual(g["anchor"]["inputs"]["audio"],["sound",0])
            self.assertEqual(g["guide"]["inputs"]["conditioning"],["anchor",0])
            self.assertEqual(g["sample"]["inputs"]["latent_image"],["reference",1])
            self.assertEqual(g["model"]["inputs"]["unet_name"],h3.MODEL)
            self.assertNotIn("audio",g["result"]["inputs"])
        with self.assertRaises(ValueError):
            h3.graph(dict(r,use_custom_loras=True),"first.png","track.wav",5)
