import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch

from studio import portrait_views as views, portrait_repair, workflows


class PortraitViewsTest(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path=Path(temp.name)/"view.png"
        path.write_bytes(b"alternate")
        self.ref=dict(role="identity_photo",sha256="a"*64,path="approved.png")
        self.asset=dict(name="A",images=[self.ref])
        mark=dict(identity="same",anatomy="natural",angle="correct",facing="right",
                  evidence="The brow, chin and nose match.")
        self.view=dict(path=str(path),source=self.ref["sha256"],angle="profile",side="right",
                       sha256=hashlib.sha256(path.read_bytes()).hexdigest(),status="verified",review=mark)

    def test_never_invent_hidden_faces(self):
        assets={"a":self.asset,"b":self.asset,"c":dict(self.asset,form="shadow"),
                "d":dict(images=[dict(self.ref,role="full_body_front")])}
        policy={"b":{"mode":"reveal"}}
        self.assertEqual(views.targets(dict(incoming=dict(cast=list(assets))),assets,policy),{"a":self.ref})

    def test_view_bound_to_bytes_master_angle_and_side(self):
        pick=portrait_repair.angle_reference
        pair={"profile":self.view}
        self.assertEqual(pick(pair,self.ref,"right profile"),self.view)
        self.assertIsNone(pick(pair,self.ref,"left profile"))
        self.assertIsNone(pick(pair,self.ref,"turned right"))
        self.assertFalse(views.verified(self.view,dict(self.ref,sha256="b"*64)))
        self.assertFalse(views.verified(dict(self.view,status="declined"),self.ref))
        Path(self.view["path"]).write_bytes(b"other")
        self.assertFalse(views.verified(self.view,self.ref))

    def test_cache_and_recheck(self):
        engine=Mock(config={"image":{}},scans_every_frame=True)
        engine.survey_opening.return_value=dict(identity="same",anatomy="natural",
            eyes="Eyebrow and eyelid are consistent",contour="The chin shape agrees.")
        first=dict(self.view,status="declined",review=dict(self.view["review"],identity="unclear"))
        new=views.recheck(engine,{},self.ref,first)
        self.assertTrue(views.verified(new,self.ref))
        self.assertEqual(first["status"],"declined")
        cache={"a":{"profile":new,"three_quarter":dict(self.view,angle="three_quarter")}}
        shot=dict(incoming=dict(cast=["a"]))
        with patch.object(views,"generate") as generate:
            self.assertEqual(views.prepare(Mock(engine=engine),{},shot,{"a":self.asset},{},cache,Mock()),cache)
            generate.assert_not_called()

    def test_graph_never_uses_another_actor(self):
        a=views.graph(self.ref,"profile","right",1)
        b=views.graph(self.ref,"three_quarter","right",1)
        self.assertNotEqual(a["caption"],b["caption"])
        self.assertEqual(a["ref_0"]["inputs"]["image"],"approved.png")
        self.assertNotIn("ref_1",a)
        plan=dict(guide=self.ref,pose="right profile",angle_view=self.view,
                  seed=42,source="b"*64,crop=[20,20,220],prompt="test",mask={"sha256":"d"*64})
        graph=portrait_repair.graph(plan,"flux2")
        self.assertEqual(graph["ref_1"]["inputs"]["image"],self.view["path"])
        with self.assertRaises(ValueError):
            portrait_repair.graph(dict(plan,pose="left profile"),"flux2")

    def test_identity_review_reopens_once_without_losing_motion(self):
        take=dict(image=dict(sha256="abc",approved_faces={"a":{}}),image_pass=True,
                  video=dict(sha256="123"),blocking=dict(movement="wave"))
        result=dict(decision="repair",identity_changes={"a":"A"})
        self.assertFalse(views.revisit(take,{"relation":"continue"},result))
        self.assertTrue(views.revisit(take,{"relation":"new_scene"},result))
        self.assertNotIn("approved_faces",take["image"])
        self.assertNotIn("image_pass",take)
        self.assertEqual(take["blocking"]["movement"],"wave")
        take.update(image_pass=True,video=dict(sha256="456"))
        self.assertFalse(views.revisit(take,{"relation":"new_scene"},result))

    def test_masked_blocking_keeps_opening_and_exit(self):
        request=dict(ltx_version="2.5",model_mode="diffusion_model",vae_name="vae",
                     audio_vae_name="sound",diffusion_model_name="model",width=1920,height=1088,
                     fps=24,clip_name1="clip",i2v_prompt="walk",seed=42,upscale_model_name="up",
                     output_prefix="take",target_image="gate.png",land_at_end=True,guide_frame=111,
                     end_guide=.86,movement_reference=dict(path="motion.mp4",marks=[[25,.55],[57,.57]]))
        g=workflows.video(request,"new.png","track.wav",121)
        self.assertEqual(g["motion_25"]["inputs"]["skip_first_frames"],24)
        self.assertEqual(g["motion_25_guide"]["inputs"]["attention_mask"],["motion_25_mask",0])
        self.assertEqual(g["end_guide"]["inputs"]["latent"],["motion_57_guide",2])
        self.assertEqual(g["detail_guide"]["inputs"]["image"],["target_image",0])
        self.assertEqual(g["still"]["inputs"]["image"],"new.png")
        self.assertEqual(g["sound"]["inputs"]["audio_file"],"track.wav")
        with self.assertRaises(ValueError):
            workflows.video(request,"new.png","track.wav",121,previous="old.mp4")
