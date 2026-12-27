import unittest
from unittest.mock import patch,Mock
from studio import tail_repair,workflows


class FaceGuideTests(unittest.TestCase):
    def setUp(self):
        class Engine:
            config={"image":{}}
            client=Mock()
            survey_face_track=Mock()
        self.engine=Engine()
        self.shot=dict(incoming=dict(cast=[]),outgoing=dict(cast=["one"]))
        self.assets={"one":dict(name="Actor",images=[dict(role="identity_photo",sha256="portrait")])}
        track=dict(name="Actor",frames=[21,35,48],distorted=[21])
        scan=dict(sha256="clip",frames=48,checked=48,flagged=[21],issues={"face_distortion":21},face_tracks={"one":track})
        self.video=dict(sha256="clip",video_model="LTX 2.5",graph_path="graph",audio_snapshot={"sha256":"wav"},frame_review=scan)
        self.result=dict(decision="repair",checks=dict(face_continuity="fail"),face_verdicts={"one":"fail"})
        self.bad=dict(identity="different",geometry="distorted",eyes="Stretched left eye.",contour="Jaw has shifted.")
        self.good=dict(self.bad,identity="same",geometry="stable")
        self.engine.survey_face_track.return_value=self.bad

    def plan(self):
        with patch("studio.sdxl.available",return_value=True),patch("studio.frame_review.comparison_images",
                return_value=([21],[{"sha256":"deadbea122ab"}])),patch("studio.local_repair.landmarks",
                return_value=((1024,576),[{}])),patch("studio.local_repair.region",return_value=([10,10,96],[[22,22,35,30,2]])):
            return tail_repair.face_plan(self.engine,{},self.shot,self.assets,self.video,self.result,
                                         tail_repair.propose(self.video,self.result))

    def test_only_use_rechecked_face_and_keep_motion(self):
        plan=self.plan()
        self.assertEqual(plan["start"],21)
        self.assertEqual(plan["face_patch"]["pending_repair"]["guide"]["sha256"],"portrait")
        worker=Mock(engine=self.engine)
        with patch("studio.local_repair.finish",return_value=dict(path="patch",sha256="new",local_repair={})):
            with self.assertRaises(ValueError):
                tail_repair.repair_face(worker,{},plan)
            self.assertNotIn("face_guide",plan)
            self.engine.survey_face_track.return_value=self.good
            tail_repair.repair_face(worker,{},plan)
            self.assertEqual(plan["face_guide"]["sha256"],"new")

    def test_disabled_model_switch_does_not_request_sdxl(self):
        self.engine.config["image"]["auto_still_models"]=False
        self.assertIsNone(self.plan())
        self.engine.survey_face_track.assert_not_called()

    def test_first_readable_frame_requires_specific_failure(self):
        scan=self.video["frame_review"]
        scan.update(issues={},flagged=[])
        scan["face_tracks"]["one"]["distorted"]=[]
        self.assertEqual(self.plan()["start"],21)
        self.engine.survey_face_track.return_value=dict(self.good,identity="unclear")
        self.assertIsNone(self.plan())
        self.engine.survey_face_track.return_value=self.bad
        scan["face_tracks"]["one"]["frames"]=[1,21]
        self.assertIsNone(self.plan())
        self.shot["outgoing"]["cast"].append("another")
        self.assertIsNone(self.plan())

    def test_ltx_keeps_nine_motion_frames_before_corrected_guide(self):
        request=dict(ltx_version="2.5",model_mode="diffusion_model",vae_name="v",audio_vae_name="a",
            width=1024,height=576,fps=24,diffusion_model_name="m",clip_name1="c",i2v_prompt="Tilt up.",
            seed=1,upscale_model_name="u",output_prefix="test",end_guide=.78,guide_frame=9,target_image="repaired.png")
        def render():
            return workflows.video(request,"unused.png","sound.wav",41,"prefix.mp4",11,9)
        self.assertNotIn("end_guide",render())
        request.update(land_at_end=True,guide_frame=37)
        self.assertEqual(render()["end_guide"]["inputs"]["frame_idx"],37)
        request.update(width=1920,height=1088)
        full=render()
        self.assertEqual((full["empty"]["inputs"]["width"],full["empty"]["inputs"]["height"]),(960,544))
        self.assertEqual(full["decode"]["class_type"],"VAEDecodeTiled")
        self.assertEqual(full["result"]["inputs"]["images"],["delivery",0])
        self.assertEqual(full["delivery"]["inputs"]["height"],1080)
        self.assertEqual(full["delivery"]["inputs"]["width"],1920)
        self.assertEqual(full["end_guide"]["inputs"]["frame_idx"],37)
        self.assertEqual(full["detail_guide"]["inputs"]["frame_idx"],37)
        self.assertEqual(full["detail_guide"]["inputs"]["image"],["target_image",0])
        self.assertEqual(full["av_2"]["inputs"]["video_latent"],["detail_guide",2])
        self.assertEqual(full["guide_2"]["inputs"]["positive"],["detail_guide",0])
        self.assertEqual(full["detail_crop"]["inputs"]["latent"],["split_2",0])
        self.assertEqual(full["decode"]["inputs"]["samples"],["detail_crop",2])
        request.update(land_at_end=False,guide_frame=9)
        request["repair_reveal"]=True
        g=render()
        self.assertEqual(g["context"]["inputs"]["frame_load_cap"],9)
        self.assertEqual(g["image_1"]["inputs"]["image"],["context",0])
        self.assertEqual(g["end_guide"]["inputs"]["frame_idx"],9)
        self.assertEqual(g["target_image"]["inputs"]["image"],"repaired.png")
        self.assertEqual(g["image_2"]["inputs"]["image"],["context",0])
