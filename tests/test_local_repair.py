import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
from PIL import Image

from studio import local_repair as lr, media
from studio.comfy import Pending,Uncertain
from studio.service import Studio


class RepairTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        path=self.root/"source.png"
        Image.new("RGB",(800,500),"gray").save(path)
        self.image=dict(media.import_file(self.root,path,"image"),graph_path="original.json",
                        conditioning=dict(shot_id="s",visible_cast=["b","a"],asset_versions={"a":1,"b":2}))
        self.shot=dict(id="s",relation="new_scene",incoming=dict(cast=["a","b"]),image_prompt="Ana watches the path to the left.")
        self.assets=dict(a=dict(name="Ana",version=1,images=[dict(self.image,role="identity_photo")]),
                         b=dict(name="Ben",version=2,images=[]))
        self.engine=Mock(config={"image":{}})
        self.engine.client.request.return_value=[lr.MODEL]
        self.engine.directory.return_value=self.root
        self.engine.survey_opening.return_value=dict(actor="a",side="both",guide="aligned",direction="left",correction="look toward the path")
        self.checks={k:"pass" for k in ("face_match","identity","cast","framing","opening_face_a","opening_face_b")}
        self.checks["opening_gaze_a"]="fail"
        self.outcome=dict(decision="repair",face_slots=dict(a=1,b=2),checks=self.checks)
        self.people=[dict(eyes=[[x,125],[x+40,126]],span=40,nose=[x+20,158],wrists=[[x,345]]) for x in [160,550]]
        self.job=dict(id="job",project_id="p")

    def plan(self,**take):
        with patch.object(lr,"landmarks",side_effect=lambda im,n:((800,500),self.people[:n])):
            return lr.propose(self.engine,self.job,self.shot,self.assets,{},dict(image=self.image,**take),self.outcome)

    def test_two_actors_are_repaired_in_order_without_reopening_passing_region(self):
        def plan():
            with patch.object(lr,"landmarks",side_effect=lambda im,n:((800,500),self.people[:n])):
                return lr.next_plan(self.engine,self.job,self.shot,self.assets,{},dict(image=self.image),self.outcome)
        self.checks["opening_gaze_b"]="fail"
        first=plan()
        self.assertEqual(first["actor"],"a")
        self.image.update(local_repair=first,repair_history=[first],patch_checked=True)
        self.engine.survey_opening.return_value.update(actor="b")
        self.checks["opening_gaze_a"]="pass"
        second=plan()
        self.assertEqual(second["actor"],"b")
        self.assertFalse(any(lr.overlap(x,y) for x in first["regions"] for y in second["regions"]))
        self.image["repair_history"].append(second)
        self.assertIsNone(plan())

    def test_repair_only_the_span_of_a_taut_tether(self):
        self.shot["incoming"]["cast"]=["a"]
        self.assets["a"].update(design_spec=dict(species="dog"))
        self.image["conditioning"]["visible_cast"]=["a"]
        obs=dict(points=[620,480,880,620,420,970],shape="straight",clearance="clear")
        self.engine.survey_opening.return_value=obs
        checks=dict(tether_slack="fail",physical_evidence="fail",identity="pass",anatomy="pass",
                    cast="pass",framing="pass",setting="pass")
        def plan(scene=None):
            return lr.next_plan(self.engine,self.job,self.shot,self.assets,scene or {},dict(image=self.image),
                                dict(decision="repair",checks=checks))
        result=plan()
        self.assertEqual(result["kind"],"tether")
        left,top,w,h,_=result["regions"][0]
        self.assertTrue(496<left<left+w<704)
        self.assertTrue(210<top<310<top+h<485)
        self.assertEqual(lr.graph("source.png",result,3)["protect"]["inputs"]["mask"],["region0",0])
        self.assertIsNone(plan(dict(use="start",image=self.image)))
        self.assertIsNotNone(plan(dict(use="start",image={"sha256":"another"})))
        with patch.dict(checks,identity="uncertain"):
            self.assertIsNone(plan())
        for change in (dict(shape="sagging"),dict(clearance="blocked"),dict(points=[620,480,880,620,550,970]),
                       dict(points=[620,480,880,620,420,640]),dict(points=[])):
            with patch.dict(obs,change):
                self.assertIsNone(plan())

    def test_face_adapter_is_spatially_bounded(self):
        self.checks.update(face_match="fail",opening_face_a="fail")
        with patch.object(lr,"landmarks",return_value=((800,500),self.people)),patch("studio.sdxl.available",return_value=True):
            plan=lr.next_plan(self.engine,self.job,self.shot,self.assets,{},dict(image=self.image),self.outcome)
        self.assertEqual(plan["kind"],"face")
        g=lr.graph("test.png",plan,42)
        self.assertEqual(g["face"]["inputs"]["attn_mask"],["mask",0])
        self.assertEqual(g["sample"]["inputs"]["model"],["face",0])
        self.assertEqual(g["protect"]["inputs"]["destination"],["source",0])

    def test_mask_and_guide_use_verified_slot_not_cast_order(self):
        plan=self.plan()
        self.assertEqual(plan["strength"],.25)
        self.assertEqual(len(plan["regions"]),2)
        self.assertTrue(all(box[0]<220 for box in plan["regions"]))
        g=lr.graph("image.png",plan,4)
        self.assertEqual(g["encoded"]["inputs"]["pixels"],["guide1",0])
        self.assertEqual(g["protect"]["inputs"]["destination"],["source",0])
        self.assertEqual(g["protect"]["inputs"]["mask"],["region1",0])
        self.assertEqual(g["latent"]["inputs"]["mask"],["mask",0])
        self.engine.survey_opening.return_value["guide"]="no"
        self.assertNotIn("guide",self.plan())

    def test_never_patch_unconfirmed_or_mixed_defects(self):
        for field,value in (("face_match","fail"),("identity","uncertain"),("cast","fail"),("opening_face_a","fail"),
                            ("wardrobe","fail"),("opening_gaze_b","fail"),("opening_eyes_2","fail"),("setting","uncertain")):
            with patch.dict(self.checks,{field:value}):
                self.assertIsNone(self.plan())
        self.outcome["face_slots"]["b"]=1
        self.assertIsNone(self.plan())
        self.engine.survey_opening.assert_not_called()

    def test_refuse_protected_or_changed_sources(self):
        for k in ("video","image_pass","surface_parent","protected_source","authored_start_only"):
            self.assertIsNone(self.plan(**{k:True}))
        for k in ("local_repair","pending_edit","lora_bindings","repair_attempted"):
            with patch.dict(self.image,{k:True}):
                self.assertIsNone(self.plan())
        with patch.dict(self.shot,keyframe=self.image):
            self.assertIsNone(self.plan())
        self.assets["b"]["version"]=3
        self.assertIsNone(self.plan())
        self.engine.survey_opening.assert_not_called()

    def test_ambiguity_or_wrong_actor_skips_repair(self):
        for change in (dict(direction="unclear"),dict(direction="keep"),dict(actor="b"),dict(side="unclear")):
            with patch.dict(self.engine.survey_opening.return_value,change):
                self.assertIsNone(self.plan())

    def test_hand_requires_wrist_and_faces_are_protected(self):
        def box(kind,coords):
            return lr.region(kind,(800,500),self.people,1,dict(box=coords))
        self.assertTrue(box("hand",[175,650,250,760]))
        self.assertIsNone(box("hand",[625,650,725,730]))
        self.assertIsNone(box("clothing",[180,220,230,300]))
        self.assertIsNone(box("clothing",[0,0,900,930]))

    def test_protected_pixels_and_no_op(self):
        source=self.image["path"]
        regions=self.plan()["regions"]
        with self.assertRaisesRegex(ValueError,"no change"):
            lr.verify_pixels(source,source,regions)
        with Image.open(source) as im:
            im.putpixel((0,0),(0,0,0))
            im.save(self.root/"bad.png")
        with self.assertRaisesRegex(ValueError,"protected pixels"):
            lr.verify_pixels(source,self.root/"bad.png",regions)

    def test_resume_exact_graph_and_keep_original(self):
        studio=Studio(Mock(root=self.root),self.engine)
        original=self.image
        pending=dict(original,pending_repair=self.plan())
        with patch.object(lr,"upload") as upload:
            for error in (Pending,Uncertain):
                self.engine.client.graph.side_effect=error()
                with self.assertRaises(error):
                    lr.finish(studio,self.job,pending)
            self.assertEqual(upload.call_count,2)
            self.assertEqual(json.loads((self.root/"graph.json").read_bytes()),self.engine.client.graph.call_args.args[1])
        with Image.open(original["path"]) as im:
            im.putpixel((160,125),(0,0,0))
            im.save(self.root/"repair.png")
        fixed=lr.finish(studio,self.job,pending)
        self.assertEqual(fixed["local_repair"]["source"],original["sha256"])
        self.assertNotEqual(fixed["sha256"],original["sha256"])
        self.assertEqual(fixed["conditioning"],original["conditioning"])
        self.assertNotIn("pending_repair",fixed)
        media.verify(original)
        media.verify(fixed)
