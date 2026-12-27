import copy
import json
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import Mock,patch

from PIL import Image

from studio import local_repair as lr, portrait_repair as pr, media, physical_logic, saved_review
from studio.comfy import Pending


class PortraitTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        path=self.root/"input.png"
        Image.new("RGB",(800,500),"gray").save(path)
        self.source=dict(media.import_file(self.root,path,"image"),graph_path="source.json",
                         conditioning=dict(shot_id="s",visible_cast=["a","b"],asset_versions={"a":1,"b":1}))
        self.shot=dict(id="s",relation="new_scene",incoming={"cast":["a","b"]})
        self.assets={k:dict(name=k,version=1,images=[dict(self.source,role="identity_photo")]) for k in "ab"}
        self.review=dict(decision="repair",checks=dict(cast="pass",framing="pass",identity="fail",face_match="fail",
                         opening_face_a="fail",opening_face_b="pass"),face_slots={"a":1,"b":2},face_identities={"a":"different","b":"same"})
        self.people=[dict(eyes=[[x,150],[x+50,150]],span=50,nose=[x+25,177],wrists=[]) for x in (180,520)]
        self.engine=Mock(config={"image":{},"image_quality":{"model":"primary"}})
        self.engine.directory.return_value=self.root
        self.engine.survey_opening.return_value=dict(obstruction="none",features="Hooded eye and a rounded chin.")
        self.node={"id":str(uuid.uuid4()),"project_id":"p"}

    def plan(self):
        with patch.object(pr,"models",return_value=["flux2","qwen"]),patch.object(lr,"landmarks",return_value=((800,500),self.people)):
            return lr.next_plan(self.engine,self.node,self.shot,self.assets,{},dict(image=self.source),self.review)

    def test_profile_uses_ear_when_eye_span_is_small(self):
        self.people[0]=dict(eyes=[[378,200],[395,203]],span=17,nose=[400,233],ears=[[275,201]],wrists=[])
        plan=self.plan()
        self.assertEqual(plan["pose"],"right profile")
        x,y,_=plan["crop"]
        mask=pr.mask(plan)
        for u,v in [(378,200),(340,238),(395,235),(367,276),(358,294)]:
            self.assertGreater(mask.getpixel((u-x,v-y)),0)
        self.assertEqual(mask.getpixel((275-x,201-y)),0)
        self.people[0]["ears"]=[]
        self.assertIsNone(self.plan())

    def test_preconditions_and_one_actor(self):
        self.assertEqual(self.plan()["actor"],"a")
        self.shot["face_policy"]={"a":{"mode":"reveal"}}
        self.assertIsNone(self.plan())
        self.shot.pop("face_policy")
        with patch.dict(self.review["face_slots"],b=1):
            self.assertIsNone(self.plan())
        with patch.dict(self.review["checks"],framing="fail"):
            self.assertIsNone(self.plan())
        with patch.dict(self.review,reviewed_portraits={"a":"old"}):
            self.assertIsNone(self.plan())
        self.people[0]["wrists"]=[[200,165]]
        self.assertIsNone(self.plan())
        self.people[0]["wrists"]=[]
        self.engine.survey_opening.return_value["obstruction"]="object"
        self.assertIsNone(self.plan())

    def test_all_workflows_share_the_exact_mask_and_portrait(self):
        plan=dict(self.plan(),mask={"sha256":"same"})
        for key in ("flux2","qwen","sdxl","v20"):
            g=pr.graph(plan,key)
            self.assertEqual(g["protect"]["inputs"]["mask"],["boundary",0])
            self.assertEqual(g["alpha"]["inputs"]["image"],"studio_same.png")
            self.assertEqual(g["protect"]["inputs"]["destination"],["source",0])
            self.assertIn(plan["guide"]["sha256"],json.dumps(g))
            for node in g.values():
                for value in node["inputs"].values():
                    if isinstance(value,list):
                        self.assertIn(value[0],g)

    def test_only_two_supported_wins_allow_a_change(self):
        mark=dict(likeness="same",pose="preserved",anatomy="natural",evidence="Matching eye and chin.")
        vote=dict(choice="qwen",ratings={"qwen":mark})
        self.assertEqual(pr.choose([vote,vote]),"qwen")
        for bad in (dict(likeness="similar"),dict(anatomy="fault"),dict(pose="changed"),dict(evidence="")):
            self.assertIsNone(pr.choose([vote,dict(vote,ratings={"qwen":dict(mark,**bad)})]))
        for key in ("original","flux2",None):
            self.assertIsNone(pr.choose([vote,dict(vote,choice=key)]))

    def test_checkpoint_reuses_success_and_rolls_back_regression(self):
        image=dict(self.source,pending_repair=self.plan())
        studio=Mock(engine=self.engine)
        with Image.open(image["path"]) as canvas:
            canvas.paste("black",(190,149,215,197))
            canvas.save(self.root/"after.png")
        result=dict(media.import_file(self.root,self.root/"after.png","image"),graph_path="new.json",mask="m")
        vote=dict(choice="flux2",ratings=dict(flux2=dict(likeness="same",pose="preserved",anatomy="natural",
                  evidence="Matched eye and strong jaw.")))
        with patch.object(pr,"render",side_effect=[result,Pending(),ValueError("offline")]) as render:
            image=pr.step(studio,self.node,image,Mock())
            image=json.loads(json.dumps(image))
            with self.assertRaises(Pending):
                pr.step(studio,self.node,image,Mock())
            image=pr.step(studio,self.node,image,Mock())
            self.assertEqual([c.args[-1] for c in render.call_args_list],["flux2","qwen","qwen"])
            self.assertEqual(len({c.args[2]["sha256"] for c in render.call_args_list}),1)
        with patch.object(pr,"compare",return_value=[vote,vote]):
            selected=pr.step(studio,self.node,image,Mock())
        self.assertEqual(selected["sha256"],result["sha256"])
        self.assertFalse(selected["patch_checked"])
        checked=copy.deepcopy(self.review)
        checked["checks"].update(opening_face_a="pass",opening_face_b="fail")
        checked["face_identities"]["a"]="same"
        self.assertEqual(lr.reconcile(self.root,selected,checked)["sha256"],self.source["sha256"])
        checked["checks"]["opening_face_b"]="pass"
        self.assertTrue(lr.reconcile(self.root,selected,checked)["patch_checked"])
        with patch.object(pr,"compare",return_value=[]):
            kept=pr.step(studio,self.node,image,Mock())
            self.assertEqual(kept["sha256"],self.source["sha256"])
            self.assertTrue(kept["repair_attempted"])

    def test_region_corner_cannot_leak(self):
        plan=self.plan()
        x,y,*_=plan["regions"][0]
        with Image.open(self.source["path"]) as canvas:
            canvas.putpixel((x,y),(0,0,0))
            canvas.save(self.root/"leak.png")
        with self.assertRaises(ValueError):
            pr.verify(self.source,self.root/"leak.png",plan)


class TetherTests(unittest.TestCase):
    def test_stale_floating_label_does_not_survive_an_independent_trace(self):
        prior=dict(tether=dict(frame_1=dict(near="fastened",far="right_post",span="floating",
                   evidence="Both ends joined by a wide slack curve.")),opening_curve="slack")
        plan=dict(props={},tether=dict(side="right",opening_slack=True,taut=False))
        for path,low,neck,status in (("connected","below_both","relaxed","pass"),
                ("broken","below_both","relaxed","fail"),("hidden","below_both","relaxed","uncertain"),
                ("connected","direct","relaxed","fail"),("connected","below_both","pulled","fail")):
            engine=Mock()
            engine.survey_opening.side_effect=[dict(collar_detail="fastened",post_detail="fastened",
                span_detail="continuous",curve_detail="slack_is_not_present",near="unclear",far="unclear",
                span="unclear",curve="unclear"),dict(path=path,low=low,neck=neck,
                observation="The low point is near the middle of the span.")]
            report=physical_logic.recheck_tether(engine,{},[("Candidate image",{})],plan,prior)
            self.assertEqual(physical_logic.verify(plan,report,1,False)[0],status)

    def test_held_tether_is_only_revisited_for_exact_unapproved_still(self):
        row=dict(id="s",stage="image",sha256="123",decision="repair",evidence_rechecks=[dict(subject="tether")],
                 checks=dict(physical_evidence="fail",tether_slack="uncertain"))
        take=dict(hold={"family":"image"},image={"sha256":"123"})
        state=dict(shots=[{"id":"s"}],takes={"s":take},reviews=[row])
        self.assertEqual(list(saved_review.held_tethers(state,{"s"})),[(0,row)])
        for flag in (dict(image_pass=True),dict(image={"sha256":"other"}),dict(video=True)):
            with patch.dict(take,flag):
                self.assertFalse(list(saved_review.held_tethers(state,{"s"})))
        row["tether_revisited"]=True
        self.assertFalse(list(saved_review.held_tethers(state,{"s"})))
