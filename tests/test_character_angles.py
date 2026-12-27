import copy
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch

from PIL import Image
from studio import character_angles as ca,director,lora_training,media,profile_casting,still_models
from studio.service import Studio
from studio.store import Store


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.store=Store(str(self.root))
        self.engine=Mock(config={})
        self.studio=Studio(self.store,self.engine)
        self.raw=io.BytesIO()
        Image.new("RGB",(288,310),"grey").save(self.raw,"PNG")
        self.ref=dict(media.save_bytes(self.root,self.raw.getvalue(),".png","photo.png"),role="identity_photo")
        self.asset=dict(kind="character",id="actor",name="Lin",approved=dict(
            name="Lin",images=[self.ref],version=1,form="standard",description="Adult actor."))
        self.proj=dict(assets={"actor":self.asset})
        self.items=[]
        for i,angle in enumerate(ca.ANGLES):
            data=io.BytesIO()
            Image.new("RGB",(288,320),(i*30,40,0)).save(data,"PNG")
            self.items.append(dict(media.save_bytes(self.root,data.getvalue(),".png",angle+".png"),
                angle=angle,role=angle,source=self.ref["sha256"],workflow="test"))

    def test_simple_prepares_every_design_then_stops_for_review(self):
        p = self.studio.create(dict(mode="silent", title="Draft", story="Lin visits the cafe.", workflow_mode="simple"))
        self.assertTrue(p["autobuild"])
        self.assertEqual(self.studio.next_stage(p)[0], "expand_bible")
        p.update(full_story_extracted=True, analyzed=True, questions=[{"id":"lighting"}])
        p["assets"]={"actor":dict(self.asset, approved=None, images=[self.ref]),
                     "cafe":dict(id="cafe", name="Cafe", kind="location", images=[], approved=None)}
        self.assertEqual(self.studio.next_stage(p)[:2], ("asset_image","actor"))
        p["assets"]["actor"]["candidate"]={"views":[self.ref]}
        self.assertEqual(self.studio.next_stage(p)[:2], ("asset_image","cafe"))
        p["assets"]["cafe"]["candidate"]={"views":[self.ref]}
        self.assertEqual(self.studio.next_stage(p)[0], "")
        p["assets"]["actor"]=self.asset
        self.assertEqual(self.studio.next_stage(p)[0], "reference_views")
        p = self.studio.command(p["id"], dict(action="autobuild", revision=p["revision"],
                                enabled=False, workflow_mode="advanced"))["project"]
        self.assertFalse(p["autobuild"])
        self.assertEqual(p["workflow_mode"], "advanced")
        self.assertFalse(self.studio.auto_next())

    def test_published_import_schedules_only_drafts_and_can_opt_out(self):
        data=dict(mode="silent",title="Screen",story="One actor",publish_references=True)
        actor=dict(id="actor",kind="character",form="standard",name="Lin",description="Adult",
                   images=[self.raw.getvalue()],versions=[],approved=None)
        parsed=dict(assets=dict(actor=actor),style="film",scenes={},seconds=12,titles=[])
        with patch.object(still_models,"installed",return_value=True):
            p=self.studio.create(data,copy.deepcopy(parsed))
            jobs=self.store.jobs(p["id"])
            self.assertEqual([j["kind"] for j in jobs],["reference_views"])
            self.assertEqual(jobs[0]["payload"]["options"]["study_model"],"flux2")
            for flags in [dict(prepare_views=False),dict(publish_references=False)]:
                doc=self.studio.create(dict(data,**flags),copy.deepcopy(parsed))
                self.assertEqual(self.store.jobs(doc["id"]),[])
            self.assertNotIn("training_images",p["assets"]["actor"])
            with patch.object(ca,"run",return_value=dict(actor=self.items)):
                self.studio.tick()
            self.assertEqual(self.store.job(jobs[0]["id"])["status"],"completed")
            fresh=self.store.get(p["id"])
            self.assertEqual(director.basis(p),director.basis(fresh))
            self.assertEqual(len(fresh["assets"]["actor"]["training_images"]),7)

    def test_all_studies_use_only_the_correct_published_source(self):
        for look in ca.LOOKS:
            for angle in ca.ANGLES:
                graph=ca.look_graph(self.asset,angle,"flux2",0,look)
                self.assertEqual(graph["ref_0"]["inputs"]["image"],self.ref["path"])
                self.assertNotIn("ref_1",graph)
        self.assertNotEqual(ca.graph(self.asset,"front","flux2"),ca.graph(self.asset,"back","flux2"))
        location=dict(self.asset,kind="location")
        self.assertEqual(len(ca.angles(location)),6)
        with self.assertRaises(ValueError):
            ca.look_graph(location,"front","flux2",0,"hair")
        self.assertIn("landmark",ca.graph(location,"left","flux2")["caption"]["inputs"]["text"])
        dog=copy.deepcopy(self.asset)
        dog["approved"]["design_spec"]=dict(species="dog")
        self.assertIn("animal",ca.graph(dog,"front","flux2")["caption"]["inputs"]["text"])
        body=dict(self.items[1],role="full_body_profile")
        dog["approved"]["images"].append(body)
        g=ca.graph(dog,"right_profile","flux2")
        self.assertEqual(g["ref_0"]["inputs"]["image"],self.ref["path"])
        self.assertEqual(g["ref_1"]["inputs"]["image"],body["path"])
        shadow=copy.deepcopy(self.asset)
        shadow["approved"].update(form="shadow",images=[dict(self.ref,role="silhouette_profile")])
        self.assertIn("flat silhouette",ca.graph(shadow,"back","flux2")["caption"]["inputs"]["text"])
        dancer=copy.deepcopy(self.asset)
        dancer["approved"]["images"]=[dict(self.ref,role="full_body_front")]
        self.assertIn("full-length",ca.graph(dancer,"front","flux2")["caption"]["inputs"]["text"])
        dancer["approved"]["description"]="Dancer in silhouette"
        self.assertIn("no visible facial details",ca.graph(dancer,"front","flux2")["caption"]["inputs"]["text"])

    def test_drafts_do_not_change_cut_or_enter_training_by_default(self):
        before=director.basis(self.proj)
        self.items[0]["excluded"]="Pose changed"
        self.items[1]["look"]="hair"
        for _ in range(2):
            ca.add_views(self.asset,self.items)
        self.assertEqual(len(self.asset["training_images"]),7)
        self.assertEqual(before,director.basis(self.proj))
        draft=lora_training.auto_draft_dataset(self.asset)
        self.assertFalse(any(r["reviewed"] for r in draft["images"]))
        self.assertNotIn(self.items[0]["path"],[r["path"] for r in draft["images"]])
        self.assertNotIn(self.items[1]["path"],[r["path"] for r in draft["images"]])
        self.assertNotIn("lora_training",self.asset)
        self.asset["approved"]["version"]+=1
        self.assertEqual(lora_training.training_sources(self.asset),[])
        self.assertNotEqual(before,director.basis(self.proj))

    def test_reject_mixed_references_before_writing(self):
        self.items[-1]["source"]="another actor"
        with self.assertRaises(ValueError):
            ca.add_views(self.asset,self.items)
        self.assertNotIn("training_images",self.asset)

    def test_dark_looks_and_replaced_designs_stay_out_of_auto_training(self):
        ca.add_views(self.asset,[dict(self.items[0],look="qipao",lighting_only=True)])
        self.assertFalse(lora_training.training_sources(self.asset))
        shadow=copy.deepcopy(self.asset)
        shadow["approved"].update(form="shadow",images=[dict(self.ref,role="silhouette_profile")])
        ca.add_views(shadow,[dict(self.items[1],look="mastiff",alternate_design=True)])
        self.assertEqual(lora_training.training_masters(shadow),[])
        self.assertEqual(lora_training.auto_draft_dataset(shadow)["images"],[])
        self.assertEqual(ca.graph(shadow,"left","flux2")["ref_0"]["inputs"]["image"],self.items[1]["path"])
        self.assertEqual(ca.sources(shadow)[0]["sha256"],self.ref["sha256"])

    def test_shadow_can_follow_the_floor(self):
        g=ca.shadow_graph("matte","plate",size=(512,320),floor=(290,266,40,20))
        self.assertEqual(g["ground0"]["inputs"]["y"],266)
        self.assertEqual(g["ground39"]["inputs"]["y"],305)
        self.assertEqual(g["composite"]["inputs"]["destination"],["ground",0])
        with self.assertRaises(ValueError):
            ca.shadow_graph("matte","plate",size=(512,320),floor=(290,266,75,20))

    def test_new_profile_attempt_keeps_saved_take(self):
        original=dict(sha256="opening",profile_holds=dict(actor=dict(opening="opening",source="ref",side="left")))
        take=dict(hold=dict(family="image"),image=original,movement_reference=dict(take=24))
        state=dict(blocked="s",takes=dict(s=take),profile_comparisons=dict(
            actor=dict(source="ref",side="left",candidates={"a":{}},votes=[],selected=None)))
        self.assertEqual(profile_casting.held_profiles(state)[0]["count"],1)
        profile_casting.request_profiles(state,"s")
        self.assertEqual(state["profile_comparisons"]["actor"]["round_id"],1)
        self.assertEqual(len(state["profile_history"]["actor"]),1)
        self.assertEqual(take["movement_reference"]["take"],24)
        self.assertIs(take["image"],original)
        self.assertNotEqual(profile_casting.graph(self.ref,"left","flux2",1001),
                            profile_casting.graph(self.ref,"left","flux2",1002))
