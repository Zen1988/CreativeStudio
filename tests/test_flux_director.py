import json
from pathlib import Path
import tempfile
import unittest
import uuid
from unittest.mock import Mock, patch

from studio import dispatch, flux3, flux_caption, workflows, qwen_edit, face_audit
from studio.comfy import Pending
from studio.engine import LiveEngine
from studio.media import save_bytes
from studio.service import Studio


class FluxDirectorTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.engine=LiveEngine(self.root,dict(image=dict(flux3.FILES),
            image_quality=dict(enabled=True,model="vision",mmproj="projector")))
        self.engine.client=Mock()
        self.engine.client.request.return_value=[flux3.BASE,flux3.FILES["unet_name"]]
        self.job=dict(id=str(uuid.uuid4()),project_id="test",director=True)
        self.shot=dict(id="shot_1",image_prompt="A reaches.",motion_prompt="B hands the cup to A.",
                       incoming={"cast":["a","b"]},outgoing={"cast":["a","b"]},opening_cue="Before contact")
        self.refs=[save_bytes(self.root,b,".png","test") for b in (b"one",b"two")]
        self.assets={name:dict(name=name,kind="character",images=[ref],description="adult")
                     for name,ref in zip(("a","b"),self.refs)}

    def test_all_profiles_and_base_default(self):
        for key,(model,steps,cfg) in flux3.PROFILES.items():
            request=dict(flux3.FILES,unet_name=model,prompt="test",seed=47,width=1536,height=864)
            if key in ("B","C"):
                request.update(flux3_steps=steps)
            graph=workflows.image(request)
            self.assertEqual(graph["schedule"]["inputs"]["steps"],steps)
            self.assertEqual(graph["guide"]["inputs"]["cfg"],cfg)
            self.assertEqual(graph["noise"]["inputs"]["noise_seed"],47)
            self.assertEqual(graph["sampler"]["inputs"]["sampler_name"],"euler")
            for bad in (dict(flux3_steps=0),dict(flux3_cfg=float("nan"))):
                with self.assertRaises(ValueError):
                    workflows.image({**request,**bad})

    def test_automatic_selection_respects_installed_models_and_overrides(self):
        self.assertEqual(flux3.category(self.shot,self.assets),"handoff")
        def choose(state):
            return flux3.choose(self.engine,state,self.shot,self.assets)
        self.assertEqual(choose({})["id"],"A")
        path=self.root/"flux3_calibration.json"
        path.write_text(json.dumps({"version":1,"scores":{"handoff":{"B":.71,"D":.84,"external":1}}}))
        self.assertEqual(choose({})["id"],"D")
        self.engine.client.request.return_value=[]
        self.assertEqual(choose({})["id"],"B")
        self.assertIsNone(choose({"models":{"image":{"unet_name":"locked"}}}))
        for override in (dict(auto_flux3=False),dict(flux3_steps=20),dict(use_custom_loras=True),
                         dict(unet_name=flux3.BASE)):
            self.engine.config["image"]={**flux3.FILES,**override}
            self.assertIsNone(choose({}))

    def test_adaptation_deduplicates_files_keeps_categories_separate_and_rotates(self):
        state={"reviews":[]}
        def select():
            return flux3.select(state,self.shot,"handoff",[flux3.FILES["unet_name"]],{"C":.75})
        self.assertEqual(select()["id"],"C")
        row=dict(stage="image",id="other",decision="pass",sha256="hash",
                 flux_profile={"id":"B","category":"handoff"})
        state["reviews"]=[row,row,dict(row,sha256="solo",flux_profile={"id":"C","category":"solo"})]
        self.assertEqual(select()["id"],"B")
        self.assertEqual(select()["observations"],1)
        state["reviews"].append(dict(row,id=self.shot["id"],sha256="second",withdrawn="Retake"))
        self.assertEqual(select()["id"],"C")
        self.assertEqual(select()["tried"],["B"])
        state["reviews"].append(dict(row,id=self.shot["id"],sha256="third",decision="uncertain",
                                     flux_profile={"id":"C","category":"handoff"}))
        self.assertEqual(select()["id"],"A")

    def test_vision_expansion_uses_identical_order_and_only_once_per_input(self):
        engine=self.engine
        self.job["caption_context"]=flux_caption.constraints(self.shot,self.assets,self.refs)
        engine._vision=Mock(return_value={"caption":"A still of a coffee counter with two adults and a single ceramic cup."})
        engine.client.graph.side_effect=Pending("render")
        instruction="Opening direction, not part of the final caption."
        caption=engine.prepare_flux_caption(self.job,instruction,self.refs)
        self.assertIn("giver alone",caption)
        self.assertNotIn(instruction,caption)
        self.assertEqual([r for _,r in engine._vision.call_args.args[3]],self.refs)
        self.assertEqual(engine.prepare_flux_caption(self.job,instruction,self.refs),caption)
        with self.assertRaises(Pending):
            engine.image(self.job,instruction,self.refs)
        engine._vision.assert_called_once()
        graph=engine.client.graph.call_args.args[1]
        self.assertEqual(graph["caption"]["inputs"]["text"],caption)
        self.assertEqual(graph["ref_0"]["inputs"]["image"],self.refs[0]["path"])
        # A resumed graph must never pick up changed settings, seed or prompt.
        engine.config["image"]["flux3_steps"]=32
        with self.assertRaises(Pending):
            engine.image(self.job,"changed",self.refs,seed=199)
        self.assertEqual(engine.client.graph.call_args.args[1],graph)
        engine._vision.assert_called_once()

    def test_caption_cache_distinguishes_order_direction_and_model(self):
        self.engine._vision=Mock(return_value={"caption":"A wide view of a weathered wooden cabin in pale side light."})
        for prompt,refs in [("a",self.refs),("a",self.refs[::-1]),("b",self.refs[::-1])]:
            self.engine.prepare_flux_caption(self.job,prompt,refs)
        self.engine.config["image_quality"]["model"]="new"
        self.engine.prepare_flux_caption(self.job,"b",self.refs[::-1])
        self.assertEqual(self.engine._vision.call_count,4)

    def test_director_service_prepares_then_renders_the_profile_and_same_caption(self):
        engine=self.engine
        studio=Studio(Mock(root=self.root),engine)
        shot=dict(self.shot,relation="new_scene",asset_ids=list(self.assets),repair_notes="")
        project=dict(id="test",style="natural",shots=[shot],assets={
            k:dict(approved=dict(a,design_notes="")) for k,a in self.assets.items()})
        job=dict(self.job,kind="shot_image",payload={"options":{}})
        engine._vision=Mock(return_value={"caption":"Two adults stand at a stall, one extending a drink toward the other."})
        text=studio.render_shot(dict(job,prepare_flux=True),project,shot["id"])
        engine.client.graph.assert_not_called()
        engine.client.graph.side_effect=Pending("wait")
        choice=flux3.select({},shot,"handoff",[flux3.FILES["unet_name"]],{"C":.7})
        with self.assertRaises(Pending):
            studio.render_shot(dict(job,flux_profile=choice),project,shot["id"])
        engine._vision.assert_called_once()
        graph=engine.client.graph.call_args.args[1]
        self.assertEqual(graph["caption"]["inputs"]["text"],text)
        self.assertEqual(graph["schedule"]["inputs"]["steps"],32)
        (engine.directory(job)/"candidate.png").write_bytes(b"sample")
        result=engine.image(job,"ignored",[])
        self.assertEqual(result["flux_profile"],choice)
        self.assertEqual(result["render_prompt"],text)

    def test_caption_ready_shots_wait_for_the_other_planning_tasks(self):
        def shot(key):
            return dict(id=key,relation="new_scene",image_prompt="Village",motion_prompt="Still")
        state=dict(shots=[shot("a"),shot("b")],batch=["a","b"],takes={
            "a":dict(priority=True,prepared_flux="id",blocking={"framing":"wide"}),
            "b":dict(blocking={"framing":"medium"})})
        self.assertEqual(dispatch.group(state,{},None),["b","a"])
        state["takes"]["b"]["prepared_flux"]="next"
        self.assertEqual(dispatch.group(state,{},None),["a","b"])

    def test_text_expansion_preserves_trigger_and_rejects_empty_result(self):
        self.engine.text=Mock(return_value={"text":json.dumps({"caption":"A sweeping landscape with a glass building by a lake at sunrise."})})
        self.assertIn("Location trigger: XYZ",self.engine.prepare_flux_caption(self.job,"Location trigger: XYZ",[]))
        self.engine.text.return_value={"text":'{"caption":""}'}
        with self.assertRaises(ValueError):
            self.engine.prepare_flux_caption(self.job,"Other",[])

    def test_caption_sampler_fault_only_falls_back_for_writing(self):
        self.engine._vision=Mock(side_effect=ValueError("exception: access violation reading 0x0"))
        self.engine.text=Mock(return_value={"text":json.dumps({"caption":"Two adults exchange a cup near a stone bridge at dawn."})})
        self.engine.prepare_flux_caption(self.job,"bridge",self.refs)
        schema=self.engine._vision.call_args.args[1]["cut_review"]
        self.assertEqual(schema["properties"]["caption"],{"type":"string"})
        cache=json.loads((self.engine.directory(self.job)/"flux3_caption.json").read_bytes())
        self.assertFalse(cache["visual"])
        self.assertTrue(cache["fallback"])
        self.engine._vision.side_effect=Pending("busy")
        with self.assertRaises(Pending):
            self.engine.prepare_flux_caption(self.job,"new",self.refs)

    def test_waits_for_async_model_release_only_with_automatic_offload(self):
        from studio.shared_gemma import wait_for_release
        task={"model":self.refs[0]["path"],"mmproj":self.refs[1]["path"]}
        with patch("studio.review_runtime.free_vram",side_effect=[0,24*1024**3]) as probe, \
                patch("studio.shared_gemma.time.sleep") as sleep:
            wait_for_release(dict(task,gpu_layers=0))
            probe.assert_not_called()
            wait_for_release(task)
            self.assertEqual(probe.call_count,2)
            sleep.assert_called_once()

    def test_qwen_edits_only_fresh_visible_cast_and_preserves_source(self):
        from PIL import Image
        from studio import media
        source=self.root/"still.png"
        Image.new("RGB",(32,16),"grey").save(source)
        original=media.import_file(self.root,source,"image")
        shot=dict(self.shot,relation="new_scene",precontact=True)
        plan=qwen_edit.plan(shot,self.assets,"two people",81)
        self.assertEqual(plan["portraits"],self.refs)
        for override in (dict(relation="continue"),dict(surface_parent=True),dict(face_policy={"a":{"mode":"hidden"}})):
            self.assertIsNone(qwen_edit.plan({**shot,**override},self.assets,"people",81))
        image=dict(original,render_prompt="two people",flux_profile={"id":"C"})
        with patch.object(qwen_edit,"installed",return_value=False) as installed:
            qwen_edit.schedule(self.engine,shot,self.assets,image,81)
            self.assertNotIn("pending_edit",image)
            installed.return_value=True
            self.engine.config["image"]["qwen_edit"]=False
            qwen_edit.schedule(self.engine,shot,self.assets,image,81)
            self.assertNotIn("pending_edit",image)
            self.engine.config["image"]["qwen_edit"]=True
            qwen_edit.schedule(self.engine,shot,self.assets,image,81)
        self.assertEqual(image["pending_edit"],plan)
        studio=Studio(Mock(root=self.root),self.engine)
        client=self.engine.client
        client.graph.side_effect=Pending("queued")
        with self.assertRaises(Pending):
            qwen_edit.finish(studio,self.job,image)
        graph=client.graph.call_args.args[1]
        self.assertEqual(graph["image1"]["inputs"]["image"],original["path"])
        self.assertEqual(graph["image3"]["inputs"]["image"],self.refs[1]["path"])
        self.assertEqual(graph["positive"]["inputs"]["image1"],graph["negative"]["inputs"]["image1"])
        self.assertEqual(graph["sample"]["inputs"]["seed"],81)
        client.graph.side_effect=ValueError("Execution error")
        failed=qwen_edit.finish(studio,self.job,image)
        self.assertIn("Execution error",failed["edit_notice"])
        self.assertEqual(failed["sha256"],original["sha256"])
        Image.new("RGB",(32,16),"white").save(self.engine.directory(self.job)/"edited.png")
        edited=qwen_edit.finish(studio,self.job,image)
        self.assertNotIn("pending_edit",edited)
        self.assertEqual(edited["qwen_edit"]["source"],original["sha256"])
        self.assertNotEqual(edited["sha256"],original["sha256"])
        self.assertEqual(edited["flux_profile"],image["flux_profile"])
        media.verify(original)
        media.verify(edited)

    def test_qwen_edits_are_grouped_after_flux_before_reviews(self):
        state=dict(shots=[dict(id=k,relation="new_scene",image_prompt="Room",motion_prompt="Still") for k in "abc"],
            batch=list("abc"),takes={"a":dict(image={"path":"ready"},priority=True),
            "b":dict(image={"pending_edit":{"seed":81}}),"c":dict(blocking={"framing":"wide"},prepared_flux="x")})
        self.assertEqual(dispatch.group(state,{},None),["c","b","a"])

    def test_rejected_edit_can_only_restore_an_independently_passing_source(self):
        source,edited=self.refs
        take={"image":dict(edited,qwen_edit={"source":source["sha256"]})}
        rejected={"decision":"repair","evidence":"blurred face"}
        compare=Mock(return_value={"decision":"uncertain"})
        self.assertEqual(qwen_edit.compare_source(self.root,take,rejected,compare)["decision"],"repair")
        self.assertEqual(take["image"]["sha256"],edited["sha256"])
        compare.return_value={"decision":"pass"}
        verdict=qwen_edit.compare_source(self.root,take,rejected,compare)
        self.assertEqual(verdict["rejected_edit"]["sha256"],edited["sha256"])
        self.assertEqual(take["image"]["sha256"],source["sha256"])
        self.assertNotIn("qwen_edit",take["image"])
        self.assertEqual(compare.call_count,2)

    def test_older_openings_checked_once_after_lead_without_replacing_clips(self):
        project={"assets":{k:dict(approved=a) for k,a in self.assets.items()}}
        state=dict(shots=[dict(self.shot,id=k,relation="new_scene",asset_ids=list(self.assets))
                          for k in ("still","done","changed")],takes={"lead":{},
                   "still":dict(image=self.refs[0],image_pass=True,hold={"family":"video"}),
                   "done":dict(image=self.refs[1],image_pass=True,video_pass=True,video={"sha256":"keep"}),
                   "changed":dict(image=self.refs[0],image_pass=True)},reviews=[
                       dict(id="still",stage="image",decision="pass",sha256=self.refs[0]["sha256"])])
        face_audit.queue(state,"lead","done")
        self.assertIsNone(face_audit.next_check(state))
        state["takes"]["lead"]["image_pass"]=True
        self.assertEqual(face_audit.next_check(state),"done")
        state["takes"]["changed"]["image"]=self.refs[1]
        def failed(*args):
            args[-1].update(decision="repair",checks={"opening_eyes_1":"fail"},evidence="Malformed eye",
                            correction="Align visible irises.")
        with patch("studio.face_visibility.resolve",return_value={}), patch(
                "studio.opening_review.check",side_effect=failed) as check:
            while key:=face_audit.next_check(state):
                face_audit.check(self.engine,self.job,state,project,key)
            self.assertEqual(check.call_count,2)
        face_audit.queue(state,"lead","still")
        self.assertIsNone(face_audit.next_check(state))
        results=state["face_audit"]["results"]
        self.assertEqual(results["done"]["status"],"flag")
        self.assertEqual(results["changed"]["status"],"superseded")
        self.assertEqual(state["takes"]["done"]["video"]["sha256"],"keep")
        self.assertTrue(state["takes"]["done"]["video_pass"])
        self.assertNotIn("image_pass",state["takes"]["still"])
        self.assertNotIn("hold",state["takes"]["still"])
        self.assertTrue(state["takes"]["still"]["fresh"])
        self.assertEqual(state["reviews"][0]["withdrawn"],"Malformed eye")
