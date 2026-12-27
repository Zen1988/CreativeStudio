import json
from pathlib import Path
import tempfile
import unittest
import uuid
from unittest.mock import Mock, patch

from studio import dispatch, flux3, flux_caption, workflows, qwen_edit, face_audit, still_models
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
        from PIL import Image
        dims=graph["empty"]["inputs"]
        self.assertEqual((dims["width"],dims["height"]),(2048,1152))
        Image.new("RGB",(2048,1152)).save(engine.directory(job)/"candidate.png")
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

    def test_switch_after_distinct_confirmed_opening_faults_only(self):
        row=dict(id=self.shot["id"],stage="image",decision="repair",sha256="a",checks={"face_match":"fail"})
        other=dict(row,sha256="b",checks={"opening_hand_scale":"fail"})
        def choice(*rows,**shot):
            return still_models.choose(self.engine,{"reviews":rows},{**self.shot,**shot})
        with patch.object(still_models,"installed",return_value=True) as probe:
            for ignored in (row, dict(other,stage="video"), dict(other,withdrawn=True),
                            dict(other,decision="uncertain"), dict(other,id="other"),
                            dict(other,checks={"framing":"fail","face_match":"uncertain"}),
                            dict(other,original_review={"checks":{"framing":"fail"}})):
                self.assertIsNone(choice(row,ignored))
            for boundary in (dict(other,decision="pass"),dict(other,superseded_by_direction=True)):
                self.assertIsNone(choice(row,boundary,dict(other,sha256="c")))
            self.assertIsNone(choice(row,dict(other,qwen_edit={"source":"a"})))
            for override in (dict(wall_plate=True),dict(surface_parent="s"),dict(relation="continue")):
                self.assertIsNone(choice(row,other,**override))
            probe.assert_not_called()
            first=choice(row,other)
            self.assertEqual(first["id"],"flux2")
            failed=dict(row,sha256="c",still_profile=first)
            second=choice(row,other,failed)
            self.assertEqual(second["id"],"zimage")
            self.assertEqual(choice(row,other,failed,dict(row,sha256="d",still_profile=second))["id"],"qwen")
            self.engine.config["image"]["qwen_edit"]=False
            self.assertEqual(choice(row,other,failed)["id"],"zimage")
            probe.return_value=False
            self.assertIsNone(choice(row,other))
            probe.reset_mock()
            self.engine.config["image"]["auto_still_models"]=False
            self.assertIsNone(choice(row,other))
            probe.assert_not_called()

    def test_style_preference_starts_then_rotates_and_does_not_guess_from_people(self):
        config=self.engine.config["image"]
        config["style_models"]={"asian_live_action":"qwen","anime":"flux2","realism":"zimage"}
        def start(style,rows=()):
            base=dict(category="handoff")
            selected=still_models.choose(self.engine,dict(reviews=rows),self.shot,style,base)
            return selected["id"] if selected else "flux3"
        with patch.object(still_models,"installed",return_value=True) as probe:
            self.assertEqual(start("2000 年中国乡村心理悬疑片。35 mm 胶片"),"qwen")
            self.assertEqual(start("Chinese anime"),"flux2")
            self.assertEqual(start("Photorealistic street"),"zimage")
            self.assertEqual(start("雨天"),"flux3")
            row=dict(id=self.shot["id"],stage="image",decision="repair",checks={"identity":"fail"},
                     still_profile=dict(id="qwen"),sha256="old")
            self.assertEqual(start("Asian live action",[row]),"qwen")
            self.assertEqual(start("Asian live action",[row,dict(row,sha256="other")]),"flux3")
            probe.return_value=False
            self.assertEqual(start("anime"),"flux3")
            del config["style_models"]
            probe.return_value=True
            self.assertEqual(start("anime"),"flux2")
            row=dict(id="another",stage="image",decision="pass",sha256="hash",
                     still_profile=dict(id="flux2",style="anime",category="handoff"))
            self.assertEqual(start("anime",[row,row]),"flux3")
            rows=[row,dict(row,sha256="other",id="another2")]
            self.assertEqual(start("anime",rows),"flux2")
            self.assertEqual(start("realism",rows),"flux2")
            self.assertEqual(start("Chinese live action",rows),"flux3")
            rows[1]["withdrawn"]="identity error"
            self.assertEqual(start("anime",rows),"flux3")

    def test_switch_graphs_retain_references_and_resume_exact_model(self):
        refs=self.refs+[save_bytes(self.root,b,".png","test") for b in (b"three",b"four")]
        for ref in refs[1:]:
            ref["role"]="identity_photo"
        for key in still_models.NAMES:
            job=dict(self.job,id=str(uuid.uuid4()),still_profile=dict(id=key),full_scene_caption=True)
            engine=self.engine
            engine.client.graph.side_effect=Pending("render")
            with self.assertRaises(Pending):
                engine.image(job,"Reference 1: street. Reference 4: giver.",refs,77)
            graph=engine.client.graph.call_args.args[1]
            if key=="qwen":
                self.assertEqual(graph["latent"]["class_type"],"EmptySD3LatentImage")
                self.assertEqual(graph["image1"]["inputs"]["image"],refs[1]["path"])
                self.assertEqual(graph["image4"]["inputs"]["image"],refs[0]["path"])
                self.assertIn("Picture 4: street. Picture 3: giver.",graph["positive"]["inputs"]["prompt"])
                for side in ("positive","negative"):
                    self.assertEqual(graph[side+"_4"]["inputs"]["latent"],["ref4",0])
                self.assertEqual(graph["sample"]["inputs"]["seed"],77)
            else:
                self.assertEqual(graph["model"]["inputs"]["unet_name"],still_models.FLUX2)
                self.assertEqual(graph["encoder"]["inputs"]["type"],"flux2")
                self.assertEqual(graph["ref_3"]["inputs"]["image"],refs[3]["path"])
                if key=="zimage":
                    self.assertEqual(graph["layout_model"]["inputs"]["unet_name"],still_models.ZIMAGE)
                    self.assertEqual(graph["layout_sample"]["inputs"]["negative"],["layout_negative",0])
                    self.assertEqual(graph["layout_negative"]["class_type"],"ConditioningZeroOut")
                    for side in ("positive","negative"):
                        node="layout_guide_"+side
                        self.assertEqual(graph["guide"]["inputs"][side],[node,0])
                        self.assertEqual(graph[node]["inputs"]["conditioning"],[side+"_3",0])
            job.pop("still_profile")
            with self.assertRaises(Pending):
                engine.image(job,"different",[],99)
            self.assertEqual(engine.client.graph.call_args.args[1],graph)
            (engine.directory(job)/"candidate.png").write_bytes(b"test")
            saved=engine.image(job,"different",[],99)
            self.assertEqual(saved["still_profile"]["id"],key)
            self.assertIn("giver",saved["render_prompt"])
            self.assertNotIn("flux_profile",saved)

    def test_variant_reuses_caption_and_reference_order_on_restart(self):
        from studio import opening_candidates
        from PIL import Image
        import io
        buffer=io.BytesIO()
        Image.new("RGB",(1024,576),"blue").save(buffer,"PNG")
        worker=Mock(engine=self.engine)
        self.engine.prepare_flux_caption=Mock(side_effect=AssertionError("second caption"))
        for key in ("flux2","qwen"):
            job=dict(self.job,id=str(uuid.uuid4()),payload=dict(options=dict(seed=144)))
            caption="Picture 1: An alley beside a bucket."
            source=dict(save_bytes(self.root,buffer.getvalue(),".png","source"),still_profile=dict(id=key),
                        render_prompt=caption,conditioning=dict(references=self.refs),asset_snapshot={})
            self.engine.client.graph.side_effect=Pending("render")
            with self.assertRaises(Pending):
                opening_candidates.variant(worker,job,source)
            graph=self.engine.client.graph.call_args.args[1]
            if key=="qwen":
                self.assertEqual(graph["positive"]["inputs"]["prompt"],caption)
                self.assertEqual(graph["sample"]["inputs"]["seed"],144)
                self.assertEqual(graph["image1"]["inputs"]["image"],self.refs[0]["path"])
            else:
                self.assertEqual(graph["caption"]["inputs"]["text"],caption)
                self.assertEqual(graph["noise"]["inputs"]["noise_seed"],144)
                self.assertEqual(graph["ref_0"]["inputs"]["image"],self.refs[0]["path"])
            canvas=graph["latent" if key=="qwen" else "empty"]["inputs"]
            self.assertEqual((canvas["width"],canvas["height"]),(2048,1152))
            target=self.engine.directory(job)/"candidate.png"
            target.write_bytes(buffer.getvalue())
            with self.assertRaisesRegex(ValueError,"shot dimensions"):
                opening_candidates.variant(worker,job,source)
            Image.new("RGB",(2048,1152),"blue").save(target)
            worker._managed.side_effect=lambda project,result,kind:result
            result=opening_candidates.variant(worker,job,source)
            self.assertEqual(result["render_prompt"],caption)
            self.assertEqual(result["conditioning"],source["conditioning"])

    def test_missing_optional_registry_cannot_break_render_selection(self):
        for key in still_models.NAMES:
            self.assertFalse(still_models.installed(self.engine.client,key))
            self.engine.client.request.side_effect=OSError()
            self.assertFalse(still_models.installed(self.engine.client,key))
            self.engine.client.request.side_effect=None

    def test_fantasy_preferences_can_use_different_workers_by_shot_type(self):
        from studio import sdxl
        config=self.engine.config["image"]
        config["unet_name"]=still_models.FLUX2
        config["style_models"]={"fantasy":{"environment":"sdxl","handoff":"qwen"}}
        place={"set":{"kind":"location"}}
        def route(category,assets):
            return still_models.choose(self.engine,{},self.shot,"Epic high fantasy",dict(category=category),assets)
        with patch.object(still_models,"installed",return_value=True),patch.object(sdxl,"available",return_value=True):
            self.assertEqual(route("handoff",self.assets)["id"],"qwen")
            self.assertEqual(route("environment",place)["id"],"sdxl")
            self.assertIsNone(still_models.base_profile(self.engine,{"models":{"image":{"unet_name":"pin"}}},self.shot,self.assets))

    def test_sdxl_uses_reviewed_actor_order_and_distinct_masks(self):
        from studio import sdxl,lora_binding
        refs=[dict(r,role="identity_photo") for r in self.refs]
        row=dict(id=self.shot["id"],stage="image",sha256=self.refs[0]["sha256"],decision="repair",
                 findings={"opening_face_a":"a · Position 2.","opening_face_b":"b · Position 1."},
                 checks={"face_match":"fail"},attempt=5)
        source=dict(self.refs[0],conditioning=dict(references=refs,shot_id=self.shot["id"],
                    asset_versions={"a":None,"b":None},visible_cast=["a","b"]))
        take=dict(rejected=source,hold=dict(family="image"),attempts=dict(image=2))
        state=dict(takes={row["id"]:take},reviews=[row])
        shot=dict(self.shot,relation="new_scene")
        with patch.object(sdxl,"available",return_value=True):
            selection=still_models.choose(self.engine,state,shot,assets=self.assets)
        self.assertEqual(selection["id"],"sdxl")
        self.assertTrue(still_models.reopen(state,shot,selection))
        self.assertFalse(still_models.reopen(state,shot,selection))
        self.assertEqual(take["take_offset"]+4,6)
        job=dict(self.job,still_profile=selection,full_scene_caption=True)
        self.engine.client.graph.side_effect=Pending("render")
        with self.assertRaises(Pending):
            self.engine.image(job,"Two actors",refs,seed=23)
        graph=self.engine.client.graph.call_args.args[1]
        self.assertEqual(graph["ref_0"]["inputs"]["image"],refs[1]["path"])
        self.assertEqual(graph["face_1"]["inputs"]["attn_mask"],["mask_1",0])
        self.assertEqual(graph["mask_1"]["inputs"]["x"],512)
        self.assertEqual(graph["model"]["inputs"]["ckpt_name"],sdxl.CHECKPOINT)
        graph["sample"]["inputs"]["model"]=["model",0]
        with self.assertRaises(ValueError):
            lora_binding.verify_graph(graph,{})
        row["findings"]["opening_face_a"]="a · Position 1."
        self.assertIsNone(sdxl.setup(state,shot,self.assets))

    def test_reopening_never_changes_supplied_or_protected_takes(self):
        key=self.shot["id"]
        profile=dict(id="flux2",tried=["flux3"])
        for flag in ("image","video_pass","model_recovery","protected_source","surface_parent","authored_start_only"):
            take=dict(hold=dict(family="image"),rejected=dict(sha256="x"))
            take[flag]=True
            state=dict(takes={key:take},reviews=[dict(id=key,stage="image",decision="repair",sha256="x",attempt=5)])
            self.assertFalse(still_models.reopen(state,dict(self.shot,relation="new_scene"),profile))
            self.assertIn("hold",take)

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

    def test_one_texture_pass_between_flux_and_qwen(self):
        from PIL import Image
        from studio import media
        shot=dict(self.shot,relation="new_scene")
        row=dict(id=shot["id"],stage="image",decision="repair",sha256="a",
                 checks=dict(cast="pass",anatomy="pass",opening_eyes_a="fail"))
        state=dict(reviews=[row,dict(row,sha256="b",qwen_edit={"source":"raw"})])
        profile=dict(id="C",category="handoff")
        with patch.object(still_models,"installed",return_value=True):
            self.assertIsNone(still_models.choose(self.engine,state,shot,base=profile))
            self.assertTrue(profile["texture_pass"])
            state["reviews"].append(dict(row,sha256="c",flux_profile=profile,qwen_edit={"source":"texture"}))
            self.assertEqual(still_models.choose(self.engine,state,shot,base=dict(id="C"))["id"],"flux2")
        path=self.root/"raw.png"
        Image.new("RGB",(32,16),"grey").save(path)
        original=dict(media.import_file(self.root,path,"image"),render_prompt="two people",flux_profile=profile)
        with patch.object(qwen_edit,"installed",return_value=True):
            qwen_edit.schedule(self.engine,shot,self.assets,original,81)
        studio=Studio(Mock(root=self.root),self.engine)
        self.engine.client.graph.side_effect=Pending("queued")
        with self.assertRaises(Pending):
            qwen_edit.finish(studio,self.job,original)
        graph=self.engine.client.graph.call_args.args[1]
        self.assertEqual(graph["schedule"]["class_type"],"ManualSigmas")
        self.assertEqual(graph["source"]["inputs"]["image"],original["path"])
        Image.new("RGB",(32,16),"white").save(self.engine.directory(self.job)/"edited.png")
        texture=qwen_edit.finish(studio,self.job,original)
        self.assertEqual(texture["flux2_touch"]["source"],original["sha256"])
        self.assertNotIn("texture_pass",texture["pending_edit"])
        job=dict(self.job,id=str(uuid.uuid4()))
        Image.new("RGB",(32,16),"black").save(self.engine.directory(job)/"edited.png")
        result=qwen_edit.finish(studio,job,texture)
        self.assertEqual(result["qwen_edit"]["source"],texture["sha256"])
        self.assertNotIn("pending_edit",result)
        self.assertEqual(len({i["sha256"] for i in (original,texture,result)}),3)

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
