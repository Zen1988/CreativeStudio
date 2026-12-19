import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from PIL import Image

from studio import bible, director, media, workflows, preflight, shot_conditioning, lora_binding
from studio.atomic_write import atomic_write_text
from tests.test_studio_production import shot_plan


class IndependenceTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(Path("studio/config.example.json").read_text())

    def test_no_legacy_nodes_or_dangling_inputs(self):
        for g in preflight.samples(self.config):
            seen = set()
            def walk(key):
                if key in seen:
                    return
                seen.add(key)
                self.assertFalse(g[key]["class_type"].startswith(("VRGDG","IndexedImageFromFolder")))
                for value in g[key]["inputs"].values():
                    if isinstance(value,list):
                        walk(value[0])
            walk("result")
            self.assertEqual(seen,set(g))
        for file in Path("studio").glob("*.py"):
            self.assertNotIn("/vrgdg/",file.read_text(encoding="utf8").lower())

    def test_repair_endpoint_guides_only_the_coarse_pass(self):
        v=dict(self.config["video"],i2v_prompt="empty setting",width=1024,height=576,fps=24,
               seed=1,output_prefix="test",end_guide=.57,push_crop=[896,504,64,36])
        g=workflows.video(v,"start.png","audio.wav",137)
        self.assertEqual(g["end_guide"]["inputs"]["image"],["closer_view",0])
        self.assertEqual(g["guide_1"]["inputs"]["positive"],["end_guide",0])
        self.assertEqual(g["av_1"]["inputs"]["video_latent"],["end_guide",2])
        self.assertEqual(g["guide_2"]["inputs"]["positive"],["crop",0])
        self.assertNotIn("end_guide",workflows.video(v,"start.png","audio.wav",137,"previous.mp4"))
        del v["push_crop"]
        g=workflows.video(dict(v,guide_frame=45),"start.png","audio.wav",137)
        self.assertEqual(g["end_guide"]["inputs"]["frame_idx"],45)
        self.assertEqual(g["end_guide"]["inputs"]["image"],["still",0])

    def test_two_independent_passes_and_overlap(self):
        self.config["video"].update(use_custom_loras=True,lora_count=1,lora_1="a.safetensors",
                                    first_pass_strength_1=.4,second_pass_strength_1=.8)
        _, opening, g = preflight.samples(self.config)
        lora_binding.verify_graph(g,self.config["video"],True)
        self.assertEqual(g["context"]["inputs"]["frame_load_cap"],9)
        for i in (1,2):
            self.assertEqual(g[f"image_{i}"]["inputs"]["image"],["context",0])
        self.assertEqual(opening["empty"]["inputs"]["length"],49)
        self.assertEqual(g["empty"]["inputs"]["length"],57)
        g["guide_2"]["inputs"]["model"]=["first_pass_adapter_1",0]
        with self.assertRaises(ValueError):
            lora_binding.verify_graph(g,self.config["video"],True)

    def test_offline_read_only_report(self):
        client=Mock()
        client.request.side_effect=ConnectionRefusedError("offline")
        with patch.object(preflight,"inspect_python",return_value={}):
            report=preflight.check(self.config,client=client)
        self.assertFalse(report["ready_for_live_visual_test"])
        client.request.assert_called_once_with("/object_info",timeout=15)
        self.assertTrue(any(x["unknown"] and x["setting"]=="image.clip_name" for x in report["checks"]))

    def test_missing_nodes_and_models_are_actionable(self):
        client=Mock()
        client.request.return_value={"UNETLoader":{"input":{"required":{"unet_name":[["flux3-image-klein-demo"]]}}}}
        with patch.object(preflight,"inspect_python",return_value={}):
            report=preflight.check(self.config,client=client)
        checks={c["name"]:c for c in report["checks"]}
        self.assertIn("VHS_LoadVideoPath",checks["Video Helper Suite"]["detail"])
        self.assertIn("DiffusionModelLoaderKJ",checks["KJNodes"]["detail"])
        self.assertIn("diffusion_models",checks["Image model"]["hint"])
        self.assertFalse(report["ready_for_live_visual_test"])

    def test_multiple_references_reach_both_branches(self):
        request=dict(self.config["image"],width=768,height=448,seed=2,prompt="test",
                     image_ingredients=[{"path":"a.png"},{"path":"b.png"}])
        g=workflows.image(request)
        for sign in ("positive","negative"):
            self.assertEqual(g["guide"]["inputs"][sign],[sign+"_1",0])
            self.assertEqual(g[sign+"_1"]["inputs"]["conditioning"],[sign+"_0",0])
        request["unet_name"]="flux3-image-klein-demo"
        g=workflows.image(request)
        self.assertEqual(g["schedule"]["class_type"],"BasicScheduler")
        self.assertEqual(g["encoder"]["inputs"]["type"],"flux3")

    def test_short_windows_lock_is_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"cut.json"
            replace=Path.replace
            calls=[]
            def locked(self,target):
                calls.append(target)
                if len(calls)==1:raise PermissionError("busy")
                return replace(self,target)
            with patch.object(Path,"replace",locked):
                atomic_write_text(path,"new")
            self.assertEqual(path.read_text(),"new")
            self.assertEqual(len(calls),2)


class OpeningTests(unittest.TestCase):
    def setUp(self):
        self.shot=shot_plan(False)["shots"][0]
        self.assets={"lin":{"kind":"character","name":"Lin","description":"dark hair","images":[
            {"path":"front","sha256":"a","role":"full_body_front"},
            {"path":"back","sha256":"b","role":"full_body_back"}]}}

    def test_back_view_and_stale_guide(self):
        self.shot.update(image_prompt="Follow Lin from behind",motion_prompt="Track steadily")
        _,refs=shot_conditioning.image_inputs(self.shot,self.assets,"")
        self.assertEqual([r["path"] for r in refs],["back"])
        self.assertFalse(director.matching_references({},self.shot,self.assets,""))
        self.assertFalse(director.matching_references({"conditioning":{"references":[{"sha256":"a"}]}},self.shot,self.assets,""))
        self.assertTrue(director.matching_references({"conditioning":{"references":refs}},self.shot,self.assets,""))
        self.shot["image_prompt"]="First-person view follows a man into the alley"
        with self.assertRaisesRegex(ValueError,"unnamed"):
            shot_conditioning.check_framing(self.shot,self.assets)

    def test_people_detected_on_empty_road_cannot_pass(self):
        self.shot["incoming"]["cast"]=self.shot["outgoing"]["cast"]=[]
        engine=Mock()
        engine.survey_cast.return_value={"people":"present","evidence":"A figure in a hat"}
        job={"id":"00000000-0000-0000-0000-000000000001","project_id":"p"}
        result=director.check_take(engine,job,self.shot,{},{"image":{}},"image",None)
        self.assertEqual(result["decision"],"repair")
        engine.director_review.assert_not_called()
        result["correction"]="introduce a man in a hat"
        self.assertNotIn("hat",director.repair_direction(self.shot,result))

    def test_word_views_choose_back_and_reject_missing_picture(self):
        from tests.test_studio_bible import picture
        parts = ["[Film]", "Title: Test", "Story: Alley", "[Character: Lin]",
                 "Views: portrait, back", picture("red"), picture("blue")]
        with patch.object(bible, "word", return_value=parts[:-1]):
            with self.assertRaisesRegex(ValueError, "Views for Lin"):
                bible.parse(b"PK")
        with tempfile.TemporaryDirectory() as tmp, patch.object(bible, "word", return_value=parts):
            project = {}
            bible.apply(project,Path(tmp),bible.parse(b"PK"),True)
            asset = project["assets"]["asset_001"]["approved"]
            self.shot.update(image_prompt="Follow Lin from behind", motion_prompt="Track Lin")
            _, refs = shot_conditioning.image_inputs(self.shot, {"lin":asset}, "")
            self.assertEqual(refs,[asset["images"][1]])
            self.assertEqual(refs[0]["role"],"full_body_back")
            self.assertEqual(asset["images"][0]["role"],"identity_photo")

    def test_failed_or_different_cast_frame_is_not_recycled(self):
        self.shot.update(image_prompt="Follow Lin from behind", motion_prompt="Track Lin")
        image = {"conditioning":{"references":[{"sha256":"b"}],"visible_cast":[]}}
        self.assertFalse(director.matching_references(image,self.shot,self.assets,""))
        image["conditioning"]["visible_cast"]=["lin"]
        self.assertTrue(director.matching_references(image,self.shot,self.assets,""))
        image["quality"]={"decision":"repair"}
        self.assertFalse(director.matching_references(image,self.shot,self.assets,""))

    def test_wardrobe_must_be_verified_for_rear_view(self):
        engine=Mock()
        def verdict(job,prompt,images):
            checks = dict.fromkeys(job["checks"],"pass")
            checks["wardrobe"] = "not_applicable"
            return dict(checks=checks,evidence="Back visible")
        engine.director_review.side_effect=verdict
        result = director.inspect(engine,{},[],{"required_people":["Lin"]})
        self.assertEqual(result["decision"],"uncertain")

    def test_animal_identity_and_anatomy_are_critical_but_not_human_wardrobe(self):
        self.assets["lin"].update(design_spec={"species":"dog"})
        self.shot.update(asset_ids=["lin"], image_prompt="Dog at the gate",motion_prompt="Ears rise, then a bark.")
        self.assertEqual(shot_conditioning.required_people(self.shot,self.assets),[])
        self.assertEqual(shot_conditioning.visible_characters(self.shot,self.assets),["lin"])
        self.assertNotIn("closed lips",shot_conditioning.constraints(self.shot,self.assets))
        project={"style":"","shots":[self.shot],"assets":{"lin":{"approved":self.assets["lin"]}}}
        engine=Mock()
        for field,decision in (("wardrobe","pass"),("identity","uncertain"),("anatomy","uncertain")):
            def verdict(job,prompt,images):
                checks=dict.fromkeys(job["checks"],"pass")
                checks[field]="not_applicable"
                return dict(checks=checks,evidence="Visible dog at gate",correction="none",
                            findings=dict.fromkeys(job["findings"],"Same brown fur, four intact legs at gate"))
            engine.director_review.side_effect=verdict
            result=director.check_take(engine,{},self.shot,project,{"image":{}},"image",None)
            self.assertEqual(result["decision"],decision)
            self.assertEqual(result["correction"],"")
        engine.survey_cast.assert_not_called()

    def test_surface_recovery_restores_authored_picture_and_requires_review(self):
        self.shot.update(asset_ids=["street"],image_prompt="正对灰泥的近景，中央明亮留空。",motion_prompt="背景由明转黑。")
        self.shot["incoming"]["cast"]=self.shot["outgoing"]["cast"]=[]
        street={"kind":"location","name":"street","description":"lane","images":[{"path":"wide"}]}
        scene={"use":"start","image":{"path":"plaster","sha256":"test"}}
        p={"bible":{"scenes":{"1":scene}},"assets":{"street":{"approved":street}}}
        item={"image":{"path":"alley"},"image_pass":True,"motion_checks":{"framing":"fail"}}
        director.prepare_recovery(item,self.shot,p,0)
        self.assertEqual(item["image"],scene["image"])
        self.assertNotIn("image_pass",item)
        prompt,refs=shot_conditioning.image_inputs(self.shot,{"street":street},"",1)
        self.assertEqual(refs,[])
        self.assertNotIn("establishing view",prompt)
        self.assertIn("surface",prompt)

    def test_projection_and_prop_transfer_have_distinct_rules(self):
        self.shot.update(image_prompt="第一人称，墙面占满，角影",motion_prompt="定机。角影拉长。")
        self.assets["lin"].update(form="shadow")
        rules=shot_conditioning.constraints(self.shot,self.assets)
        self.assertIn("Tripod locked",rules)
        self.assertNotIn("closed lips",rules)
        self.assertNotIn("observer",rules)
        self.shot.update(image_prompt="从摊主手里接热饮",motion_prompt="接过杯子后离开。")
        self.assertIn("recipient",shot_conditioning.direction_rules(self.shot,self.assets))
        engine=Mock()
        def verdict(job,prompt,images):
            checks=dict.fromkeys(job["checks"],"pass")
            checks["action"]="not_applicable"
            return dict(checks=checks,evidence="Cup hidden")
        engine.director_review.side_effect=verdict
        self.assertEqual(director.inspect(engine,{},[],{"shot_rules":"transfer"},True)["decision"],"uncertain")

    def test_black_ending_and_intentional_fade(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames=[]
            for i, color in enumerate(("white","grey","black")):
                path=Path(tmp)/f"{i}.png"
                Image.new("RGB",(48,32),color).save(path)
                frames.append(media.import_file(Path(tmp),str(path),"image"))
            self.assertTrue(director.dark_transition(frames,"Steady rain"))
            self.assertFalse(director.dark_transition(frames,"Slow fade to black"))
            self.assertFalse(director.dark_transition(frames[2:]*3,"Night sky"))
