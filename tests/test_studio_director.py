import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from studio import director, media, storyline
from studio.engine import LiveEngine
from studio.planning_context import PlanningOverflow
from studio.comfy import Client, Pending, Uncertain
from studio.service import Studio
from studio.store import Store
from tests.test_studio_storyline import StoryEngine
from tests.test_studio_production import STORY, extracted, shot_plan


class FilmEngine(StoryEngine):
    def text(self, job, instruction):
        if instruction.startswith("Direct the complete"):
            return {"text":json.dumps(dict.fromkeys(job["json_schema"]["required"], "Track Lin approaching the door."))}
        return super().text(job,instruction)

    def director_review(self, job, prompt, images):
        result = self.review_decisions.pop(0) if self.review_decisions else "pass"
        evidence = {"findings":dict.fromkeys(job["findings"],"Frame 1 through end: stable red sleeve"),
                    "observation":{"events":"The sleeve moves","last_focus":"person","last_gaze":"elsewhere"}}
        count = sum(label.startswith("Candidate ") for label,_ in images)
        evidence["physical"] = {"key":{"path":"continuous",**{
            f"frame_{n+1}":{"holder":"lin","support":"right_hand","evidence":"Lin grips the brass key"}
            for n in range(count)}}}
        evidence["opening"] = evidence["physical"]
        if result in ("action","cast"):
            checks = dict.fromkeys(job["checks"],"pass")
            checks[result]="fail"
            return {**evidence,"checks":checks, "evidence":"extra figure in frame 1" if result=="cast" else "sleeve motion",
                    "correction":"fix sleeve"}
        return {**evidence,"checks":dict.fromkeys(job["checks"],result), "evidence":"red sleeve", "correction":"fix sleeve"}

    def video(self, job, shot, keyframe, audio, previous=""):
        result = super().video(job,shot,keyframe,audio,previous)
        result["review_frames"] *= 3
        return result


class DirectorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(tmp.name)
        self.engine = FilmEngine(tmp.name)
        self.studio = Studio(self.store,self.engine)
        self.pid = self.store.create("Test", STORY, "silent")["id"]
        path = Path(tmp.name)/"view.png"
        Image.new("RGB",(32,24),"blue").save(path)
        self.ref = media.import_file(self.studio.project_root(self.pid),str(path),"image")
        assets = {}
        for item in extracted()["assets"]:
            asset = {**item,"images":[self.ref],"version":1}
            assets[item["id"]] = {**asset,"approved":asset}
        self.store.update(self.pid,1,lambda p:p.update(assets=assets))

    def project(self):
        return self.store.get(self.pid)

    def run_job(self, action="direct", **options):
        job = self.studio.command(self.pid,{"action":action,"revision":self.project()["revision"],**options})["job"]
        for step in range(100):
            Studio(self.store,self.engine).tick()
            result = self.store.job(job["id"])
            if result["status"]!="running":
                break
        self.assertEqual(result["status"],"completed",result["error"])
        return result["result"]

    def test_treatment_divides_on_scene_boundaries_and_combines_in_order(self):
        p = self.project()
        p["bible"] = {"scenes":{str(i):{"name":str(i),"fields":{}} for i in range(1,5)}}
        p["storyline"] = [{"id":str(i), "duration":4, "asset_ids":["tower"],
                           "scene_bible":{"number":str(number),"part":part},
                           "lyric_ids":[i], "lyric_text":"verse "+str(i), "summary":"beat "+str(i)}
                          for i,(number,part) in enumerate([(1,1),(1,2),(1,3),(2,1),(3,1),(4,1)],1)]
        # Force the exact midpoint to be a continuation.
        p["storyline"].append({"id":"7","duration":3,"asset_ids":["tower"],"lyric_ids":[7],
                               "lyric_text":"verse 7", "summary":"end", "scene_bible":{"number":"4","part":2}})
        p["storyline"][2]["scene_bible"] = {"number":"2","part":1}
        p["storyline"][3]["scene_bible"] = {"number":"2","part":2}
        calls = []
        def limited(job, prompt):
            data = json.loads(prompt.split("SOURCE DATA:\n")[1])
            calls.append((job,data))
            if "range" not in data:
                raise PlanningOverflow({"context_max":16384, "required":18000})
            return {"text":json.dumps(dict.fromkeys(job["json_schema"]["required"],job["section"]))}
        self.engine.text = limited
        result = director.treatment(self.engine, {"id":"00000000-0000-0000-0000-000000000001"},p,"brief")
        self.assertEqual(len({job["id"] for job,_ in calls}),4)
        a,b,joined = [data for _,data in calls[1:]]
        self.assertFalse(a["range"]["final"])
        self.assertTrue(b["range"]["final"])
        self.assertFalse(set(a["scene_instructions"]) & set(b["scene_instructions"]))
        self.assertEqual([r["lyrics"] for r in a["timeline"]+b["timeline"]],["verse "+str(i) for i in range(1,8)])
        self.assertEqual(joined["last_beat"]["beat"],"end")
        self.assertIn("Part A",joined["A"]["opening"])
        self.assertIn("Part B",joined["B"]["resolution"])
        self.assertIn("Combining",result["resolution"])

    def test_failed_take_replans_staging_before_next_render(self):
        self.engine.plans_blocking = True
        self.engine.review_decisions.extend(["pass","action","pass"])
        prompts = []
        original = self.engine.text
        def direct(job,prompt):
            if not prompt.startswith("Direct one film shot"):
                return original(job,prompt)
            prompts.append(prompt)
            return {"text":json.dumps({**dict.fromkeys(job["json_schema"]["required"],"Eye level"),
                                       "opening":"Stand beside the door","movement":"Grip the key",
                                       "exit":"Settle at the threshold "+str(len(prompts))})}
        self.engine.text = direct
        result = self.run_job(seconds=18)
        self.assertIn("sleeve motion",prompts[1])
        self.assertIn("Settle at the threshold 1",prompts[1])
        self.assertIn("Settle at the threshold 2",self.engine.video_calls[1]["shot"]["motion_prompt"])
        self.assertEqual(result["reviews"][1]["blocking"]["movement"],"Grip the key")
        self.assertIn("light",result["reviews"][1]["preserved"])
        self.assertEqual(self.engine.video_calls[0]["shot"]["keyframe"]["sha256"],
                         self.engine.video_calls[1]["shot"]["keyframe"]["sha256"])
        self.assertEqual(self.engine.video_calls[0]["audio"],self.engine.video_calls[1]["audio"])

    def test_one_bad_frame_overrules_a_passing_take_and_prompts_retry(self):
        self.engine.scans_every_frame = True
        inspected = []
        def scan(job,video,spec):
            inspected.append(spec["id"])
            return dict(version=director.frame_review.VERSION,sha256=video["sha256"],frames=60,checked=60,
                        flagged=[28] if len(inspected)==1 else [],evidence="Frame 28: key vanishes",
                        correction="Keep the key connected to the hand.")
        self.engine.review_all_frames = scan
        film = self.run_job(seconds=18)
        self.assertIn("film",film)
        self.assertEqual(inspected[0],inspected[1])
        self.assertIn("Keep the key connected",self.engine.video_calls[1]["shot"]["motion_prompt"])
        videos = [r for r in film["reviews"] if r["stage"]=="video"]
        self.assertEqual(videos[0]["decision"],"repair")
        self.assertTrue(all(r["frame_review"]["checked"]==60 for r in videos))

    def test_full_draft_retry_and_customer_review(self):
        self.engine.review_decisions.extend(["fail","pass","action","pass"])
        film = self.run_job(seconds=18)
        self.assertIn("film",film)
        self.assertEqual(len(self.engine.video_calls),5)
        self.assertNotEqual(self.engine.video_calls[0]["shot"]["seed"],self.engine.video_calls[1]["shot"]["seed"])
        self.assertIn("fix sleeve",self.engine.video_calls[1]["shot"]["motion_prompt"])
        self.assertFalse(self.project()["shots"])
        self.assertFalse(self.project()["export"])
        with self.assertRaises(ValueError):
            director.sign_off(self.studio,self.project(),{"target":film["job"]})
        director.sign_off(self.studio,self.project(),{"target":film["job"],"reviewed":True})
        self.assertEqual(self.project()["director"]["sign_off"]["sha256"],film["film"]["sha256"])

    def test_cast_error_rebuilds_image_before_retrying_video(self):
        self.engine.review_decisions.extend(["pass","cast","pass","pass"])
        with patch.object(self.engine,"image",wraps=self.engine.image) as render:
            film = self.run_job(seconds=18)
        self.assertIn("film",film)
        self.assertEqual([r["stage"] for r in film["reviews"][:4]],["image","video","image","video"])
        first,second = render.call_args_list[:2]
        self.assertNotEqual(first.args[0]["id"],second.args[0]["id"])
        self.assertIn("unoccupied",second.args[1])
        self.assertEqual(self.engine.video_calls[0]["audio"],self.engine.video_calls[1]["audio"])
        self.assertIn("Correction from preceding review",self.engine.video_calls[1]["shot"]["motion_prompt"])

    def test_empty_camera_retry_keeps_still_and_changes_motion(self):
        shot = shot_plan(False)["shots"][0]
        for k in ("incoming","outgoing"):
            shot[k].update(cast=[],outfits={},positions={},held_props={})
        shot.update(asset_ids=["tower"],image_prompt="第一人称，灯在右，巷中无人。",
                    motion_prompt="第一人称，向内走两步，呼吸带来轻微起伏。视线停在墙脚的反光。")
        self.store.update(self.pid,2,lambda p:p.update(shots=self.studio.initialize_shots([shot])))
        self.engine.review_decisions.extend(["pass","cast","cast","pass"])
        film=self.run_job()
        self.assertIn("film",film)
        self.assertEqual([r["stage"] for r in film["reviews"]],["image","video","video","video"])
        shots=[call["shot"] for call in self.engine.video_calls]
        self.assertEqual(len({s["motion_prompt"] for s in shots}),3)
        self.assertEqual(len({s["keyframe"]["sha256"] for s in shots}),1)
        self.assertGreater(shots[2]["empty_end_guide"],shots[1]["empty_end_guide"])
        self.assertTrue(shots[1]["push_in"])
        for s in shots:
            self.assertNotRegex(s["motion_prompt"],"observer|walking|person|people|走两步|呼吸|第一人称")
            self.assertIn("墙脚的反光",s["motion_prompt"])

    def test_sequential_cut_stops_on_disputed_pair_before_third_render(self):
        shots=self.studio.initialize_shots(shot_plan(False)["shots"])
        shots[-1]["relation"]="new_scene"
        self.store.update(self.pid,2,lambda p:p.update(shots=shots))
        self.engine.review_cut=True
        with patch.object(director.edit_continuity,"review",side_effect=[
            dict(decision="uncertain",connection="Unclear angle",correction=""),
            dict(decision="repair_entry",connection="Axis changed",correction="Reverse angle")
        ]) as review:
            blocked=self.run_job(sequence_size=2)
            self.assertEqual(review.call_count,2)
            self.assertTrue(review.call_args.kwargs["second_look"])
        self.assertEqual(blocked["issue"]["id"],"shot_1")
        self.assertTrue(blocked["edits"]["shot_1"]["held"])
        self.assertEqual([c["shot"]["id"] for c in self.engine.video_calls],["shot_1","shot_2"])
        with patch.object(director.edit_continuity,"review") as review:
            same=self.run_job(resume=blocked["job"])
            review.assert_not_called()
        self.assertEqual(same["issue"]["id"],"shot_1")
        self.assertEqual(len(self.engine.video_calls),2)

    def test_failed_scene_waits_while_independent_scene_runs_then_recovers(self):
        shots=self.studio.initialize_shots(shot_plan(False)["shots"])
        shots[-1]["relation"]="new_scene"
        self.store.update(self.pid,2,lambda p:p.update(shots=shots))
        self.engine.review_decisions.extend(["pass","action","action","action","pass","pass","pass"])
        film=self.run_job(sequence_size=0)
        self.assertEqual([c["shot"]["id"] for c in self.engine.video_calls],
                         ["shot_1","shot_1","shot_1","shot_3","shot_1","shot_2"])
        self.assertTrue(self.engine.video_calls[-1]["previous"])
        self.assertEqual([r["id"] for r in film["timeline"]],["shot_1","shot_2","shot_3"])

    def test_exhausted_repair_cannot_be_exported_or_retried_forever(self):
        self.engine.auto_recovery=True
        shots=self.studio.initialize_shots(shot_plan(False)["shots"])
        self.store.update(self.pid,2,lambda p:p.update(shots=shots))
        self.engine.review_decisions.extend(["pass"]+["action"]*5)
        issue=self.run_job()
        self.assertEqual(len(self.engine.video_calls),5)
        self.assertNotIn("film",issue)
        self.assertEqual(issue["issue"]["id"],"shot_1")
        self.assertIn("film",self.run_job(resume=issue["job"]))

    def test_retake_uses_new_render_after_active_step_without_retiming(self):
        shots = self.studio.initialize_shots(shot_plan(False)["shots"][:2])
        for shot in shots:
            shot["relation"]="new_scene"
        self.store.update(self.pid,2,lambda p:p.update(shots=shots))
        job = self.studio.command(self.pid,dict(action="direct",revision=3))["job"]
        path = self.engine.directory(job)/"cut.json"
        for _ in range(20):
            self.studio.tick()
            state = json.loads(path.read_text(encoding="utf-8"))
            if state["takes"].get("shot_2",{}).get("image_pass"):
                break
        first = state["takes"]["shot_1"]
        director.retake_independent(state,"shot_1",first["video"]["sha256"],"restage","look down","wrong pose")
        director.atomic_write_json(path,state)
        for _ in range(20):
            Studio(self.store,self.engine).tick()
            if self.store.job(job["id"])["status"]=="completed":
                break
        self.assertIn("film",self.store.job(job["id"])["result"])
        shots = [call["shot"] for call in self.engine.video_calls]
        self.assertEqual([s["id"] for s in shots],["shot_1","shot_2","shot_1"])
        self.assertNotEqual(shots[0]["seed"],shots[-1]["seed"])
        self.assertEqual(shots[0]["audio"],shots[-1]["audio"])
        self.assertIn("look down",shots[-1]["motion_prompt"])
        screen = director.screening(path.parent,job)
        self.assertEqual([(c["attempt"],c["decision"]) for c in screen["clips"] if c["id"]=="shot_1"],
                         [(1,"repair"),(2,"pass")])

    def test_reopen_interrupted_cut_without_spending_an_attempt(self):
        shots = self.studio.initialize_shots(shot_plan(False)["shots"])
        self.store.update(self.pid,2,lambda p:p.update(shots=shots))
        self.engine.review_decisions.extend(["pass","action","action","pass"])
        job = self.studio.command(self.pid,dict(action="direct",revision=3))["job"]
        for _ in range(20):
            self.studio.tick()
            screen = self.studio.status(self.pid)["project"]["screening"]
            if len(screen["clips"])==2 and screen["clips"][-1]["decision"]=="repair":
                break
        self.assertEqual([c["attempt"] for c in screen["clips"]],[1,2])
        self.assertTrue(all(Path(c["path"]).exists() for c in screen["clips"]))
        self.store.finish(job["id"],"uncertain",error="interrupted")
        reopened = Studio(Store(self.store.root), self.engine)
        restart = dict(action="resume_director",target=job["id"],revision=3)
        self.assertEqual(reopened.command(self.pid,restart)["job"]["id"],job["id"])
        with self.assertRaises(ValueError):
            reopened.command(self.pid,restart)
        reopened.tick()
        screen = reopened.status(self.pid)["project"]["screening"]
        self.assertEqual(screen["clips"][-1]["attempt"],3)
        self.assertEqual(screen["clips"][-1]["decision"],"pending")
        reopened.tick()
        self.assertEqual(reopened.status(self.pid)["project"]["screening"]["passed"],1)
        self.assertEqual(len(self.engine.video_calls),3)

    def test_missing_director_prompt_replays_once_and_caches_output(self):
        client = Client()
        client.director_run = True
        directory = self.store.root / "render"
        graph = {"1":{"class_type":"SaveImage"}}
        queue = {"queue_pending":[],"queue_running":[]}
        history, posts = {}, []
        def request(path,data=None):
            if path=="/prompt":
                posts.append(data)
                return {"prompt_id":"take"}
            return queue if path=="/queue" else history
        client.request=request
        def poll():
            return client.graph("take",graph,directory)
        with self.assertRaises(Pending):
            poll()
        queue["queue_running"]=[[1,"take"]]
        with self.assertRaises(Pending):
            poll()
        queue["queue_running"]=[]
        with patch("studio.comfy.time.time",return_value=10), self.assertRaises(Pending):
            poll()
        self.assertEqual(len(posts),1)
        with patch("studio.comfy.time.time",return_value=30), self.assertRaises(Pending):
            poll()
        self.assertEqual(posts,[posts[0],posts[0]])
        with self.assertRaises(Uncertain):
            poll()
        history["take"]={"status":{"completed":True},"outputs":{"saved":1}}
        self.assertEqual(poll(),{"saved":1})
        history.clear()
        self.assertEqual(poll(),{"saved":1})
        self.assertEqual(len(posts),2)

    def test_held_preview_survives_feedback_and_explicit_redraw_is_distinct(self):
        project=self.project()
        shots=self.studio.initialize_shots(shot_plan(False)["shots"])
        project["shots"]=shots
        key=shots[0]["id"]
        job_id="held"
        issue=dict(id=key,family="image",replacement=self.ref)
        project["director"]=dict(basis=director.basis(project),job=job_id,brief="",issue=issue)
        old=dict(image=dict(sha256="old"),notes="Saved direction",hold=dict(family="image"))
        state=dict(blocked=key,takes={key:old},shots=shots,models={},rows=[],
                   reviews=[dict(id=key,stage="image",attempt=n,decision="repair",sha256="old") for n in (20,18)])
        folder=self.engine.directory(dict(id=job_id,project_id=self.pid))
        (folder/"cut.json").write_text(json.dumps(state),encoding="utf8")
        for options in (dict(notes="Use the saved pose"),dict(notes=""),dict(new_opening=True),dict(model="alt")):
            with patch.object(self.store,"enqueue",side_effect=lambda pid,kind,payload:payload), \
                    patch.object(director,"select_model",return_value=dict(unet_name="alt")):
                payload=director.queue(self.studio,project,dict(resume=job_id,**options))
            with patch.object(director,"matching_references",return_value=True):
                resumed=director.start(self.engine,dict(id="next",project_id=self.pid,payload=payload),project)
            take=resumed["takes"][key]
            self.assertEqual(take["take_offset"],20)
            self.assertFalse(take.get("image_pass"))
            self.assertNotIn("hold",take)
            if "notes" in options:
                self.assertEqual(take["image"],self.ref)
                self.assertEqual(director.review_direction(resumed,0)["shot_direction"],options["notes"] or old["notes"])
            else:
                self.assertNotIn("image",take)
                self.assertTrue(take["fresh"])
        self.assertEqual(json.loads((folder/"cut.json").read_text())["takes"][key],old)

    def test_existing_plan_retry_model_and_retake_chain(self):
        shots = self.studio.initialize_shots(shot_plan(False)["shots"])
        self.store.update(self.pid,2,lambda p:p.update(shots=shots))
        self.engine.review_decisions.extend(["pass","action","action","action"])
        issue = self.run_job()
        self.assertEqual(issue["issue"]["family"],"video")
        self.engine.config = {"video":{}}
        with patch.object(director,"models",return_value={"video":{"alt":{"diffusion_model_name":"alt"}}}):
            cut = self.run_job(resume=issue["job"],model="alt")
        self.assertEqual(len(cut["timeline"]),3)
        self.assertTrue(self.engine.video_calls[-2]["previous"])
        self.assertEqual(self.engine.config["video"],{})
        count = len(self.engine.video_calls)
        self.run_job(resume=cut["job"],retake="shot_1",notes="More rain")
        self.assertEqual(len(self.engine.video_calls),count+2)

    def test_character_local_and_handoff(self):
        self.store.update(self.pid,2,lambda p:p["assets"]["lin"].update(approved=None))
        self.engine.review_decisions.extend(["fail"]*3)
        local = self.run_job("asset_image",target="lin",assisted=True)
        self.assertNotIn("prompt",local["handoff"])
        self.engine.review_decisions.extend(["pass","fail","fail","fail"])
        help = self.run_job("asset_image",target="lin",assisted=True,local_only=False)
        self.assertIn("three quarter",help["handoff"]["prompt"])
        self.assertEqual(len(help["views"]),1)
        finished = self.run_job("asset_image",target="lin",assisted=True,replacement_path=self.ref["path"])
        self.assertEqual(len(finished["views"]),5)
        self.assertEqual(finished["views"][1]["sha256"],self.ref["sha256"])

    def test_timing(self):
        for seconds in [6,60,790,960]:
            slots = storyline.timeline({"director_seconds":seconds,"mode":"silent"})
            self.assertAlmostEqual(sum(s["duration"] for s in slots),seconds)
            self.assertTrue(all(1<=s["duration"]<=8 for s in slots))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_full_cut_real_media(self):
        engine = self.engine
        engine.ffmpeg, engine.ffprobe = "ffmpeg", "ffprobe"
        engine.export = LiveEngine.export.__get__(engine)
        def fixture(job,shot,keyframe,audio,previous=""):
            output = engine.directory(job)/"clip.mp4"
            media.run(["ffmpeg","-v","error","-f","lavfi","-i","testsrc2=s=96x64:r=24",
                       "-i",audio,"-t",str(shot["duration"]),"-c:v","libx264","-c:a","aac",str(output)])
            frames = media.extract_review_frames(str(output),output.parent/"review","ffmpeg",shot["duration"])
            return {"path":str(output),"review_frames":frames}
        engine.video = fixture
        cut = self.run_job(seconds=12)
        self.assertAlmostEqual(float(media.probe(cut["film"]["path"])["format"]["duration"]),12,delta=.15)
        self.assertEqual(len(media.extract_review_frames(cut["film"]["path"], self.store.root/"detail", "ffmpeg", 12, detailed=True)),5)
