import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from studio import director, media, storyline
from studio.engine import LiveEngine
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
        return {"checks":dict.fromkeys(job["checks"],result), "evidence":"red sleeve", "correction":"fix sleeve"}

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

    def test_full_draft_retry_and_customer_review(self):
        self.engine.review_decisions.extend(["fail","pass","fail","pass"])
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

    def test_reopen_interrupted_cut_without_spending_an_attempt(self):
        shots = self.studio.initialize_shots(shot_plan(False)["shots"])
        self.store.update(self.pid,2,lambda p:p.update(shots=shots))
        self.engine.review_decisions.extend(["pass","fail","fail","pass"])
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

    def test_existing_plan_retry_model_and_retake_chain(self):
        shots = self.studio.initialize_shots(shot_plan(False)["shots"])
        self.store.update(self.pid,2,lambda p:p.update(shots=shots))
        self.engine.review_decisions.extend(["pass","fail","fail","fail"])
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
