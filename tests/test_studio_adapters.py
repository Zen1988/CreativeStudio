"""HTTP reconciliation, real media handling, and live adapter wiring with a fake GPU server."""

import array
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from urllib.parse import urlparse
import urllib.error
import urllib.request
import uuid

from PIL import Image

from studio import media
from studio.comfy import Client, Pending, Uncertain
from studio.engine import LiveEngine, bind
from studio.server import make_handler
from studio.service import Studio
from studio.store import Store


class FakeComfy:
    def __init__(self, image: bytes, video: bytes):
        self.submissions, self.history, self.requests = {}, {}, []
        self.drop_response = False
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, value):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(value).encode())

            def do_GET(self):
                path = urlparse(self.path).path
                if path == "/queue":
                    return self.reply({"queue_running": [], "queue_pending": []})
                if path.startswith("/history/"):
                    job_id = path.rsplit("/", 1)[-1]
                    return self.reply({job_id: parent.history[job_id]} if job_id in parent.history else {})
                if path == "/view":
                    data = video if "raw.mp4" in self.path else image
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                parent.requests.append((self.path, body))
                if self.path == "/free":
                    self.send_response(200)
                    self.end_headers()
                    return
                if self.path == "/prompt":
                    job_id = body["prompt_id"]
                    parent.submissions[job_id] = parent.submissions.get(job_id, 0) + 1
                    is_video = any(node["class_type"] == "VHS_VideoCombine" for node in body["prompt"].values())
                    outputs = {"save": {"gifs" if is_video else "images": [{"filename": "raw.mp4" if is_video else "test.png", "subfolder": "", "type": "output"}]}}
                    parent.history[job_id] = {"status": {"completed": True, "status_str": "success"}, "outputs": outputs}
                    if parent.drop_response:
                        self.close_connection = True
                        return
                    return self.reply({"prompt_id": job_id})
                self.reply({"ok": True})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        output = io.BytesIO()
        Image.new("RGB", (64, 48), "red").save(output, format="PNG")
        self.backend = FakeComfy(output.getvalue(), b"not-used")
        self.addCleanup(self.backend.close)

    def test_empty_memory_release_response_is_success(self):
        client = Client(self.backend.url)
        self.assertEqual(client.request("/free", {"unload_models": True}), {})
        self.assertTrue(client.idle())

    def test_lost_submission_response_reconciles_without_resubmitting(self):
        client = Client(self.backend.url)
        self.backend.drop_response = True
        job_id = str(uuid.uuid4())
        graph = {"1": {"class_type": "TestImage", "inputs": {}}}
        with self.assertRaises(Uncertain):
            client.graph(job_id, graph, self.root)
        self.assertIn("save", client.graph(job_id, graph, self.root))
        self.assertEqual(self.backend.submissions[job_id], 1)

    def test_untraceable_submission_is_not_silently_requeued(self):
        client = Client(self.backend.url)
        (self.root / "submission.json").write_text("{}")
        with self.assertRaises(Uncertain):
            client.graph(str(uuid.uuid4()), {}, self.root)
        self.assertEqual(self.backend.submissions, {})

    def test_reference_images_reach_the_live_image_adapter(self):
        path = self.root / "reference.png"
        Image.new("RGB", (16, 16), "blue").save(path)
        ref = media.import_file(self.root / "managed", str(path), "image")
        engine = LiveEngine(self.root, {**json.loads(Path("studio/config.example.json").read_text()), "comfy_url": self.backend.url})
        job = {"id": str(uuid.uuid4()), "project_id": "test"}
        with self.assertRaises(Pending):
            engine.image(job, "Preserve the person", [ref])
        result = engine.image(job, "Preserve the person", [ref])
        self.assertTrue(Path(result["path"]).is_file())
        graph = next(body["prompt"] for path, body in self.backend.requests if path == "/prompt")
        self.assertEqual(graph["ref_0"]["inputs"]["image"], ref["path"])
        self.assertEqual(graph["positive_0"]["inputs"]["latent"], ["latent_0",0])
        self.assertFalse(any("workflow_runner" in path for path, _ in self.backend.requests))
    def test_voice_profile_change_and_missing_generation_profiles_do_not_fallback(self):
        profile = self.root / "voice.json"
        profile.write_text('{"1":{"class_type":"Speech","inputs":{"text":"${text}"}}}')
        engine = LiveEngine(self.root, {"comfy_url": self.backend.url, "profiles": {"speech_reference": str(profile)}})
        voice = {"engine": "comfy_reference", "adapter_fingerprint": engine.voice_fingerprint({"engine": "comfy_reference"})}
        profile.write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, "voice engine/workflow changed"):
            engine.voice_line({"id": str(uuid.uuid4()), "project_id": "test"}, "Hello", voice, 0)
        with self.assertRaisesRegex(ValueError, "No music workflow"):
            engine.profile({"id": str(uuid.uuid4()), "project_id": "test"}, "music", {}, (".wav",))
        with self.assertRaisesRegex(ValueError, "requires input"):
            bind({"text": "${missing}"}, {})

    def test_local_voice_weight_fingerprint_changes_when_weights_change(self):
        directory = self.root / "speech_model"
        directory.mkdir()
        weights = directory / "model.safetensors"
        weights.write_bytes(b"test-only-weights-not-a-real-model")
        engine = LiveEngine(self.root, {"comfy_url": self.backend.url, "voxcpm_model": str(directory)})
        voice = {"engine": "local_voxcpm"}
        first = engine.voice_fingerprint(voice)
        weights.write_bytes(b"different-test-only-weight-data")
        self.assertNotEqual(first, engine.voice_fingerprint(voice))

    def test_rhythm_measurement_exposes_an_estimate_and_preserves_duration(self):
        rate = 24000
        samples = array.array("h", [0] * rate * 8)
        for index in range(0, len(samples), rate // 2):
            for offset in range(300):
                samples[index+offset] = round(18000 * math.sin(offset * 0.2))
        path = self.root / "pulse.wav"
        media.write_wav(str(path), samples.tobytes())
        result = media.music_analysis(str(path))
        self.assertEqual(result["duration"], 8)
        self.assertAlmostEqual(result["bpm_estimate"], 120, delta=5)
        self.assertGreater(len(result["beat_times"]), 10)
        self.assertIn("estimate", result["confidence"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/ffprobe not available")
    def test_real_media_audio_and_multiframe_context_graph(self):
        fixture = self.root / "fixture.mp4"
        media.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=96x64:r=24:d=3",
                   "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(fixture)])
        self.backend.close()
        # The original registered cleanup is safe to call again.
        delivery = self.root / "fullhd.mp4"
        media.run(["ffmpeg","-v","error","-i",str(fixture),"-vf","scale=1920:1080,setsar=1","-c:a","copy",str(delivery)])
        self.backend = FakeComfy(b"unused", delivery.read_bytes())
        self.addCleanup(self.backend.close)
        engine = LiveEngine(self.root, {**json.loads(Path("studio/config.example.json").read_text()), "comfy_url": self.backend.url})
        image = self.root / "start.png"
        Image.new("RGB", (96, 64), "red").save(image)
        ref = media.import_file(self.root / "managed", str(image), "image")
        speech = self.root / "speech.wav"
        media.silence(str(speech), 2)
        job = {"id": str(uuid.uuid4()), "project_id": "test"}
        shot = {"relation": "continue", "duration": 2, "motion_prompt": "Continue walking"}
        with self.assertRaises(Pending):
            engine.video(job, shot, ref, str(speech), str(fixture))
        result = engine.video(job, shot, ref, str(speech), str(fixture))
        self.assertEqual(result["context_frames"], 9)
        self.assertEqual(len(result["review_frames"]), 3)
        self.assertAlmostEqual(result["duration"], 2, delta=0.1)
        graph = json.loads(Path(result["graph_path"]).read_text())
        self.assertEqual(graph["image_1"]["inputs"]["image"], ["context", 0])
        self.assertEqual(graph["context"]["inputs"]["video"], str(fixture))
        self.assertEqual(graph["delivery"]["inputs"]["width"],1920)
        combined=engine.export(dict(job,id=str(uuid.uuid4()),payload=dict(options=dict(studio_credit=False))),
                               [str(fixture),result["path"]])
        stream=next(s for s in media.probe(combined["path"],engine.ffprobe)["streams"] if s["codec_type"]=="video")
        self.assertEqual((stream["width"],stream["height"],int(stream["nb_frames"])),(1920,1080,120))


class HttpBoundaryTests(unittest.TestCase):
    def test_media_supports_browser_seek_ranges(self):
        from urllib.parse import urlencode
        with tempfile.TemporaryDirectory() as root:
            studio = Studio(Store(root), None)
            project = studio.create({'title': 'Seek test', 'story': 'A song.', 'mode': 'silent'})
            path = studio.project_root(project['id'])/'song.wav'
            path.parent.mkdir(parents=True, exist_ok=True)
            data = bytes(range(256))*20
            path.write_bytes(data)
            server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(studio, 'test-token'))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f'http://127.0.0.1:{server.server_port}/api/media?'+urlencode({'project':project['id'],'path':str(path),'token':'test-token'})
            try:
                for requested, start, end in [('bytes=100-199',100,199),('bytes=4000-',4000,len(data)-1),('bytes=-20',len(data)-20,len(data)-1)]:
                    with urllib.request.urlopen(urllib.request.Request(url,headers={'Range':requested})) as response:
                        self.assertEqual(response.status,206)
                        self.assertEqual(response.headers['Content-Range'],f'bytes {start}-{end}/{len(data)}')
                        self.assertEqual(response.read(),data[start:end+1])
                with urllib.request.urlopen(url) as response:
                    self.assertEqual(response.headers['Accept-Ranges'],'bytes')
                    self.assertEqual(response.read(),data)
                with self.assertRaises(urllib.error.HTTPError) as invalid:
                    urllib.request.urlopen(urllib.request.Request(url,headers={'Range':'bytes=99999-'}))
                self.assertEqual(invalid.exception.code,416)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_api_requires_token_and_media_cannot_escape_project(self):
        with tempfile.TemporaryDirectory() as root:
            studio = Studio(Store(root), None)
            project = studio.create({"title": "HTTP test", "story": "A lighthouse.", "mode": "silent"})
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(studio, "test-token"))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                with self.assertRaises(urllib.error.HTTPError) as denied:
                    urllib.request.urlopen(url + "/api/projects")
                self.assertEqual(denied.exception.code, 403)
                request = urllib.request.Request(url + "/api/projects", headers={"X-Studio-Token": "test-token"})
                with urllib.request.urlopen(request) as response:
                    self.assertEqual(len(json.load(response)), 1)
                request = urllib.request.Request(url + "/", headers={"Host": "attacker.invalid"})
                with self.assertRaises(urllib.error.HTTPError) as denied:
                    urllib.request.urlopen(request)
                self.assertEqual(denied.exception.code, 403)
                from urllib.parse import urlencode
                query = urlencode({"project": project["id"], "path": str(Path(root) / "studio.sqlite3"), "token": "test-token"})
                with self.assertRaises(urllib.error.HTTPError) as denied:
                    urllib.request.urlopen(url + "/api/media?" + query)
                self.assertEqual(denied.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == "__main__":
    unittest.main()
