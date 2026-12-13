"""Real Word package structure, RTF Unicode and picture routing into a director cut."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import Request, urlopen
from studio.server import make_handler
from PIL import Image

from studio import bible, media, storyline
from studio.service import Studio
from studio.store import Store
from tests.test_studio_director import FilmEngine


def picture(color):
    output = io.BytesIO()
    Image.new("RGB",(20,18),color).save(output,"PNG")
    return output.getvalue()


def package():
    stream = io.BytesIO()
    with ZipFile(stream,"w") as archive:
        parts, links = [], []
        for value in ["[Film]","Title: 饕餮","Seconds: 12","Story: Lin arrives.","Mood: Rain",
                      "Shooting direction: Wide","[Character: Lin]","Age: 38","Height: 125 cm","Build: short adult",1,"[Location: Gate]",2,
                      "[Scene: Arrival]","Shot: 1","Location: Gate","Cast: Lin","Motion: Turn left",3,
                      "[Scene: Gate]","Shot: 2","Location: Gate","Cast: Lin","Use: reference",4]:
            if isinstance(value,int):
                links.append(f'<Relationship Id="r{value}" Type="type/image" Target="media/{value}.png"/>')
                archive.writestr(f"word/media/{value}.png",picture((value*50,5,10)))
                item = f'<a:blip r:embed="r{value}"/>'
            else:
                item = f'<w:t>{value}</w:t>'
            parts.append("<w:p><w:r>"+item+"</w:r></w:p>")
        archive.writestr("word/_rels/document.xml.rels","<Relationships>"+"".join(links)+"</Relationships>")
        archive.writestr("word/document.xml",'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
                         'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                         'xmlns:a="drawing">'+"".join(parts)+"</w:document>")
    return stream.getvalue()


class ReferenceEngine(FilmEngine):
    def describe_reference(self,job,name,kind,images):
        media.verify(images[0])
        return name+" in the rain"

    def text(self,job,instruction):
        result = super().text(job,instruction)
        result["text"] = result["text"].replace('"lin"','"asset_001"').replace('"tower"','"asset_002"')
        return result

    def image(self,job,instruction,references,seed=42):
        self.guides.append([r["role"] for r in references])
        return super().image(job,instruction,references,seed)

    def video(self,job,shot,keyframe,audio,previous=""):
        self.starts.append(keyframe["sha256"])
        return super().video(job,shot,keyframe,audio,previous)


class BibleTests(unittest.TestCase):
    def test_upload_and_create_over_http(self):
        with tempfile.TemporaryDirectory() as root:
            studio = Studio(Store(root),ReferenceEngine(root))
            with ThreadingHTTPServer(("127.0.0.1",0),make_handler(studio,"test")) as server:
                thread = Thread(target=server.serve_forever,daemon=True)
                thread.start()
                def post(endpoint, raw, size=0):
                    request = Request(f"http://127.0.0.1:{server.server_port}/api/"+endpoint,data=raw,
                                      headers={"X-Studio-Token":"test","X-Metadata-Length":str(size)})
                    with urlopen(request,timeout=5) as response:
                        return json.load(response)
                try:
                    doc = package()
                    preview = post("bible-preview",doc)
                    self.assertEqual(preview["title"],"饕餮")
                    self.assertEqual(studio.store.list(),[])
                    header = json.dumps({"title":"饕餮","mode":"silent","story":"Arrival","publish_references":True},
                                        ensure_ascii=False).encode()
                    result = post("create-bible",header+doc,len(header))
                    self.assertTrue(result["project"]["assets"]["asset_001"]["approved"])
                    self.assertEqual(post("create",header)["project"]["assets"],{})
                finally:
                    server.shutdown()
                    thread.join()

    def test_word_to_director(self):
        with tempfile.TemporaryDirectory() as root:
            engine = ReferenceEngine(root)
            engine.guides,engine.starts = [],[]
            studio = Studio(Store(root),engine)
            doc = bible.parse(package())
            body=doc["assets"]["asset_001"]["design_spec"]["body"]
            self.assertIn("125 cm",body)
            self.assertIn("short adult",body)
            self.assertEqual(doc["title"],"饕餮")
            self.assertIn("Wide",doc["style"])
            project = studio.create({**doc,"publish_references":True},doc)
            self.assertEqual(len(storyline.timeline(project)),3)
            identifier = project["id"]
            job = studio.command(identifier,{"revision":1,"action":"direct"})["job"]
            for _ in range(60):
                studio.tick()
                result = studio.store.job(job["id"])
                if result["status"]!="running":
                    break
            self.assertEqual(result["status"],"completed",result["error"])
            self.assertIn("film",result["result"])
            self.assertEqual(len(result["result"]["observations"]),4)
            self.assertEqual(engine.starts[0],project["bible"]["scenes"]["1"]["image"]["sha256"])
            self.assertIn("Turn left",engine.video_calls[0]["shot"]["motion_prompt"])
            self.assertIn("identity_photo",engine.guides[0])
            self.assertIn("scene",engine.guides[0])
            self.assertNotIn("scene",engine.guides[1])
            self.assertNotIn("in the rain",studio.store.get(identifier)["assets"]["asset_001"]["approved"]["description"])

    def test_rtf_and_preview(self):
        title = "".join("\\u"+str(ord(c)-65536)+"?" for c in "饕餮")
        data = (r"{\rtf1\ansi [Film]\par Title: "+title+r"\par Story: Rain\par [Shadow: Wolf]\par "
                r"{\*\shppict{\pict\pngblip "+picture("black").hex()+r"}}\par [Title: "+title+r"]\par End: 3}").encode()
        result = bible.preview(bible.parse(data))
        self.assertEqual(result["titles"][0]["text"],"饕餮")
        self.assertEqual(result["assets"]["asset_001"]["form"],"shadow")
        self.assertTrue(result["assets"]["asset_001"]["images"][0].startswith("data:image/png"))

    def test_template_and_invalid_input(self):
        doc = bible.parse((Path(__file__).resolve().parents[1]/"studio/web/film-bible.docx").read_bytes())
        self.assertEqual(doc["titles"][0]["text"],"饕餮")
        self.assertEqual(doc["scenes"]["1"]["use"],"start")
        with self.assertRaises(ValueError):
            bible.parse(b"PKinvalid")
        with self.assertRaises(ValueError):
            bible.parse(br"{\rtf1 [Film]\par Title: Test\par Story: Test\par [Scene: Test]\par Shot: 0}")
