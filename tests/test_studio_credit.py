import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from studio import media, typography
from studio.engine import LiveEngine


class StudioCreditTests(unittest.TestCase):
    def test_language_of_work_precedes_production_notes(self):
        project=dict(mode="music",story="中文说明",music=dict(lyrics="The river flows"))
        self.assertEqual(typography.credit_language(project),"en")
        project["music"]["alignment"]={"language":"en-US"}
        project["music"]["lyrics"]="歌词"
        self.assertEqual(typography.credit_language(project),"en")
        self.assertEqual(typography.credit_language(project,"zh_TW"),"zh-hant")
        self.assertEqual(typography.credit_language(dict(mode="dialogue",story="中文",
                         shots=[dict(dialogue=[dict(text="Look here.")])])),"en")
        for story,lang in [("我看见你","zh"),("這裡","zh-hant"),("こんにちは","ja"),
                           ("한국어","ko"),("","en")]:
            self.assertEqual(typography.credit_language(dict(story=story)),lang)

    def test_authored_credit_and_timing(self):
        titles=[dict(text="The End",start=8,end=10)]
        credit=typography.studio_credit(10,titles)
        self.assertEqual((credit["start"],credit["end"]),(5,8))
        self.assertEqual(credit["text"],"Made with Creative Studio\nSoftware by Zen CHAN")
        self.assertTrue(typography.studio_credit(10,[dict(text=credit["text"],start=11,end=15)]))
        for lang,text in typography.STUDIO_CREDITS.items():
            self.assertEqual(typography.studio_credit(10,[],language=lang)["text"],text)
            self.assertIsNone(typography.studio_credit(10,[dict(text=text,start=1,end=4)]))
        self.assertTrue(typography.studio_credit(10,[dict(text="Story by Zen Chan",start=1,end=4)]))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),"Requires FFmpeg")
    def test_export_both_audio_routes_and_visible_credit(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            engine=SimpleNamespace(directory=lambda job: folder,ffmpeg="ffmpeg",ffprobe="ffprobe",config={})
            clip=str(folder/"input.mp4")
            subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=black:s=640x360:r=24:d=5",
                            "-f","lavfi","-i","anullsrc=d=5","-c:v","libx264","-c:a","aac",clip],check=True)
            for sound in ("",clip):
                job={"film_seconds":5,"payload":{"options":{"studio_credit":False},"snapshot":{"story":"An English film."}}}
                result=LiveEngine.export(engine,job,[clip],sound)
                self.assertEqual(result["studio_credit"]["language"],"en")
                path=result["path"]
                tracks=media.probe(path,"ffprobe")["streams"]
                self.assertEqual([s["codec_type"] for s in tracks],["video","audio"])
                self.assertEqual(int(tracks[0]["nb_frames"]),120)
                for s in tracks:
                    self.assertAlmostEqual(float(s["duration"]),5,delta=.06)
                for moment,visible in (("0.2",False),("3",True),("4.8",False)):
                    frame=subprocess.check_output(["ffmpeg","-v","error","-ss",moment,"-i",path,
                        "-vf","crop=240:80:400:280","-frames:v","1","-pix_fmt","gray","-f","rawvideo","-"])
                    self.assertEqual(max(frame)>100,visible)
