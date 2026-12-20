import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from studio import black_hold, edit_continuity, media


def shot(opening, action, relation="new_scene"):
    return dict(id=action, relation=relation, duration=1, image_prompt=opening,
                motion_prompt=opening+" "+action, incoming={"cast":[]}, outgoing={"cast":[]})


class HoldTests(unittest.TestCase):
    def test_credit_span_after_extinction(self):
        a = shot("黑场边缘一缕火屑，中央全黑。","火屑逐点熄灭，")
        b = shot(a["image_prompt"],"Continue from the previous ending. Keep the current pose and expression until the next action. 留白给署名， 入拍切晨光。","continue")
        state = dict(shots=[a,b],titles=[dict(start=.75,end=1.5),dict(start=1.5,end=2)])
        self.assertFalse(black_hold.requested(state,0))
        self.assertTrue(black_hold.requested(state,1))
        state["titles"][1]["start"] = 1.8
        self.assertFalse(black_hold.requested(state,1))
        state["titles"][1]["start"] = 1.5
        a["motion_prompt"] = "火焰逐渐变亮"
        self.assertFalse(black_hold.requested(state,1))

    def test_ordinary_dark_shot_and_final_cut_are_protected(self):
        for opening,action,wanted in (("Dark sky","Hold on black",True),("黑场","保持全黑",True),
                                     ("镜子中倒影","在最后吸气处骤切全黑",False),
                                     ("Rain","Fade to black",False),("Black alley","Hold for credits",False),
                                     ("全黑","闪过一道白光",False),("Black","Hold on black then reveal a face",False)):
            state = dict(shots=[shot(opening,action)])
            self.assertEqual(black_hold.requested(state,0),wanted,action)
            state["shots"][0]["incoming"]["cast"]=["actor"]
            self.assertFalse(black_hold.requested(state,0))

    def test_one_contaminated_frame_or_missing_data_blocks_pass(self):
        def record(y=16,sat=0):
            return f"frame:0\nlavfi.signalstats.YMAX={y}\nlavfi.signalstats.YAVG=16\nlavfi.signalstats.SATMAX={sat}\n"
        for bad in (record(50),record(sat=25)):
            with patch.object(media,"run",return_value=record()*9+bad+record()*14):
                self.assertEqual(black_hold.measure("ffmpeg","film",24)["first_bad"],10)
                with self.assertRaises(ValueError):
                    black_hold.measure("ffmpeg","film",25)
        with patch.object(media,"run",return_value="frame:0\n"):
            with self.assertRaises(ValueError):
                black_hold.measure("ffmpeg","film",1)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),"requires FFmpeg")
    def test_plate_audio_frames_history_and_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            engine=SimpleNamespace(ffmpeg="ffmpeg",ffprobe="ffprobe",directory=lambda _:root)
            studio=SimpleNamespace(engine=engine,project_root=lambda _:root,
                _managed=lambda pid,out,kind:{**out,**media.import_file(root,out["path"],kind)})
            audio=root/"tone.wav"
            media.run(["ffmpeg","-v","error","-f","lavfi","-i","sine=frequency=300:duration=1",str(audio)])
            src=media.import_file(root,audio,"audio")
            a,b=shot("sky","Fade out"),shot("black","Hold on black","continue")
            node={"project_id":"test"}
            v=black_hold.render(studio,node,b,{"audio":src})
            self.assertEqual(v["black_hold"]["frames"],24)
            self.assertEqual(v["black_hold"]["nonblack"],0)
            old=root/"old.mp4"
            media.run(["ffmpeg","-v","error","-i",v["path"],"-vf","drawbox=c=gray:t=fill:enable='eq(n,7)'","-c:a","copy",str(old)])
            self.assertEqual(black_hold.measure("ffmpeg",old,24)["first_bad"],8)
            original=media.import_file(root,old,"video")
            take={"video":original,"audio":src}
            new=black_hold.render(studio,node,b,take)
            def digest(path):
                return media.run(["ffmpeg","-v","error","-i",path,"-map","0:a","-c:a","copy","-f","hash","-hash","sha256","-"])
            self.assertEqual(digest(original["path"]),digest(new["path"]))
            state=dict(shots=[a,b],takes={a["id"]:{"video":v},b["id"]:take},edits={a["id"]:{"held":True}},
                       reviews=[dict(id=b["id"],stage="video",attempt=4,sha256=original["sha256"])])
            black_hold.install(state,1,new)
            self.assertTrue(state["reviews"][0]["withdrawn"])
            self.assertEqual(state["reviews"][1]["attempt"],5)
            self.assertFalse(state["edits"])
            self.assertEqual(edit_continuity.review(engine,{},state,0)["decision"],"pass")
