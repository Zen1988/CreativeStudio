import copy
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from studio import director, dispatch, edit_continuity, media, overlap, production_bible, take_flow
from studio.shared_gemma import Weights


def sample():
    def shot(key,relation,motion):
        return dict(id=key,relation=relation,duration=1,image_prompt="office",
                    motion_prompt="office "+motion,incoming=dict(location_id="room",cast=[]))
    return dict(shots=[shot("a","new_scene","缓慢后退，"),shot("b","continue",take_flow.OLD+" 更多空桌进入画面。"),
                       shot("c","new_scene","Open window")],
                takes={"a":dict(video_pass=True,video={"sha256":"A"},shooting_plan=dict(exit="Lamp shrinks.")),
                       "b":dict(video_pass=True,video={"sha256":"B"},audio={},image_pass=True,image={"sha256":"I"})},
                reviews=[dict(stage="video",id="b",attempt=2,decision="pass",sha256="B")],
                edit_plans={"b":dict(lead="hold",exit="Camera glides toward light until it fills the frame.")})


class Flow(unittest.TestCase):
    def test_pullback_survives_a_split_and_wrong_edit(self):
        state = sample()
        flow = take_flow.direction(state,1)
        self.assertEqual(flow["mode"],"back")
        entry,lead,end = edit_continuity.boundary_cues(state,1)
        self.assertIn("Lamp shrinks",entry)
        self.assertIn("backward",lead)
        self.assertNotIn("fills",end)
        plan = take_flow.enforce(flow,dict(camera_move="Push in",movement="Camera glides toward light"))
        self.assertNotIn("toward",str(plan))
        self.assertIn("backward",plan["camera_move"])
        state["shots"][1]["motion_prompt"]="camera stops"
        self.assertFalse(take_flow.direction(state,1)["mode"])
        state["shots"][1]["motion_prompt"]="镜头推进"
        self.assertEqual(take_flow.direction(state,1)["mode"],"forward")

    def test_chapter_or_explicit_cut(self):
        a = dict(song_sections=["Verse 1"],scene_bible=dict(location_id="x",cast=[],
                 direction=dict(image_prompt="lobby",motion="continue the shot")))
        b = copy.deepcopy(a)
        self.assertTrue(take_flow.link(a,b))
        b["song_sections"]=["Verse 2"]
        self.assertFalse(take_flow.link(a,b))
        b["song_sections"]=["Verse 1"]
        a["scene_bible"]["direction"]["motion"]="cut to a close-up"
        self.assertFalse(take_flow.link(a,b))

    def test_protected_source_survives_edit_repair(self):
        state = sample()
        original = copy.deepcopy(state["takes"]["a"])
        director.retake_continuation(state,1,["A","B"],"reversal")
        self.assertTrue(state["reviews"][0]["withdrawn"])
        take = state["takes"]["b"]
        self.assertFalse(take.get("video_pass"))
        self.assertTrue(take["image_pass"])
        take.update(video_pass=True,video=dict(sha256="new"))
        director.record_edit(state,0,["A","new"],dict(decision="repair_exit",connection="reset"))
        self.assertEqual(state["takes"]["a"],original)
        self.assertEqual(state["takes"]["b"]["protected_source"],"A")
        self.assertTrue(state["takes"]["b"]["image_pass"])

    def test_cut_local_discoveries_only(self):
        state=sample()
        project=dict(assets={"room":dict(approved=dict(name="office"))})
        original=copy.deepcopy(project)
        state["shots"][2]["motion_prompt"]="Mira by window"
        data=production_bible.material(state,project,2)
        route=dict(origin="doorway",path="two steps",destination="beside window")
        found=[dict(kind="character",name=k,detail="blue scarf",source="c") for k in ("Mira","office","Imagined")]
        result=dict(layout="window beyond door",routes={k:route for k in data["beats"]},discoveries=found)
        production_bible.save(state,project,2,data,result)
        production_bible.save(state,project,2,data,dict(result,layout="changed"))
        scope=production_bible.context(state,2)
        self.assertEqual(scope["set"]["layout"],result["layout"])
        self.assertEqual([d["name"] for d in scope["details"]],["Mira"])
        self.assertIn("two steps",production_bible.cue(scope,True))
        self.assertNotIn("two steps",production_bible.cue(scope,False))
        self.assertEqual(project,original)

    def test_repair_and_new_scene_before_review(self):
        state=sample()
        state["takes"]={"a":{"deferred":{"family":"video"}}}
        recover=Mock()
        batch=dispatch.group(state,{},recover)
        self.assertEqual(batch,["c","a"])
        recover.assert_called_once()
        self.assertNotIn("b",batch)
        state["takes"]["c"]={"image":{"path":"c"}}
        self.assertEqual(dispatch.group(state,{},recover),["a","c"])
        state["takes"]["a"]["image"]={"path":"a"}
        self.assertEqual(dispatch.group(state,{},recover),["a","c"])
        dispatch.reviewed(state,"a")
        self.assertEqual(dispatch.group(state,{},recover),["c"])
        self.assertEqual(recover.call_count,1)

    def test_warm_worker_resets_conversation_not_weights(self):
        loader,projector=Mock(),Mock()
        pool=Weights(loader,projector,dict(model="one",mmproj="eyes"),-1)
        first=pool.acquire(16384)
        self.assertIs(pool.acquire(16384,True),first)
        self.assertIs(first.chat_handler,projector.return_value)
        self.assertIs(pool.acquire(16384),first)
        self.assertIsNone(first.chat_handler)
        self.assertEqual(first.reset.call_count,3)
        self.assertEqual(loader.call_count,1)
        pool.acquire(32768)
        self.assertEqual(loader.call_count,2)
        first.close.assert_called_once()

    def test_group_by_renderer_after_recovery_rechecks_the_guide(self):
        shots=[dict(id=k,relation="new_scene") for k in ("one","two","three","four","five")]
        state=dict(shots=shots,takes={"one":dict(image_pass=True,deferred=True),
            "two":dict(image_pass=True,priority=True),"three":dict(image_pass=True),
            "four":dict(image_pass=True,deferred=True)})
        def recover(item,shot,project,index):
            if index==0:
                item.pop("image_pass")
        self.assertEqual(dispatch.group(state,{},recover),["two","three","four"])
        self.assertTrue(state["takes"]["one"]["deferred"])
        for k in list(state["batch"]):
            state["takes"][k]["video_pass"]=True
            dispatch.reviewed(state,k)
        self.assertEqual(dispatch.group(state,{},recover),["one","five"])
        self.assertNotIn("image_pass",state["takes"]["one"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),"FFmpeg required")
    def test_real_overlap_no_duplicate_no_drift(self):
        engine=SimpleNamespace(ffmpeg="ffmpeg",ffprobe="ffprobe")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            raw,clip,music,target=[root/name for name in ("raw.mp4","first.mp4","song.wav","next.mp4")]
            media.run(["ffmpeg","-v","error","-f","lavfi","-i","testsrc2=size=96x64:rate=24",
                       "-frames:v","33","-c:v","libx264",str(raw)])
            media.run(["ffmpeg","-v","error","-i",str(raw),"-frames:v","24","-c:v","libx264",str(clip)])
            previous=dict(media.import_file(root,str(clip),"video"),graph_path=str(root/"graph.json"),duration=1)
            context=overlap.prepare(engine,previous,root)
            self.assertEqual(context["frames"],2)
            media.silence(str(music),1)
            overlap.finish("ffmpeg",raw,music,context,target,1)
            overlap.verify(engine,context,target,24)
            end=overlap.pair(engine,previous,root,True)
            five=overlap.edge_frames(engine,previous,root,True,5)
            self.assertEqual(len(five),5)
            self.assertEqual([f["sha256"] for f in five[-2:]],[f["sha256"] for f in end])
            self.assertNotEqual(five[0]["sha256"],five[-1]["sha256"])
            from studio.engine import LiveEngine
            live=LiveEngine(root,dict(ffmpeg="ffmpeg",ffprobe="ffprobe"))
            preview=live.context_preview(dict(project_id="test",id="test"),str(clip))
            self.assertEqual(Path(preview["path"]).read_bytes(),Path(five[-1]["path"]).read_bytes())
            self.assertEqual(len(overlap.pair(engine,previous,root,False)),2)
            self.assertTrue(any(s["codec_type"]=="audio" for s in media.probe(str(target))["streams"]))
            self.assertIsNone(overlap.prepare(engine,dict(previous,finished_exit=True),root))
            self.assertGreaterEqual(overlap.length(1,9,2,True),33)
            raw.rename(root/"raw-backup.mp4")
            shutil.copyfile(clip,raw)
            self.assertIsNone(overlap.prepare(engine,previous,root))
