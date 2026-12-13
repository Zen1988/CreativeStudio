"""Authored timing, picture ownership and character counts before animation."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock

from studio import bible, director, shot_conditioning, storyline
from tests.test_studio_production import shot_plan


class AuthoredTiming(unittest.TestCase):
    def project(self,mode="music"):
        scenes = {
            "1":{"name":"Alley","fields":{"start":"0","end":"0:38","location":"Lane","cast":"Lin"},
                 "image":{"path":"first"},"use":"start"},
            "2":{"name":"At the mirror","fields":{"duration":"6","location":"Room","cast":""},
                 "image":{"path":"second"},"use":"start"}}
        assets={k:{"name":k.title(),"kind":"character" if k=="lin" else "location","approved":{"images":[{}]}}
                for k in ("lane","room","lin")}
        return {"mode":mode,"bible":{"seconds":44,"scenes":scenes},"assets":assets,
                "music":{"prepared":{"analysis":{"duration":44}},
                         "alignment":{"approved":True,"lines":[{"id":"l1","start":3.,"end":4.,"text":"A"},
                              {"id":"l2","start":38.,"end":42.,"text":"B"}]}}}

    def test_long_scene_does_not_shift_next_picture_or_lyric(self):
        project=self.project()
        slots=storyline.timeline(project)
        self.assertEqual(len(slots),6)
        self.assertEqual(slots[-1]["start"],38)
        self.assertTrue(all(1<=s["duration"]<=8 for s in slots))
        self.assertEqual(sum(round(s["duration"]*24) for s in slots),44*24)
        self.assertEqual([s["lyric_text"] for s in slots],["A","","","","","B"])
        drafts=[dict(id=s["id"],location_id="room",asset_ids=[],cast=[],relation="cut",summary=s["id"]) for s in slots]
        rows=storyline.validate({"shots":drafts},slots,project["assets"])
        self.assertEqual([s["relation"] for s in rows],["new_scene"]+["continue"]*4+["new_scene"])
        self.assertEqual([s["cast"] for s in rows],[["lin"]]*5+[[]])
        project["storyline"]=rows
        self.assertEqual(bible.scene_for(project,0)["image"]["path"],"first")
        self.assertIsNone(bible.scene_for(project,1)["image"])
        self.assertEqual(bible.scene_for(project,4)["name"],"Alley")
        self.assertEqual(bible.scene_for(project,5)["image"]["path"],"second")
        self.assertEqual(storyline.slot_metadata(rows[-1])["lyric_ids"],["l2"])

    def test_bad_timing_cannot_silently_move_scenes(self):
        for field,value in [("start","37"),("duration","3"),("duration","nan"),("duration","")]:
            project=self.project()
            project["bible"]["scenes"]["2"]["fields"][field]=value
            with self.assertRaises(ValueError):
                storyline.timeline(project)

    def test_silent_mirror_fixture(self):
        data=Path("examples/mirror-ending-18s.rtf").read_bytes()
        doc=bible.parse(data)
        self.assertEqual([s["timing"]["clips"] for s in bible.preview(bible.parse(data))["scenes"].values()],[1,1,1])
        project={"mode":doc["mode"]}
        with tempfile.TemporaryDirectory() as tmp:
            bible.apply(project,Path(tmp),doc,False)
        slots=storyline.timeline(project)
        self.assertEqual([(s["start"],s["duration"]) for s in slots],[(0,6),(6,6),(12,6)])
        self.assertEqual(slots[-1]["scene_bible"]["cast"],[])


class CastReview(unittest.TestCase):
    def setUp(self):
        self.shot=shot_plan(False)["shots"][0]
        self.shot.update(image_prompt="Follow Lin from behind",motion_prompt="Track down the lane",asset_ids=["lin","tower"])
        self.assets={"lin":{"name":"Lin","kind":"character","description":"dark hair",
                    "images":[{"role":"full_body_back","path":"back"},{"role":"full_body_profile","path":"side"}]},
                     "tower":{"name":"Tower","kind":"location","description":"wet road","images":[{"path":"lane"}]}}

    def test_spare_views_yield_to_scene_and_props(self):
        def refs(reserve):
            return [v["path"] for v in shot_conditioning.image_inputs(self.shot,self.assets,"",reserve)[1]]
        self.assertEqual(refs(1),["back","lane","side"])
        self.assets["key"]={"kind":"prop","description":"brass","name":"Key","images":[{"path":"key"}]}
        self.assertEqual(refs(1),["back","lane","key"])
        self.assertEqual(refs(0),["back","lane","key","side"])
        self.shot["simplify_cast"]=True
        self.assertEqual(refs(0),["back","lane","key"])

    def test_distant_figures_block_animation_even_when_main_character_matches(self):
        engine=Mock()
        engine.survey_cast.return_value={"people":"multiple","evidence":"Three figures behind Lin."}
        project={"assets":{k:{"approved":v} for k,v in self.assets.items()},"style":"","shots":[self.shot]}
        job={"id":"00000000-0000-0000-0000-000000000001","project_id":"p"}
        result=director.check_take(engine,job,self.shot,project,{"image":{}},"image",None)
        self.assertEqual(result["decision"],"repair")
        engine.director_review.assert_not_called()
        self.shot.update(image_prompt="Lin and her reflection in a mirror")
        self.assertFalse(shot_conditioning.solo(self.shot,self.assets))
