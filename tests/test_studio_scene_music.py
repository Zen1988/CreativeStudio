"""Song-aware distribution and preservation of supplied film endings."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from studio import bible, director, scene_music, shot_conditioning, storyline


class MusicSequenceTests(unittest.TestCase):
    def project(self, count=6, seconds=48):
        scenes = {str(i):{"name":f"Scene {i}", "use":"start","image":{"path":f"{i}.png"},
                          "fields":{"location":"Room", "cast":"", "image_prompt":f"Camera {i}",
                                    "motion":f"Light {i} moves."}} for i in range(1,count+1)}
        scenes[str(count)]["fields"].update(image_prompt="镜前空无一人，人物仅在玻璃内。",
                                            motion="倒影独自维持极淡的微笑，镜外没有身体。保持静止，在最后吸气处骤切全黑。",cast="Lin")
        scenes[str(count)]["name"]="Reflection"
        assets={key:dict(kind=kind,name=key.title(),approved={"images":[{"path":key}]})
                for key,kind in [("room","location"),("lin","character")]}
        return {"mode":"music","bible":{"scenes":scenes,"seconds":seconds},"assets":assets,
                "music":{"prepared":{"analysis":{"duration":seconds}},
                         "alignment":{"approved":True,"lines":[
                             {"id":"a","start":7,"end":10,"text":"Take a feather"},
                             {"id":"b","start":20,"end":22,"text":"Hold the cup"}]}}}

    def test_chorus_and_lyric_cues_do_not_displace_the_ending(self):
        p=self.project()
        p["bible"]["scenes"]["2"]["name"]="Feather"
        p["bible"]["scenes"]["3"]["name"]="第一轮 · 轮廓"
        p["bible"]["scenes"]["4"]["name"]="第一轮 · 指尖"
        p["bible"]["scenes"]["5"]["fields"]["location"]="Hall"
        p["assets"]["hall"]=dict(kind="location",name="Hall",approved={"images":[]})
        p["music"]["alignment"]["sections"]=[dict(label="Chorus 1",start=15,end=29)]
        rows=storyline.timeline(p)
        first={r["scene_bible"]["number"]:r["start"] for r in rows if r["scene_bible"]["part"]==1}
        self.assertEqual((first["2"],first["3"],first["5"]),(7,15,29))
        self.assertEqual(list(first),list(p["bible"]["scenes"]))
        self.assertEqual(rows[-1]["scene_bible"]["number"],"6")
        self.assertEqual(rows[-1]["start"]+rows[-1]["duration"],48)

    def test_dense_lyrics_and_too_few_lyrics_both_cover_all_scenes(self):
        for count in [1,4,41]:
            p=self.project(count,243.64)
            for n in [0,39,220]:
                p["music"]["alignment"]["lines"]=[dict(id=str(i),start=i,end=i+.9,text="rain") for i in range(n)]
                rows=storyline.timeline(p)
                seen=[r["scene_bible"]["number"] for r in rows if r["scene_bible"]["part"]==1]
                self.assertEqual(seen,list(p["bible"]["scenes"]))
                self.assertEqual(sum(round(r["duration"]*24) for r in rows),5847)
                self.assertTrue(all(1<=r["duration"]<=8 for r in rows))
                self.assertEqual([r["scene_bible"]["has_picture"] for r in rows],
                                 [r["scene_bible"]["part"]==1 for r in rows])

    def test_exact_scene_actions_and_final_cut_only_once(self):
        p=self.project(3,40)
        engine=Mock()
        with tempfile.TemporaryDirectory() as tmp:
            engine.directory.return_value=Path(tmp)
            plan=storyline.generate(engine,{},p)
            engine.text.assert_not_called()
            p["storyline"]=plan["storyline"]
            shots=plan["arranged_shots"]
            self.assertEqual(shots,storyline.detailed(engine,{},p)["shots"])
            self.assertEqual(len(shots),6)
            self.assertEqual([s["relation"] for s in shots],["new_scene","continue"]*3)
            self.assertEqual([s["id"] for s in shots if "切全黑" in s["motion_prompt"]],[shots[-1]["id"]])
            self.assertEqual(bible.scene_for(p,4)["image"]["path"],"3.png")
            self.assertIsNone(bible.scene_for(p,5)["image"])
            self.assertNotIn("No smile",shot_conditioning.constraints(shots[-1],{"lin":{"name":"Lin","kind":"character"}}))
            self.assertFalse(director.dark_transition([],shots[-1]["motion_prompt"]))
            self.assertEqual(shots[-1]["incoming"]["cast"],["lin"])
            self.assertEqual(shots[-1]["incoming"],shots[-2]["outgoing"])

    def test_title_and_credit_boundaries(self):
        p=self.project()
        p["bible"]["titles"]=[dict(start=8,end=12),dict(start=13,end=21)]
        p["bible"]["scenes"]["2"]["fields"]["motion"]="Show the film title"
        p["bible"]["scenes"]["3"]["fields"]["motion"]="Leave room for credits"
        slots=storyline.timeline(p)
        self.assertEqual([s["start"] for s in slots if s["scene_bible"]["part"]==1][:4],[0,8,13,21])

    def test_strong_cues_win_when_lyrics_conflict_with_scene_order(self):
        points=scene_music.anchors(5,48*24,{1:{30*24:(10,"noise")},2:{20*24:(160,"chorus")},3:{20*24+5:(1,"noise")}})
        self.assertEqual([a[0] for a in points],[0,2,5])
        with self.assertRaisesRegex(ValueError,"at least one second"):
            storyline.timeline(self.project(9,8))

    def test_sparse_shot_guides_keep_original_numbering(self):
        p=self.project()
        p["bible"]["scenes"]={"3":p["bible"]["scenes"]["3"]}
        slots=storyline.timeline(p)
        self.assertEqual([i for i,s in enumerate(slots) if s.get("scene_bible")],[2])
