import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from PIL import Image
from studio import contracts, dispatch, edit_continuity as cuts, film_edit, plan_doctor, shared_gemma, typography


def shot(key,opening,motion,place="village"):
    end={"location_id":place,"cast":[]}
    return dict(id=key,relation="new_scene",duration=4,image_prompt=opening,motion_prompt=motion,
                incoming=end,outgoing=end,asset_ids=[])


class FilmEditTests(unittest.TestCase):
    def setUp(self):
        self.a=shot("a","Wall close up","Pull back slowly. Center the crack.")
        self.b=shot("b","Same wall fills the frame","A cast shadow grows. Fixed camera.")
        self.c=shot("c","Same wall close up","Wall fades under the title.")
        self.d=shot("d","A post in rain","A chain swings.","road")
        self.state=dict(shots=[self.a,self.b,self.c,self.d],takes={},rows=[
            dict(song_sections=["verse" if n==3 else "intro"],scene_bible={"name":"十七日" if n==3 else "night"})
            for n in range(4)],titles=[dict(start=8,end=12,look="ink")])

    def test_progressive_change_and_time_gap(self):
        cuts.mark_chapters(self.state)
        self.assertEqual([s["id"] for i,s,t in dispatch.ready(self.state)],["a","d"])
        self.assertEqual(cuts.kind(self.c,self.d),"hard cut")
        self.assertEqual(film_edit.resolve(self.a,self.b,{"mode":"time_jump"}),"same_view")
        self.assertTrue(typography.shadow_titles(self.state)[0]["from_projection"])
        self.assertNotIn("from_projection",self.state["titles"][0])
        self.assertFalse(cuts.shared_surface(self.a,dict(self.b,image_prompt="Next day, same wall close up")))
        self.assertEqual(film_edit.resolve(self.a,dict(self.b,relation="continue"),{"mode":"contrast"}),"continuous")

    def test_raw_whitespace_only_in_planner_json(self):
        self.assertEqual(contracts.parse_reply('{"line":"first\nsecond\tthird"}'),{"line":"first second third"})
        self.assertEqual(contracts.parse_reply('{"line":"first\\nsecond"}')["line"],"first\nsecond")
        for malformed in ('{"key":"x\x00"}','{"x":','[1]','{"a":"x\n" "b":2}'):
            with self.assertRaises(ValueError):
                contracts.parse_reply(malformed)

    def test_retry_truncated_explanation_without_replaying_cached_model_output(self):
        model=Mock()
        model.text.side_effect=[{"text":'{"a":{"mode":"same_view","why":"gaze to-\n","bridge":"Wall"}}'},
                                {"text":'{"a":{"mode":"same_view","why":"Focus","bridge":"Follow the crack."}}'}]
        args=(model,{"id":"16e453f9-1059-4dab-904a-1fbd2ac845bf"},self.state,{},Mock())
        self.assertTrue(film_edit.step(*args))
        self.assertEqual(len({c.args[0]["id"] for c in model.text.call_args_list}),2)
        self.assertEqual(self.state["production_bible"]["joins"]["a"]["why"],"Focus")

    def test_rewrite_preserves_links_and_omits_unrelated_chapter(self):
        cuts.mark_chapters(self.state)
        self.state["production_bible"]={"joins":{"b":{"next":"c","mode":"same_view","bridge":"Follow the wall"}}}
        self.state["edit_plans"]={"b":{"entry":"Lock onto the crack"}}
        context=plan_doctor._edit_context(self.state,2)
        self.assertEqual(context["story_links"]["incoming"]["entry"],"Lock onto the crack")
        self.assertEqual(context["story_links"]["incoming"]["bridge"],"Follow the wall")
        self.assertTrue(context["story_links"]["outgoing"]["independent"])
        self.assertNotIn("next_shot_opening",context)

    def test_bridge_cannot_invent_a_release_to_explain_the_next_action(self):
        a=shot("a","Courier with bag","She stops at the table.")
        a["outgoing"]["held_props"]={"bag":"Courier's left arm"}
        b=shot("b","A marble on the table","It rolls.")
        state=dict(shots=[a,b],takes={})
        bad={"mode":"cause_effect","why":"Impact","bridge":"She places the bag onto the desk, starting the marble."}
        good={"mode":"visual_echo","why":"Movement","bridge":"Her gaze drops toward the marble."}
        model=Mock()
        model.text.side_effect=[{"text":json.dumps({"a":item})} for item in (bad,good)]
        film_edit.step(model,{"id":"16e453f9-1059-4dab-904a-1fbd2ac845bf"},state,{},Mock())
        self.assertEqual(state["production_bible"]["joins"]["a"]["bridge"],good["bridge"])
        self.assertIn("Courier's left arm",model.text.call_args.args[1])
        model.text.side_effect=None
        model.text.return_value={"text":json.dumps(dict(lead="Reach the table",exit=bad["bridge"],entry="Impact"))}
        edit=cuts.plan_boundary(model,{},a,b)
        self.assertIn("grip intact",edit["exit"])
        self.assertNotIn("Impact",edit["entry"])

    def test_song_boundary_alone_does_not_skip_door_action(self):
        self.state["rows"][-1]["scene_bible"]={"name":"Dancer"}
        self.c["motion_prompt"]="A door opens toward warm light."
        cuts.mark_chapters(self.state)
        self.assertFalse(cuts.chapter_break(self.c,self.d))

    def test_contrast_preserves_the_physical_handoff(self):
        a=shot("a","Close up on wood","The hand presses the door inward to a width of one palm.")
        b=shot("b","Amber beam","A dancer lifts her wrist.","inside")
        model=Mock()
        model.text.return_value={"text":json.dumps({"a":dict(mode="contrast",why="Reaction",bridge="Warm light")})}
        state=dict(shots=[a,b],takes={})
        film_edit.step(model,{"id":"16e453f9-1059-4dab-904a-1fbd2ac845bf"},state,{},Mock())
        self.assertEqual(cuts.kind(a,b),"scene change")
        self.assertTrue(cuts.physical_plan(state,0,{},{}).get("door"))

    def test_saves_decisions_and_replans_only_changed_joins(self):
        model=Mock()
        def reply(job,prompt):
            self.assertIn("dramatic",prompt)
            data=json.loads(prompt.split("\n",1)[1])
            a,b=data["A_leaving"]["id"],data["B_entering"]["id"]
            self.assertEqual(job["json_schema"]["required"],[a])
            self.assertIn((a,b),[("a","b"),("b","c"),("c","d")])
            if b=="d":
                self.assertNotIn("same_view",data["allowed_modes"])
            if a=="a":
                self.assertEqual(data["allowed_modes"],["same_view"])
            return {"text":json.dumps({k:dict(mode="visual_echo",why="Recognition",bridge="Carry amber light")
                                      for k in job["json_schema"]["required"]})}
        model.text.side_effect=reply
        self.state["direction"]={"dramatic_question":"Who is in control?"}
        args=(model,{"id":"16e453f9-1059-4dab-904a-1fbd2ac845bf"},self.state,{},Mock())
        for _ in range(3):
            self.assertTrue(film_edit.step(*args))
        self.assertFalse(film_edit.step(*args))
        self.c["motion_prompt"]="A different motion."
        self.assertTrue(film_edit.step(*args))
        self.assertEqual(set(self.state["production_bible"]["joins"]),{"a","b"})
        self.assertTrue(film_edit.step(*args))
        self.assertFalse(film_edit.step(*args))
        self.assertEqual([call.args[0]["json_schema"]["required"] for call in model.text.call_args_list],
                         [["a"],["b"],["c"],["b"],["c"]])
        self.assertEqual(cuts.lookahead(self.state,0)["film_edit"]["bridge"],"Carry amber light")

    def test_time_jump_constrains_the_model_before_writing_the_bridge(self):
        cuts.mark_chapters(self.state)
        model=Mock()
        model.text.return_value={"text":json.dumps({"c":dict(mode="time_jump",why="Later",bridge="Cut to the post")})}
        beats=[film_edit.beat(self.state,i) for i in range(4)]
        args=(model,{"id":"16e453f9-1059-4dab-904a-1fbd2ac845bf"},self.state,{},beats,2)
        result=film_edit.plan(*args)
        node,prompt=model.text.call_args.args
        self.assertEqual(node["json_schema"]["properties"]["c"]["properties"]["mode"]["enum"],["time_jump"])
        self.assertEqual(result["next"],"d")
        self.assertEqual(json.loads(prompt.split("\n",1)[1])["B_entering"]["scene"],"十七日")

    def test_real_surface_replaces_stale_guide_once(self):
        self.state["takes"]={"a":{"video_pass":True,"video":{"sha256":"abc"}},"b":{"image_pass":True}}
        with patch.object(cuts.overlap,"pair",return_value=[{},{"path":"last"}]),patch.object(cuts.media,"verify"):
            self.assertTrue(cuts.bind_surface(None,self.state,1,None))
            self.assertFalse(cuts.bind_surface(None,self.state,1,None))
        self.assertNotIn("image_pass",self.state["takes"]["b"])
        self.assertEqual(self.state["takes"]["b"]["composition_reference"]["path"],"last")

    def test_ink_finishes_at_the_exact_glyph_mask(self):
        with tempfile.TemporaryDirectory() as root:
            layer=Image.new("RGBA",(96,54))
            layer.paste("black",(34,10,50,34))
            typography.ink_transition(Image.new("RGB",layer.size,"gray"),layer,Path(root),count=8)
            with Image.open(Path(root)/"ink-008.png") as last:
                self.assertEqual(last.tobytes(),layer.tobytes())

    def test_completed_worker_file_lock_retries_only_the_read(self):
        path=Mock()
        path.read_text.side_effect=[PermissionError(), '{"loads":1}']
        with patch.object(shared_gemma.time,"sleep"):
            self.assertEqual(shared_gemma.read_completed(path),{"loads":1})
