import unittest
from unittest.mock import Mock
from studio import bible, director, dispatch, edit_continuity as cuts, film_edit, visual_review, story_rhythm, staging


def shot(key,text,cast=None):
    side=dict(location_id="gate",cast=cast or [])
    return dict(id=key,relation="new_scene",image_prompt=text,motion_prompt=text,duration=3,
                incoming=side,outgoing=side,asset_ids=["chain"])


class CameraLinks(unittest.TestCase):
    def setUp(self):
        self.a=shot("a","He looks down in heavy rain.",["actor"])
        self.b=shot("b","POV into the puddle in the rain.")
        self.state=dict(shots=[self.a,self.b],takes={},rows=[],reviews=[])

    def test_eyeline_requires_filmed_exit_without_copying_the_actor(self):
        self.assertEqual(cuts.kind(self.a,self.b),"eyeline match")
        self.assertEqual(film_edit.resolve(self.a,self.b,dict(mode="time_jump")),"cause_effect")
        self.assertEqual([s["id"] for _,s,_ in dispatch.ready(self.state)],["a"])
        self.assertFalse(cuts.needs_source(self.state,1))
        self.state["takes"]["a"]=dict(video_pass=True)
        self.assertEqual([s["id"] for _,s in director.work_order(self.state)],["b"])
        self.a["motion_prompt"]="顺视线下切。"
        self.assertEqual(cuts.kind(self.a,self.b),"eyeline match")
        self.b["chapter_start"]=True
        self.assertEqual(cuts.kind(self.a,self.b),"hard cut")

    def test_light_and_look_both_required(self):
        result=dict(decision="pass",entry="open cage",exit="gaze",connection="mesh",handoff="visible",
                    sightline="consistent",illumination="consistent")
        for change,expected in [({},"pass"),({"illumination":"broken"},"uncertain"),
                                ({"sightline":"unclear"},"uncertain"),({"handoff":"missing_entry"},"repair_entry")]:
            out=cuts.settle_cut({**result,**change},"eyeline match",{},None,self.b)
            self.assertEqual(out["decision"],expected)

    def test_same_storm_and_real_time_jump(self):
        self.a["motion_prompt"]="Rain falls."
        self.assertEqual(film_edit.resolve(self.a,self.b,dict(mode="time_jump")),"cause_effect")
        self.b["motion_prompt"]="The next morning, rain falls again."
        self.assertEqual(film_edit.resolve(self.a,self.b,dict(mode="time_jump")),"time_jump")

    def test_eyeline_carries_weather_across_adjoining_sets_only(self):
        self.b["incoming"]["location_id"]="street"
        self.assertFalse(cuts.rain_carry(self.a,self.b))
        self.a["motion_prompt"]+=" Eyeline match."
        self.assertTrue(cuts.rain_carry(self.a,self.b))
        self.b["chapter_start"]=True
        self.assertFalse(cuts.rain_carry(self.a,self.b))

    def test_path_waits_for_approved_source_without_replaying_it(self):
        self.a["motion_prompt"]="Follow water."
        self.b.update(image_prompt="The water reflects her.",camera_bridge="Follow runoff into her reflection.")
        self.assertTrue(film_edit.step(Mock(),{},self.state,{},Mock()))
        self.assertEqual(cuts.camera_link(self.state,0),self.b["camera_bridge"])
        self.assertTrue(cuts.waits_for_exit(self.state,1))
        self.assertFalse(cuts.needs_source(self.state,1))
        self.assertFalse(film_edit.step(Mock(),{},self.state,{},Mock()))

    def test_dark_interruption_exemptions(self):
        light,dark=bytes([30])*40,bytes([3])*40
        frames=[light]*20+[dark]*5+[light]*23
        self.assertEqual(cuts.interior_blackout(frames,2,"Rain falls")["decision"],"repair")
        for script in ("Fade to black", "黑场"):
            self.assertIsNone(cuts.interior_blackout(frames,2,script))
        self.assertIsNone(cuts.interior_blackout([dark]*48,2,""))
        self.assertIsNone(cuts.interior_blackout([light]*24+[dark]*24,2,""))

    def test_scale_reference_and_reaction(self):
        assets={"chain":{"kind":"prop"}}
        self.state["takes"]["a"]={"image":{"sha256":"x"}}
        self.assertFalse(visual_review.prop_context(self.state,1,assets))
        self.state["takes"]["a"]["image_pass"]=True
        self.assertIn("chain",visual_review.prop_context(self.state,1,assets))
        self.assertFalse(visual_review.prop_context(self.state,1,{"chain":{"kind":"location"}}))
        rules=visual_review.instructions(dict(prop_scale=["chain"],rain_carry=True,reaction_order="look then turn"),True)
        self.assertTrue({"weather_continuity","prop_scale","reaction_order"}<=rules.keys())
        self.assertTrue(visual_review.reaction_order(shot("c","She follows his gaze.")))

    def test_new_direction_leaves_bible_intact(self):
        guide=dict(direction_override=True,direction={"motion":"lift hand"},scene_plan={})
        source={"image":{"sha256":"original"},"use":"start"}
        project={"storyline":[{"scene_bible":guide}],"bible":{"scenes":{"1":source}}}
        self.assertIsNone(bible.scene_for(project,0)["image"])
        self.assertEqual(source["image"]["sha256"],"original")

    def test_chorus_is_timing_never_a_required_cut(self):
        rows=[dict(song_sections=[s],summary=str(i),start=i*3) for i,s in enumerate(
            ("Pre-chorus","Chorus 2","Chorus 2","Verse 3","Chorus candidate"))]
        edge=story_rhythm.boundary(rows,0,"music")
        self.assertEqual((edge["edge"],edge["at"],edge["resume"]),("enter",3,"3"))
        self.assertEqual(story_rhythm.boundary(rows,2,"music")["lead"],"0")
        self.assertEqual(story_rhythm.boundary(rows,2,"music")["edge"],"return")
        self.assertFalse(story_rhythm.boundary(rows,1,"music"))
        self.assertFalse(story_rhythm.boundary(rows,0,"dialogue"))
        self.assertFalse(story_rhythm.boundary(rows,3,"music"))
        self.assertEqual(film_edit.resolve(self.a,dict(self.b,relation="continue"),{"mode":"contrast"}),"continuous")

    def test_scripted_camera_move_keeps_the_music_boundary(self):
        self.a["motion_prompt"]="Descend into shadow."
        self.b.update(image_prompt="Candle",camera_bridge="Follow the low glow into the candle.")
        self.state["rows"]=[dict(song_sections=[label]) for label in ("Pre-chorus","Chorus 2")]
        beats=[film_edit.beat(self.state,i) for i in range(2)]
        for mode in ("music","silent"):
            result=film_edit.plan(Mock(),{},self.state,dict(mode=mode),beats,0)
            self.assertEqual(result["bridge"],self.b["camera_bridge"])
            self.assertEqual(result.get("music_edge"),"enter" if mode=="music" else None)

    def test_last_visit_uses_only_matching_video_evidence(self):
        self.b["outgoing"]["location_id"]="stairs"
        self.state["shots"].append(shot("c","The gate stands empty."))
        self.state["takes"]["a"]=dict(video_pass=True,video={"sha256":"current"})
        self.state["reviews"]=[dict(id="a",stage="video",decision="pass",sha256=k,
            observation={"end_detail":k}) for k in ("current","replaced")]
        ctx=story_rhythm.context(self.state,2,dict(mode="silent",story="The witness vanishes."))
        self.assertEqual(ctx["last_visit"]["filmed_exit"],"current")
        self.assertNotIn("incoming",ctx)

    def test_private_story_reason_stays_out_of_caption(self):
        import json
        model=Mock()
        reply=dict.fromkeys(staging.FIELDS,"Existing amber light")
        reply.update(story_need="connect",audience="Secret identity",visual_cue="The amber edge widens.")
        model.text.return_value={"text":json.dumps(reply)}
        plan=staging.plan(model,{},dict(story_context={"story":"Secret identity"},landing="",
                                        camera_limits=dict(lens="",fixed=False)))
        caption=staging.caption(plan,"Descend two steps.",3)
        self.assertIn("story_need",model.text.call_args.args[0]["json_schema"]["required"])
        self.assertIn(reply["visual_cue"],caption)
        self.assertNotIn("Secret identity",caption)
