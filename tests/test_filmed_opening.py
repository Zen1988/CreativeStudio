import copy
import unittest
from unittest.mock import Mock,patch

from studio import edit_continuity as cuts, dispatch, handoff, story_rhythm, take_flow


class FilmedOpeningTests(unittest.TestCase):
    def setUp(self):
        self.edge=dict(location_id="village",cast=[],held_props={},outfits={})
        self.left=dict(id="a",relation="new_scene",image_prompt="High-angle wide view of the village.",
                       motion_prompt="Warm windows. Cut to the alley entrance.",incoming=self.edge,outgoing=self.edge)
        alley=dict(self.edge,location_id="alley")
        self.right=dict(id="b",relation="new_scene",image_prompt="First-person POV at the alley entrance.",
                        original_image_prompt="Bucket on the left, lamp on the right.",
                        motion_prompt="Move forward two steps toward the wall.",duration=137/24,
                        incoming=alley,outgoing=alley,asset_ids=["alley"])
        self.join=dict(next="b",mode="visual_echo",bridge="Continue to the alley.")
        self.frames=[dict(sha256=str(n),path=f"{n}.png") for n in range(5)]
        self.book=dict(joins={"a":self.join},endings={"a":dict(source="approved",frames=self.frames)})
        self.take=dict(audio={"sha256":"original"})
        self.state=dict(shots=[self.left,self.right],sequence_size=10,production_bible=self.book,
                        takes={"a":dict(video_pass=True,video=dict(sha256="approved")),"b":self.take},
                        reviews=[dict(id="b",stage="image",attempt=3,decision="repair")])
        self.worker=Mock()
        self.worker._managed.side_effect=lambda pid,frame,kind:dict(frame)
        self.project=dict(id="p",assets={"alley":{},"village":{}})
        self.answer=dict(space="already_here",path="continuous",landmarks="Amber windows on each side.",
                         movement="The camera drifts forward.")
        self.worker.engine.survey_opening.return_value=self.answer

    def consider(self):
        with patch.object(handoff.media,"verify"),patch.object(handoff.frame_review,"passed",return_value=True):
            return handoff.consider(self.worker,{},self.state,self.project,1)

    def test_arrival_already_filmed_inherits_last_frame_and_clock(self):
        self.assertTrue(cuts.waits_for_exit(self.state,1))
        self.assertTrue(self.consider())
        args=self.worker.engine.survey_opening.call_args.args
        self.assertIn("Bucket on the left",args[1])
        self.assertEqual([frame for label,frame in args[-1]],self.frames)
        shot=self.state["shots"][1]
        t=self.state["takes"]["b"]
        self.assertEqual(shot["relation"],"continue")
        self.assertEqual(shot["incoming"],self.left["outgoing"])
        self.assertEqual(shot["duration"],137/24)
        self.assertEqual(t["audio"],self.take["audio"])
        self.assertEqual(t["image"]["sha256"],"4")
        self.assertTrue(t["image_pass"])
        self.assertFalse(t.get("video_pass"))
        self.assertEqual(t["protected_source"],"approved")
        self.assertIn("Bucket on the left",shot["motion_prompt"])
        self.assertNotIn("entrance",shot["image_prompt"])
        self.assertTrue(take_flow.direction(self.state,1)["incoming"])
        self.assertTrue(self.state["reviews"][0]["superseded_by_direction"])
        self.assertFalse(self.consider())
        self.worker.engine.image.assert_not_called()

    def test_same_reflection_can_lead_to_new_cast_but_not_reverse_angle(self):
        self.join["mode"]="guided_move"
        self.left["motion_prompt"]="End on a puddle with a reflection."
        self.right.update(camera_bridge="Glide left, then tilt up from the reflection to the pair.",
                          incoming=dict(self.edge,cast=["x","y"]),outgoing=dict(self.edge,cast=["x","y"]))
        self.assertTrue(cuts.can_inherit(self.state,1))
        self.assertTrue(self.consider())
        self.assertEqual(cuts.camera_link(self.state,0),self.right["camera_bridge"])
        self.assertEqual(self.state["shots"][1]["outgoing"]["cast"],["x","y"])

    def test_discontinuities_and_unapproved_parent_keep_independent_opening(self):
        for text in ("Next morning", "Reverse angle", "Hard cut", "第二天", "次日", "跳切", "Day 2"):
            with self.subTest(text=text):
                self.right["image_prompt"]=text+" at the alley entrance"
                self.assertFalse(cuts.can_inherit(self.state,1))
        self.right["image_prompt"]="Alley entrance"
        for mode in ("time_jump","contrast","cause_effect"):
            self.join["mode"]=mode
            self.assertFalse(cuts.can_inherit(self.state,1))
        self.join["mode"]="visual_echo"
        self.state["takes"]["a"]["video_pass"]=False
        self.assertFalse(self.consider())
        self.assertEqual(list(dispatch.ready(self.state))[0][0],0)
        self.worker.engine.survey_opening.assert_not_called()

    def test_destination_can_be_generated_after_survey_and_is_never_the_start(self):
        self.answer["destination"]="render_destination"
        self.assertTrue(self.consider())
        self.assertEqual(self.take["awaiting_destination"],"approved")
        self.assertFalse(self.consider())
        self.take["image"]=dict(sha256="destination")
        self.assertFalse(self.consider())
        self.take["image_pass"]=True
        self.answer["destination"]="reachable"
        self.assertTrue(self.consider())
        self.assertEqual(self.state["takes"]["b"]["image"]["sha256"],"4")
        self.assertEqual(self.state["shots"][1]["landing_guide"]["sha256"],"destination")
        self.assertEqual(self.worker.engine.survey_opening.call_args.args[-1][-1][1],self.take["image"])
        self.assertFalse(self.state["takes"]["b"].get("video_pass"))

    def test_early_still_guides_previous_exit_once(self):
        self.left["duration"]=3
        first=self.state["takes"]["a"]
        clip=first.pop("video")
        first.update(image_pass=True,image=dict(sha256="start"))
        self.take.update(image_pass=True,image=dict(sha256="target"))
        engine=self.worker.engine
        engine.survey_opening.return_value=dict(path="reachable",evidence="Follow the alley.")
        self.assertTrue(handoff.plan_exit(engine,{},self.state,0))
        self.assertEqual(first["exit_plan"]["guide"]["sha256"],"target")
        self.assertFalse(handoff.plan_exit(engine,{},self.state,0))
        first["video"]=dict(clip,landing_sha256="target")
        engine.survey_opening.return_value=dict(self.answer,destination="render_destination")
        self.assertTrue(self.consider())
        self.assertEqual(self.state["takes"]["b"]["image"]["sha256"],"4")
        self.assertNotIn("landing_guide",self.state["shots"][1])

    def test_unreachable_destination_protects_both_ends(self):
        self.take.update(image=dict(sha256="destination"),image_pass=True)
        self.answer["destination"]="incompatible"
        self.assertTrue(self.consider())
        self.assertIn("hold",self.take)
        self.assertNotIn("landing_guide",self.right)
        self.assertEqual(self.take["image"]["sha256"],"destination")

    def test_final_composition_compared_to_actual_exit(self):
        self.worker.engine.survey_opening.return_value=dict(status="missed",evidence="Window changed sides.",correction="Pan left.")
        with patch.object(handoff.media,"verify"),patch.object(handoff.overlap,"edge_frames",return_value=self.frames) as grab:
            result=handoff.check_destination(self.worker.engine,{},dict(sha256="clip"),dict(sha256="destination"),"edges")
        self.assertEqual(result["status"],"missed")
        self.assertEqual(grab.call_args.args[-2:],(True,5))
        self.assertEqual(self.worker.engine.survey_opening.call_args.args[-1][-1][1],self.frames[-1])

    def test_rejection_is_cached_and_original_guide_is_preserved(self):
        self.take.update(image=dict(sha256="choice"),image_pass=True)
        self.take["entry_check"]=dict(status="conflict",pair=["approved","choice"])
        self.answer["space"]="unclear"
        self.assertTrue(self.consider())
        self.assertEqual(self.take["image"]["sha256"],"choice")
        self.assertIn("hold",self.take)
        self.assertEqual(self.right["relation"],"new_scene")
        self.assertFalse(self.consider())
        self.worker.engine.survey_opening.assert_called_once()

    def test_match_action_needs_evidence_of_the_in_flight_movement(self):
        self.join.update(mode="match_action",bridge="Follow the same movement through contact.")
        self.edge["cast"]=["x","y"]
        self.left["motion_prompt"]="An arm moves forward toward the other actor."
        self.right.update(incoming=self.edge,outgoing=self.edge,image_prompt="The arm reaches the other actor.",
                          motion_prompt="The other actor reacts.")
        self.assertTrue(cuts.can_inherit(self.state,1))
        self.assertTrue(self.consider())
        self.assertNotIn("filmed_entry",self.right)
        self.take.pop("handoff_check")
        self.answer["action_phase"]="Right arm in flight, before contact."
        self.assertTrue(self.consider())
        self.assertIn("Right arm in flight",self.state["shots"][1]["motion_prompt"])
        self.assertEqual(self.state["shots"][1]["filmed_entry"]["action_phase"],self.answer["action_phase"])

    def test_replaced_parent_invalidates_inherited_frame(self):
        self.assertTrue(self.consider())
        self.state["takes"]["a"]["video"]["sha256"]="updated"
        with patch.object(handoff.overlap,"edge_frames",return_value=copy.deepcopy(self.frames)) as grab:
            self.assertTrue(handoff.remember(self.worker.engine,self.state,2,"edges"))
            grab.assert_called_once()
            self.assertFalse(handoff.remember(self.worker.engine,self.state,2,"edges"))
        self.assertNotIn("image_pass",self.state["takes"]["b"])
        self.assertEqual(self.state["shots"][1],self.right)
        self.assertEqual(self.book["endings"]["a"]["source"],"updated")

    def test_introductions_and_discovery_are_different_cuts(self):
        self.left["motion_prompt"]="Fade to black."
        self.right.update(edit_reset=True,image_prompt="Morning light.")
        self.assertEqual(story_rhythm.transition(self.state,0)["mode"],"time_jump")
        self.right.update(edit_reset=False,image_prompt="A listener by the gatepost hears footsteps.")
        self.left["motion_prompt"]="Walk past the gate pillar."
        self.assertEqual(story_rhythm.transition(self.state,0)["mode"],"cause_effect")
        self.state["shots"].append(dict(self.right,image_prompt="An empty enclosure."))
        self.right.update(chapter_start=True,image_prompt="Rain at night. A dim lantern.")
        self.assertIn("approaching",story_rhythm.transition(self.state,0)["bridge"])
        self.right["relation"]="continue"
        self.assertIsNone(story_rhythm.transition(self.state,0))

    def prepare_reveal(self):
        self.left.update(motion_prompt="Walk past the gate pillar.",duration=4)
        self.right.update(image_prompt="Listener by the gatepost hears footsteps.",
                          original_image_prompt="A dog beside the gatepost.",motion_prompt="It hears footsteps and turns.")
        self.join.update(story_rhythm.transition(self.state,0))
        self.take.update(image_pass=True,image=dict(sha256="listener"))
        self.answer.update(post="visible",walkers="cleared",destination="reachable")

    def test_listener_uses_the_five_filmed_frames_and_early_guide(self):
        self.prepare_reveal()
        self.state["takes"]["a"]["video_pass"]=False
        self.assertEqual([s["id"] for _,s,_ in dispatch.ready(self.state)],["a"])
        self.assertFalse(self.consider())
        self.state["takes"]["a"]["video_pass"]=True
        self.assertFalse(handoff.plan_exit(self.worker.engine,{},self.state,0))
        self.assertTrue(self.consider())
        self.assertEqual([item for _,item in self.worker.engine.survey_opening.call_args.args[-1]],
                         self.frames+[self.take["image"]])
        self.assertEqual(self.state["takes"]["b"]["image"]["sha256"],"4")
        shot=self.state["shots"][1]
        self.assertEqual(shot["relation"],"continue")
        self.assertEqual(shot["reveal_guide"]["sha256"],"listener")
        self.assertNotIn("landing_guide",shot)
        self.assertIn("0.75",shot["motion_prompt"])

    def test_post_exit_has_its_own_target_and_requires_unchanged_reveal(self):
        self.prepare_reveal()
        source=self.state["takes"]["a"]
        source.clear()
        source.update(image_pass=True,image=dict(sha256="walkers"))
        guide=dict(sha256="post",source="post_approach",parent="listener")
        engine=self.worker.engine
        engine.client.request.return_value={"LTXVAddGuide":True}
        engine.survey_opening.return_value=dict(side="right",evidence="A wooden pillar and the empty lane.")
        with patch.object(handoff,"post_views",return_value={"right":guide}):
            self.assertTrue(handoff.plan_exit(engine,{},self.state,0))
            self.assertFalse(handoff.plan_exit(engine,{},self.state,0))
        self.assertEqual(handoff.active_exit(self.state,0),guide)
        self.assertEqual(self.take["image"]["sha256"],"listener")
        self.take["hold"]={"family":"image"}
        self.assertIsNone(handoff.active_exit(self.state,0))
        self.take.pop("hold")
        self.take["image"]["sha256"]="changed"
        self.assertIsNone(handoff.active_exit(self.state,0))

    def test_post_guide_keeps_native_crop_dimensions_on_record(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            raw=root/"reveal.png"
            Image.new("RGB",(2048,1152)).save(raw)
            target=handoff.media.import_file(root,str(raw),"image")
            for view in handoff.post_views(target,root).values():
                self.assertEqual(view["crop_size"],[1088,612])
                with Image.open(handoff.media.verify(view)) as im:
                    self.assertEqual(im.size,(1920,1080))

    def test_post_exit_never_uses_full_reveal_on_uncertain_crop(self):
        engine=self.worker.engine
        engine.survey_opening.return_value=dict(side="neither",evidence="The dog remains in both crops.")
        with patch.object(handoff,"post_views",return_value={"left":dict(sha256="one"),"right":dict(sha256="two")}):
            self.assertNotIn("guide",handoff.post_plan(engine,{},dict(sha256="listener")))

    def test_post_reveal_does_not_erase_walkers_or_change_time(self):
        self.prepare_reveal()
        self.answer["walkers"]="visible"
        self.assertTrue(self.consider())
        self.assertIn("hold",self.take)
        self.assertEqual(self.right["relation"],"new_scene")
        self.right.update(chapter_start=True)
        self.assertFalse(cuts.can_inherit(self.state,1))
        self.right.update(chapter_start=False,original_motion_prompt="Hard cut to the dog.")
        self.assertFalse(cuts.can_inherit(self.state,1))

    def test_held_chain_cannot_jump_a_pending_camera_handoff(self):
        from studio import saved_review
        self.prepare_reveal()
        self.take.pop("image_pass")
        self.take.update(hold=dict(family="image"))
        self.state["reviews"][0].update(sha256="listener",checks={"tether_slack":"fail"},
                                         evidence_rechecks=[dict(subject="tether")])
        self.state["takes"]["a"]["video_pass"]=False
        self.assertFalse(list(saved_review.held_tethers(self.state,{"b"})))
        self.state["takes"]["a"]["video_pass"]=True
        self.assertEqual(len(list(saved_review.held_tethers(self.state,{"b"}))),1)

    def test_requested_range_stops_when_last_boundary_passes(self):
        self.state["through_shot"]="b"
        self.state["takes"]["b"]["video_pass"]=True
        self.state["shots"].append(dict(self.right,id="c"))
        self.assertEqual(dispatch.sequence_end(self.state),2)
        self.assertEqual(list(dispatch.ready(self.state)),[])

    def test_internal_split_is_a_candidate_without_an_explicit_reset(self):
        self.left.update(split_from="a",motion_prompt="Fly toward the wet tiles.")
        self.right.update(split_from="a",relation="cut",incoming=self.edge,outgoing=self.edge,
                          image_prompt="Roof tiles.",original_image_prompt="Over the roofs.")
        self.assertTrue(cuts.can_inherit(self.state,1))
        self.right["chapter_start"]=True
        self.assertFalse(cuts.can_inherit(self.state,1))
        self.right["chapter_start"]=False
        self.right["original_image_prompt"]="Cut to the distant roofs."
        self.assertFalse(cuts.can_inherit(self.state,1))

    def test_infer_light_cues_only_for_a_scripted_storm_on_the_same_surface(self):
        shots=[dict(id=str(i),duration=2,incoming=self.edge,outgoing=self.edge) for i in range(5)]
        state=dict(shots=shots,titles=[dict(start=6,end=7.75,look="ink"),dict(start=8,end=10,look="white")])
        shots[1]["image_prompt"]="Dark plaster wall."
        shots[2]["image_prompt"]="A shadow moves across the surface."
        self.assertEqual(story_rhythm.light_reveals(state),[])
        shots[1]["motion_prompt"]="Lightning illuminates the wall."
        events=story_rhythm.light_reveals(state)
        self.assertEqual([e["frame"] for e in events],[48,96,144,192])
        self.assertEqual([e["beat"] for e in events],["surface","projection","title","credit"])
        shots[2]["incoming"]=dict(location_id="other")
        self.assertEqual(story_rhythm.light_reveals(state),[])
        shots[2]["incoming"]=self.edge
        shots[3]["chapter_start"]=True
        self.assertEqual(story_rhythm.light_reveals(state),[])

    def test_no_reuse_of_manual_source_or_crossed_pair(self):
        self.right["keyframe"]={"sha256":"manual"}
        self.assertFalse(self.consider())
        self.right.pop("keyframe")
        self.book["endings"]["a"]["source"]="old"
        self.assertFalse(self.consider())
        self.worker.engine.survey_opening.assert_not_called()
