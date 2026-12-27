import unittest
from unittest.mock import patch,Mock

from studio import dispatch,director,physical_logic,local_repair,edit_continuity


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.shots=[dict(id=k,relation="new_scene",image_prompt="Wet alley",motion_prompt="Enter the alley")
                    for k in ("shot_001","shot_001_ext1","shot_002","shot_003")]
        self.state=dict(sequence_size=2,shots=self.shots,takes={},batch=[])
        self.takes=self.state["takes"]

    def test_extension_and_first_unfinished_take_control_both_queues(self):
        self.takes["shot_001"]=dict(video_pass=True)
        self.takes["shot_003"]=dict(priority=True,image={"path":"saved"})
        self.state["batch"]=["shot_003"]
        self.assertEqual(dispatch.planning_end(self.state),3)
        self.assertEqual(dispatch.group(self.state,{},None),["shot_001_ext1","shot_002"])
        self.assertEqual([i for i,_ in director.work_order(self.state)],[1,2])
        self.takes["shot_001_ext1"]=dict(video_pass=True)
        self.assertEqual(dispatch.sequence_status(self.state),dict(first=1,last=2,active="shot_002"))
        self.takes["shot_002"]=dict(hold={"family":"image"})
        self.assertEqual(dispatch.group(self.state,{},None),[])
        self.assertEqual(list(director.work_order(self.state)),[])
        self.takes["shot_002"]=dict(video_pass=True)
        self.assertEqual(dispatch.sequence_status(self.state),dict(first=3,last=3,active="shot_003"))
        self.assertEqual(dispatch.group(self.state,{},None),["shot_003"])

    def test_exit_reference_requires_approved_matching_empty_surface_and_failed_exit(self):
        a,b=self.shots[:2]
        for shot in (a,b):
            shot.update(incoming=dict(cast=[],location_id="x"),outgoing=dict(cast=[],location_id="x"),
                        image_prompt="Wet plaster wall with a crack",match_surface=True)
        self.state["production_bible"]=dict(joins={a["id"]:dict(next=b["id"],mode="same_view")})
        self.takes[a["id"]]=dict(motion_checks=dict(edit_exit="fail"))
        clip=dict(sha256="inspected")
        self.takes[b["id"]]=dict(video=clip,video_pass=True)
        self.assertIsNone(edit_continuity.exit_reference(self.state,0))
        with patch("studio.frame_review.passed",return_value=True):
            self.assertIs(edit_continuity.exit_reference(self.state,0),clip)
            b["incoming"]["cast"]=["actor"]
            self.assertIsNone(edit_continuity.exit_reference(self.state,0))
            b["incoming"]["cast"]=[]
            b["edit_reset"]=True
            self.assertIsNone(edit_continuity.exit_reference(self.state,0))

    def test_recovery_cannot_jump_to_a_later_render(self):
        self.takes["shot_001"]=dict(deferred={"family":"image"})
        self.takes["shot_003"]=dict(image={"path":"saved"})
        recover=Mock()
        self.assertCountEqual(dispatch.group(self.state,{},recover),["shot_001","shot_001_ext1","shot_002"])
        recover.assert_called_once()
        self.state.update(sequence_size=0,batch=[])
        self.takes["shot_001"]=dict(hold={"family":"image"})
        self.assertEqual(dispatch.group(self.state,{},None),["shot_003"])

    def test_held_shot_does_not_strand_an_approved_parent_or_cross_group(self):
        self.state.update(sequence_size=2,sequence_reviews=True)
        self.takes["shot_001"]=dict(hold=dict(family="image"))
        self.takes["shot_001_ext1"]=dict(video_pass=True,video=dict(sha256="a"))
        self.shots[2]["relation"]="continue"
        self.assertEqual(dispatch.group(self.state,{},None),["shot_002"])
        self.takes["shot_002"]=dict(video_pass=True,video=dict(sha256="b"))
        self.assertEqual(dispatch.group(self.state,{},None),[])
        self.takes["shot_001"]=dict(video_pass=True,video=dict(sha256="z"))
        self.assertEqual(dispatch.group(self.state,{},None),[])
        self.state["edits"]={"shot_001":dict(pair=["z","a"],decision="pass"),
                             "shot_001_ext1":dict(pair=["a","b"],decision="pass")}
        self.assertEqual(dispatch.group(self.state,{},None),["shot_003"])

    def test_same_view_and_continuation_wait_while_independent_set_is_ready(self):
        self.state["production_bible"]=dict(joins=dict(shot_001=dict(mode="same_view",next="shot_001_ext1")))
        self.assertEqual(dispatch.group(self.state,{},None),["shot_001","shot_002"])
        self.shots[2]["relation"]="continue"
        self.assertEqual(dispatch.group(self.state,{},None),["shot_001"])

    def test_opening_choices_keep_minor_repairs_and_charge_new_seeds(self):
        from studio import opening_candidates as choices
        image=dict(sha256="first",still_profile=dict(id="sdxl"),render_prompt="Alley",conditioning=dict(references=[]))
        t=dict(image=image)
        self.assertFalse(choices.begin(self.state,0,t,dict(opening_candidates=1),3))
        self.assertFalse(choices.begin(self.state,0,dict(image=dict(image,pending_repair=True)),{},3))
        self.assertTrue(choices.begin(self.state,0,t,dict(opening_candidates=3),2,reuse=True))
        pool=t["opening_pool"]
        self.assertEqual(dispatch.phase(t),1)
        pool["items"].extend([dict(image,sha256="second"),dict(image,sha256="third")])
        self.assertEqual(dispatch.phase(t),2)
        engine=Mock()
        engine.survey_opening.return_value=dict(A="Obscured foreground",B="Clear sightline",C="Too narrow",best="B",reason="Clear view into alley.")
        comparison,ranked=choices.rank(engine,{},self.state,0,pool["items"])
        choices.select(t,comparison,ranked)
        self.assertEqual(t["attempts"]["image"],1)
        self.assertEqual(t["image"]["sha256"],"second")
        self.assertFalse(choices.fallback(t,dict(checks=dict(opening_eyes_1="fail"))))
        self.assertEqual(t["image"]["sha256"],"second")
        self.assertTrue(choices.fallback(t,dict(checks=dict(framing="fail"))))
        self.assertEqual(t["image"]["sha256"],"first")
        self.assertFalse(choices.begin(self.state,0,t,{},3))
        self.assertTrue(choices.fallback(t,dict(checks=dict(setting="fail"))))
        last=dict(checks=dict(cast="fail"))
        self.assertFalse(choices.fallback(t,last))
        self.assertEqual(t["image"]["sha256"],"second")
        self.assertEqual(last["checks"],dict(framing="fail"))
        self.assertTrue(t["image"]["opening_selection"]["exhausted"])

    def test_frame_labels_are_not_evidence_for_a_pass_or_a_rejection(self):
        self.takes["shot_001"]=dict(video=dict(sha256="a"))
        self.takes["shot_001_ext1"]=dict(image=dict(sha256="b"))
        engine=Mock()
        for verdict in ("conflict","consistent"):
            first=dict(exit="A1/A2 (Outgoing)",entry="B (Incoming)",status=verdict)
            second=dict(outgoing_detail="Light on the right wall.",incoming_detail="Same wall at eye level.",
                        connection="The light stays on the right.",status="consistent")
            engine.survey_opening.side_effect=[first,second]
            with patch.object(edit_continuity.overlap,"pair",return_value=["frame1","frame2"]):
                checked=edit_continuity.opening_match(engine,{},self.state,1)
            self.assertEqual(checked["first"],first)
            self.assertEqual(checked["status"],"consistent")
        engine.survey_opening.side_effect=[first,dict(second,connection="A/B")]
        with patch.object(edit_continuity.overlap,"pair",return_value=["frame1","frame2"]):
            self.assertEqual(edit_continuity.opening_match(engine,{},self.state,1)["status"],"unclear")

    def test_visual_echo_across_locations_checks_the_cue_on_both_reads(self):
        self.takes["shot_001"]=dict(video=dict(sha256="a"))
        self.takes["shot_001_ext1"]=dict(image=dict(sha256="b"))
        self.state["production_bible"]=dict(joins=dict(shot_001=dict(
            mode="visual_echo",next="shot_001_ext1",bridge="Amber pools of light on the right")))
        engine=Mock()
        for relation in ("new_scene","continue"):
            self.shots[1]["relation"]=relation
            engine.survey_opening.reset_mock()
            engine.survey_opening.side_effect=[{},dict(outgoing_detail="Warm light on the right.",
                incoming_detail="The window is dark.",connection="No light carries across.",status="conflict")]
            with patch.object(edit_continuity.overlap,"pair",return_value=["frame1","frame2"]):
                checked=edit_continuity.opening_match(engine,{},self.state,1)
            self.assertEqual(checked["status"],"conflict")
            for call in engine.survey_opening.call_args_list:
                self.assertEqual("Different locations are intentional" in call.args[1],relation=="new_scene")

    def test_planned_time_jump_keeps_independent_reviewed_endpoints(self):
        a,b=self.shots[:2]
        a["motion_prompt"]="Fade the credits into black."
        b.update(edit_reset=True,image_prompt="Morning sunlight in the village.")
        before=self.takes[a["id"]]=dict(video_pass=True,video=dict(sha256="a"))
        after=self.takes[b["id"]]=dict(image_pass=True,image=dict(sha256="b"),notes="Keep the cup.")
        join=dict(next=b["id"],mode="time_jump",bridge="Cut directly to morning.")
        self.state["production_bible"]=dict(joins={a["id"]:join})
        engine=Mock()
        signature=edit_continuity.opening_signature(self.state,1,["a","b"])
        result=edit_continuity.opening_match(engine,{},self.state,1)
        self.assertEqual(result,dict(status="independent",connection=join["bridge"],mode="time_jump"))
        engine.survey_opening.assert_not_called()
        self.assertNotIn("video_pass",after)
        for obj,key,value in ((join,"mode","cause_effect"),(join,"next","other"),(after,"image_pass",False),
                              (before,"video_pass",False),(b,"edit_reset",False),(b,"relation","continue")):
            old=obj[key]
            obj[key]=value
            self.assertFalse(edit_continuity.opening_context(self.state,1)["independent"])
            self.assertNotEqual(edit_continuity.opening_signature(self.state,1,["a","b"]),signature)
            obj[key]=old

    def test_time_jump_skips_both_previous_reference_and_final_pair_review(self):
        from studio import opening_candidates
        a,b=self.shots[:2]
        b.update(edit_reset=True)
        self.state["production_bible"]=dict(joins={a["id"]:dict(next=b["id"],mode="time_jump")})
        self.takes[a["id"]]=dict(video_pass=True,video=dict(sha256="a"))
        self.takes[b["id"]]=dict(video_pass=True,video=dict(sha256="b"))
        self.assertEqual(list(edit_continuity.pending(self.state)),[])
        engine=Mock()
        engine.survey_opening.return_value=dict(A="First shot.",B="Second shot.",best="A",reason="Clearer view.")
        with patch.object(edit_continuity.overlap,"pair") as pair:
            opening_candidates.rank(engine,{},self.state,1,[dict(sha256="a"),dict(sha256="b")])
            pair.assert_not_called()
        self.assertFalse(edit_continuity.needs_source(self.state,1))
        b.pop("edit_reset")
        self.assertEqual(list(edit_continuity.pending(self.state)),[(0,["a","b"])])
        b["image_prompt"]="Next morning at home"
        self.assertFalse(list(edit_continuity.pending(self.state)))
        b["relation"]="continue"
        self.assertEqual(list(edit_continuity.pending(self.state)),[(0,["a","b"])])

    def test_unclear_with_evidence_gets_a_second_read_using_the_boundary_note(self):
        self.takes["shot_001"]=dict(video=dict(sha256="a"))
        self.takes["shot_001_ext1"]=dict(image=dict(sha256="b"),notes="Preserve the cup.",entry_notes="Match the street.")
        engine=Mock()
        engine.survey_opening.side_effect=[
            dict(exit="Fog over wet road.",entry="Sunlit wet road.",status="unclear"),
            dict(outgoing_detail="Fog over wet road.",incoming_detail="Sunlit wet road.",
                 connection="The wet alley suddenly changes location.",status="conflict")]
        with patch.object(edit_continuity.overlap,"pair",return_value=["a","b"]):
            result=edit_continuity.opening_match(engine,{},self.state,1)
        self.assertEqual(result["status"],"conflict")
        self.assertEqual(result["first"]["status"],"unclear")
        for call in engine.survey_opening.call_args_list:
            self.assertIn("Match the street.",call.args[1])
            self.assertNotIn("Preserve the cup.",call.args[1])

    def test_light_edit_uses_approved_source_and_only_an_independent_timeline(self):
        from studio import lantern_transition as light
        a,b=self.shots[:2]
        a.update(duration=4,image_prompt="Warm sunlight on the street")
        b.update(duration=6,image_prompt="Night in the village, carrying a lantern",chapter_start=True)
        self.assertEqual(dict(light.roles(self.state)),{a["id"]:"dusk",b["id"]:"lantern"})
        b["relation"]="continue"
        self.assertEqual(dict(light.roles(self.state)),{})
        take=dict(video_pass=True,video=dict(sha256="a"),lighting_edit=dict(source="a",sha256="b",role="dusk"))
        self.assertEqual(light.presentation(take,"dusk")["sha256"],"b")
        take["video"]["sha256"]="c"
        self.assertEqual(light.presentation(take,"dusk")["sha256"],"c")

    def test_profile_retry_waits_for_the_earlier_clip_and_a_matching_bible(self):
        from studio import saved_review
        a,b=self.shots[:2]
        b.update(asset_ids=["actor"])
        assets=dict(actor=dict(approved=dict(version=1)))
        self.takes[b["id"]]=dict(hold=dict(family="image"),
            image=dict(sha256="x",conditioning=dict(asset_versions=dict(actor=1))))
        row=dict(id=b["id"],stage="image",decision="uncertain",review_version=saved_review.REVIEW_VERSION,
                 sha256="x",checks=dict(face_match="pass",opening_eyes_1="uncertain"),face_identities=dict(actor="same"))
        self.state["reviews"]=[row]
        retry=lambda:saved_review.held_profile(self.state,{a["id"],b["id"]},assets)
        self.assertIsNone(retry())
        self.takes[a["id"]]=dict(video_pass=True)
        self.assertEqual(retry(),(1,row))
        assets["actor"]["approved"]["version"]=2
        self.assertIsNone(retry())
        assets["actor"]["approved"]["version"]=1
        row["checks"]["opening_face_actor"]="fail"
        self.assertIsNone(retry())

    def test_actual_final_frames_are_used_for_the_opening(self):
        self.takes["shot_001"]=dict(video=dict(sha256="a"))
        self.takes["shot_001_ext1"]=dict(image=dict(sha256="b"))
        engine=Mock()
        engine.survey_opening.return_value=dict(exit="Dark wall",entry="Same wall",status="consistent")
        with patch.object(edit_continuity.overlap,"pair",return_value=["next to last","last"]) as pair:
            outcome=edit_continuity.opening_match(engine,{},self.state,1)
        self.assertEqual(outcome["status"],"consistent")
        self.assertTrue(pair.call_args.args[-1])
        self.assertEqual(engine.survey_opening.call_args.args[-1],[("A1","next to last"),("A2","last"),("B",{"sha256":"b"})])


class TetherDecisionTests(unittest.TestCase):
    def setUp(self):
        self.assets=dict(d=dict(kind="character",name="Dog",design_spec=dict(species="dog")),
                         p=dict(kind="prop",name="chain",description="From collar to right post"))
        self.shot=dict(relation="new_scene",image_prompt="A dog wears a collar with a slack chain to the right post.",
                       motion_prompt="The chain lifts from the ground and becomes taut, head held steady.",
                       incoming=dict(cast=["d"]),outgoing=dict(cast=["d"]))

    def test_animal_recheck_compares_both_approved_views_and_keeps_other_failures(self):
        from studio import evidence_review
        class Reviewer:
            survey_opening=Mock(return_value=dict(reference_features="Tan coat with a dark muzzle.",
                candidate_features="Warm tan coat and dark muzzle.",
                comparison="The ears, muzzle and build agree.",identity="same"))
        engine=Reviewer()
        refs=[("identity_photo",{"sha256":"a"}),("full_body_profile",{"sha256":"b"})]
        candidate=("Candidate image",{"sha256":"c"})
        checks=dict(identity="fail",animal_match="uncertain",anatomy="fail")
        def check():
            return evidence_review.group(engine,{},[candidate],dict(required_animals=["Dog"]),
                                         checks,{},"",list(checks),refs)
        self.assertEqual(check()[0]["subject"],"animal")
        self.assertEqual([r["sha256"] for _,r in engine.survey_opening.call_args.args[-1]],["a","b","c"])
        self.assertEqual(checks,dict(identity="pass",animal_match="pass",anatomy="fail"))
        checks.update(identity="fail",animal_match="fail")
        engine.survey_opening.return_value.update(identity="different",comparison="The muzzle is white and the ear shape differs.")
        check()
        self.assertEqual(checks["identity"],"fail")
        engine.survey_opening.return_value.update(identity="same",comparison="same")
        check()
        self.assertEqual(checks["animal_match"],"uncertain")

    def test_tension_is_not_a_pickup_by_a_hand(self):
        plan=physical_logic.resolve(self.shot,self.assets,{})
        self.assertEqual(plan["props"],{})
        self.assertTrue(plan["tether"]["opening_slack"])
        self.shot["motion_prompt"]="A handler picks up the chain with his right hand."
        self.assertEqual(physical_logic.resolve(self.shot,self.assets,{})["props"]["p"]["mode"],"pickup")

    def test_tether_uncertainty_keeps_the_image_while_real_cast_failure_does_not(self):
        checks=dict.fromkeys(["identity","cast","framing","anatomy","setting","animal_match"],"pass")
        checks.update(physical_evidence="fail",tether_slack="uncertain")
        self.assertTrue(local_repair.retain_tether(self.shot,self.assets,dict(checks=checks)))
        checks.update(tether_slack="pass",scene_surroundings="fail",scene_lighting="fail")
        self.assertTrue(local_repair.retain_tether(self.shot,self.assets,dict(checks=checks)))
        for k in ("animal_match","identity","cast","framing","setting"):
            self.assertFalse(local_repair.retain_tether(self.shot,self.assets,dict(checks={**checks,k:"fail"})))

    def test_recheck_only_replaces_the_tether_observation(self):
        engine=Mock()
        engine.survey_opening.return_value=dict(near="fastened",far="right_post",span="continuous",curve="slack",
          collar_detail="Clasp at right.",post_detail="Ring on right post.",span_detail="Unbroken links.",curve_detail="Slack below both ends.")
        plan=physical_logic.resolve(self.shot,self.assets,{})
        report=physical_logic.recheck_tether(engine,{},[("Candidate image",{})],plan,{"other":"failed"})
        self.assertEqual(report["other"],"failed")
        self.assertEqual(physical_logic.verify(plan,report,1,False)[0],"pass")
        prior=dict(tether=dict(frame_1=dict(near="fastened",far="right_post",span="floating",evidence="Visible collar and right post")))
        engine.survey_opening.return_value.update(near="unclear",far="unclear")
        checked=physical_logic.recheck_tether(engine,{},[("Candidate image",{})],plan,prior)
        self.assertEqual(physical_logic.verify(plan,checked,1,False)[0],"pass")
        engine.survey_opening.return_value["span"]="gap"
        report=physical_logic.recheck_tether(engine,{},[("Candidate image",{})],plan,{})
        self.assertEqual(physical_logic.verify(plan,report,1,False)[0],"fail")
