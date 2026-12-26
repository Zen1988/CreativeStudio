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
        self.assertEqual(dispatch.group(self.state,{},None),["shot_001_ext1"])
        self.assertEqual([i for i,_ in director.work_order(self.state)],[1])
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
        self.assertEqual(dispatch.group(self.state,{},recover),["shot_001"])
        recover.assert_called_once()
        self.state.update(sequence_size=0,batch=[])
        self.takes["shot_001"]=dict(hold={"family":"image"})
        self.assertEqual(dispatch.group(self.state,{},None),["shot_003"])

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
