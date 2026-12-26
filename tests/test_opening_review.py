import unittest
from unittest.mock import Mock, patch

from studio import director, opening_review, repair_memory, shot_conditioning, visual_review


class OpeningTests(unittest.TestCase):
    def setUp(self):
        self.shot = dict(id="s", relation="new_scene", asset_ids=["a","b"],
                         image_prompt="Ana reaches for the cup. Ben hands the cup to Ana.",
                         motion_prompt="Ana reaches, then walks left.",
                         incoming={"cast":["a","b"]},outgoing={"cast":["a","b"]})
        self.assets = {k:dict(name=name,images=[dict(role="identity_photo",sha256=k)])
                       for k,name in zip("ab",["Ana","Ben"])}
        self.spec = {"face_references":["Ana","Ben"]}
        self.face = dict(identity="same",geometry="natural",eyes="wide set",contour="oval chin",position="1",
                         gaze="motivated",target_evidence="eyes down at cup",integration="natural",light_evidence="soft left light on neck and cheek",
                         age="consistent",age_evidence="similar skin and contours",alignment="coherent")
        self.pose = dict(readiness="ready",support="Ben holds cup",path="left exit free",possession="giver_only",
                         hand_pose="plausible",grip_evidence="neutral wrist, relaxed fingers",
                         hand_scale="proportional",scale_evidence="palm in scale with own forearm",
                         receiver_body="oriented",body_evidence="chest turned three quarters toward Ben",
                         receiver_attention="object",attention_evidence="chin and eyes angle down to cup",
                         receiver_fingers="visible_gap",other_faces="none_readable",background_detail="empty lane")

    def review(self,*replies):
        engine = Mock()
        engine.survey_opening.side_effect = [*replies,replies[-1]] if replies else []
        result = dict(decision="pass",checks={"face_match":"pass"})
        opening_review.check(engine,{},self.shot,self.assets,list(self.assets),self.spec,{},result)
        self.calls = engine.survey_opening.call_args_list
        return result

    def test_each_person_has_a_separate_comparison(self):
        result = self.review(self.face,dict(self.face,position="2",identity="different"),self.pose)
        self.assertEqual([c.args[3][0][1]["sha256"] for c in self.calls[:2]],["a","b"])
        self.assertEqual(result["decision"],"repair")
        self.assertEqual(result["checks"]["opening_face_a"],"pass")
        self.assertEqual(result["checks"]["opening_face_b"],"fail")
        self.assertIn("Ben",director.repair_direction(self.shot,result))

    def test_no_double_counting_or_missing_evidence(self):
        for other in (self.face, dict(self.face,position="2",eyes="none")):
            self.assertEqual(self.review(self.face,other,self.pose)["decision"],"uncertain")
        self.assertEqual(self.review(self.face,dict(self.face,position="2"),self.pose)["decision"],"pass")

    def test_portrait_match_cannot_override_eyes_age_or_build(self):
        self.assets["a"]["images"].append(dict(role="full_body_front",sha256="body"))
        self.spec["face_references"]=["Ana"]
        face=dict(self.face,build="consistent",build_evidence="shoulders proportionate")
        for fault in (dict(age="older"),dict(alignment="misaligned"),dict(build="different"),
                      dict(gaze="wrong_target"),dict(integration="composited")):
            self.assertEqual(self.review(dict(face,**fault),self.pose)["decision"],"repair")
            self.assertEqual(self.calls[0].args[3][1][1]["sha256"],"body")
        self.assertEqual(self.review(face,self.pose)["decision"],"pass")

    def test_likeness_survives_a_gaze_correction(self):
        self.spec["face_references"]=["Ana"]
        face=dict(self.face,gaze="wrong_target",target_evidence="looks at camera instead of cup")
        result=self.review(face,self.pose)
        self.assertEqual(result["decision"],"repair")
        self.assertEqual(result["checks"]["opening_face_a"],"pass")
        self.assertEqual(result["checks"]["face_match"],"pass")
        self.assertEqual(result["checks"]["opening_gaze_a"],"fail")
        self.assertIn("Hairstyle",self.calls[0].args[1])
        correction=director.primary_correction(self.shot,result)
        self.assertIn("Preserve the matching face",correction)
        self.assertNotIn("jaw",correction)
        mismatch=self.review(dict(self.face,identity="different"),self.pose)
        self.assertEqual(mismatch["checks"]["face_match"],"fail")
        self.assertEqual(mismatch["checks"]["opening_gaze_a"],"pass")

    def test_length_is_separate_from_style_and_identity(self):
        self.spec["face_references"]=["Ana"]
        for state,reason in [("plausible","long hair gathered into a bun"),("hidden","ends outside crop"),
                             ("scripted","haircut in scene")]:
            result=self.review(dict(self.face,hair_length=state,hair_evidence=reason),self.pose)
            self.assertEqual(result["decision"],"pass")
            self.assertEqual(result["checks"]["opening_hair_a"],"pass")
        for reason in ("visible waist length becomes a buzz cut","buzz cut becomes waist length"):
            result=self.review(dict(self.face,hair_length="changed",hair_evidence=reason),self.pose)
            self.assertEqual(result["decision"],"repair")
            self.assertEqual(result["checks"]["face_match"],"pass")
            self.assertEqual(result["checks"]["opening_hair_a"],"fail")
            self.assertIn("hair length",director.primary_correction(self.shot,result))
            self.assertNotIn("jaw",result["correction"])
        result=self.review(dict(self.face,hair_length="changed",hair_evidence="unclear"),self.pose)
        self.assertEqual(result["decision"],"uncertain")

    def test_visibility_and_pose(self):
        self.spec["face_references"]=["Ana"]
        for fault in (dict(readiness="blocked"),dict(possession="shared"),dict(possession="duplicate"),dict(receiver_fingers="touching")):
            result = self.review(self.face,dict(self.pose,**fault))
            self.assertEqual(len(self.calls),3)
            self.assertNotIn("Ana",self.calls[1].args[1])
            self.assertNotIn("walks left",self.calls[1].args[1])
            self.assertEqual(result["checks"]["opening_pose"],"fail")
        self.spec["concealed_face"]=True
        self.assertEqual(self.review(dict(self.pose,possession="unclear"))["decision"],"uncertain")
        self.assertEqual(len(self.calls),2)

    def test_script_cannot_override_observed_contact(self):
        self.spec["concealed_face"]=True
        result=self.review(dict(self.pose,receiver_fingers="touching"),self.pose)
        self.assertEqual(result["checks"]["opening_pose"],"fail")
        self.assertIn("touching",result["evidence"])

    def test_looking_down_at_the_object_requires_a_coherent_turn_and_proportional_hands(self):
        self.spec["face_references"]=["Ana"]
        self.assertEqual(self.review(self.face,self.pose)["decision"],"pass")
        for field,value,key in [("receiver_body","arm_only","turn"),("hand_scale","oversized","hand_scale"),
                                ("receiver_attention","elsewhere","attention")]:
            verdict=self.review(self.face,{**self.pose,field:value},self.pose)
            self.assertEqual(verdict["checks"]["opening_"+key],"fail")
            self.assertEqual(verdict["decision"],"repair")
            self.assertIn(verdict["correction"],director.primary_correction(self.shot,verdict))
        self.assertEqual(self.review(self.face,dict(self.pose,receiver_body="unclear"))["decision"],"uncertain")

    def test_turn_precedes_grip_but_never_overrides_the_script(self):
        opening,motion=opening_review.cues(self.shot)
        self.assertIn("already angled",opening)
        self.assertIn("Only then pivot",motion)
        self.shot["original_image_prompt"]="Ana looks at the exit while accepting a cup."
        self.assertEqual(opening_review.exchange(self.shot),[opening_review.TURN])
        self.shot["face_policy"]={"a":{"mode":"hidden"}}
        self.assertEqual(opening_review.exchange(self.shot),[])
        self.shot["face_policy"]={}
        self.shot["original_image_prompt"]="Without turning Ana accepts a cup."
        self.assertEqual(opening_review.exchange(self.shot),[])

    def test_readable_customer_is_checked_even_without_a_portrait(self):
        result=self.review(self.face,dict(self.face,position="2"),
                           dict(self.pose,other_faces="distorted",background_detail="customer with split mouth"))
        self.assertEqual(result["checks"]["incidental_face"],"fail")
        self.assertIn("customer",result["evidence"])

    def test_bad_right_eye_and_impossible_hand_both_recorded(self):
        self.spec["face_references"]=["Ana"]
        eyes={"1":dict(left="natural",right="malformed",evidence="iris fused into eyelid")}
        with patch.object(opening_review,"eye_details",return_value=[("Detail 1",{})]):
            result=self.review(self.face,eyes,dict(self.pose,hand_pose="unnatural",grip_evidence="twisted wrist"))
        self.assertEqual(result["checks"]["opening_eyes_1"],"fail")
        self.assertEqual(result["checks"]["opening_grip"],"fail")
        self.assertIn("right malformed",result["evidence"])
        self.assertIn("twisted wrist",result["evidence"])

    def test_separate_evidence_required_for_each_eye(self):
        pair=dict(left="natural",right="natural",left_detail="Grey iris, dark defined pupil.")
        self.assertEqual(opening_review.eye_verdict(pair),"uncertain")
        pair.update(right_detail="Dark iris, distinct pupil.")
        self.assertEqual(opening_review.eye_verdict(pair),"pass")
        pair.update(left_detail="A grey smear replaces a missing pupil.")
        self.assertEqual(opening_review.eye_verdict(pair),"uncertain")
        pair.update(left="malformed")
        self.assertEqual(opening_review.eye_verdict(pair),"fail")
        pair.update(left="obscured",left_detail="Hidden by a profile turn.")
        self.assertEqual(opening_review.eye_verdict(pair),"pass")

    def test_eye_review_cannot_repeat_one_actors_result_for_the_cast(self):
        engine=Mock()
        pair=dict(left="natural",right="natural",left_detail="Dark pupil.",right_detail="Defined iris.")
        engine.survey_opening.side_effect=[{"1":pair},{"2":dict(pair,right="malformed")}]
        result=dict(checks={},findings={})
        with patch.object(opening_review,"eye_details",return_value=[("Detail 1",{}),("Detail 2",{})]):
            opening_review.check_eyes(engine,{}, {},result,[])
        self.assertEqual(result["checks"],dict(opening_eyes_1="pass",opening_eyes_2="fail"))
        self.assertEqual([c.args[3][0][0] for c in engine.survey_opening.call_args_list],["Detail 1","Detail 2"])

    def test_customer_rejection_survives_an_identical_rerender(self):
        take=dict(image={"sha256":"old"},rejected_portraits=["old"])
        result=director.check_take(None,{},self.shot,{},take,"image",None)
        self.assertEqual(result["checks"]["face_match"],"fail")

    def test_height_gap_from_bible_and_unmeasurable_crops(self):
        self.assets["a"].update(kind="character",description="成年助理，约 164 厘米。")
        self.assets["b"].update(kind="character",description="Detective",design_spec={"height":"1.73 m"})
        cue=shot_conditioning.relative_height(self.shot,self.assets)
        self.assertIn("Ana 164 cm, Ben 173 cm (difference 9 cm)",cue)
        self.assertTrue(visual_review.build_problem({"relative_height":"fail"}))
        self.assertFalse(visual_review.build_problem({"relative_height":"not_applicable"}))
        self.assets["b"].update(description="Holds a 110 cm umbrella",design_spec={})
        self.assertFalse(shot_conditioning.relative_height(self.shot,self.assets))

    def test_image_does_not_get_departure_or_portrait_gaze(self):
        for actor in self.assets.values():
            actor.update(kind="character",description="Adult. Visible reference details (written direction takes priority): looks away")
        shot=dict(self.shot,director_opening=True)
        prompt,refs=shot_conditioning.image_inputs(shot,self.assets,"natural")
        self.assertNotIn("looks away",prompt)
        self.assertNotIn("Complete the handoff",prompt)
        self.assertIn("opening instant",prompt)
        self.assertEqual(len(refs),2)
        self.assertIn("Complete the handoff",shot_conditioning.constraints(shot,self.assets,True))

    def test_intentional_shared_grip_and_overlap(self):
        self.shot["image_prompt"]+=" Both already hold it."
        self.assertFalse(opening_review.precontact(self.shot))
        self.shot["relation"]="continue"
        self.spec["concealed_face"]=True
        self.assertEqual(self.review()["decision"],"pass")
        self.assertFalse(self.calls)

    def row(self,digest,issue="face_continuity",guide="still"):
        return dict(id="s",stage="video",decision="repair",sha256=digest,guide_sha256=guide,checks={issue:"fail"})

    def test_distinct_failures_on_exact_source(self):
        first=self.row("a")
        for other in (first, self.row("b",guide="other"), dict(self.row("b"),id="other"),
                      dict(self.row("b"),decision="uncertain"), self.row("b","hand_continuity"),
                      dict(self.row("b"),decision="pass"), self.row("b","camera_motion")):
            self.assertFalse(repair_memory.repeated_setup({"reviews":[first,other]},"s","still"))
        mixed = [first,self.row("b","hand_continuity"),self.row("c","action_completion")]
        self.assertEqual(repair_memory.repeated_setup({"reviews":mixed},"s","still")["renders"],["a","b","c"])

    def test_retire_on_recheck_without_resurrecting_the_guide(self):
        rows = [dict(id="s",stage="image",sha256="still",decision="pass"), self.row("a"), self.row("b")]
        take = dict(image_pass=True,image={"sha256":"still"},rejected={"sha256":"b"},audio="song",
                    shooting_plan={"light":"soft","opening":"bad"},attempts={"video":2})
        state = dict(reviews=rows,takes={"s":take})
        self.assertFalse(director.restage_repeated(state,dict(self.shot,relation="continue"),take,"still"))
        candidate=dict(take,video=take["rejected"])
        director.apply_recheck(state,rows[-1],candidate,dict(decision="repair",checks={"face_continuity":"fail"},
                               evidence="warped",correction="shift"),self.shot)
        self.assertIn("withdrawn",rows[0])
        self.assertNotIn("image_pass",take)
        self.assertNotIn("image",take)
        self.assertEqual(take["preserve"],{"light":"soft"})
        self.assertEqual(take["attempts"]["video"],2)
        self.assertEqual(take["audio"],"song")
        self.assertIn("Ease head turns",opening_review.cues(self.shot,take["restage"])[1])
        duplicate = dict(take,image={"sha256":"still"})
        self.assertEqual(director.check_take(None,{},self.shot,{},duplicate,"image",None)["decision"],"repair")
