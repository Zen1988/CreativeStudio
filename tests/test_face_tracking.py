import unittest
from unittest.mock import Mock, patch

from studio import director, face_tracking, frame_review, saved_review, visual_review
from tests.test_frame_review import candidate, packet


class FaceTrackingTests(unittest.TestCase):
    def setUp(self):
        self.scan=candidate({},112)
        self.scan["spec"]["face_tracks"]={"a":"Lin","b":"Ho"}
        def visibility(rows):
            for n,row in rows.items():
                row["face_a"]="obscured" if 61<=int(n)<=72 else "visible"
                row["face_b"]="obscured" if 46<=int(n)<=55 else "visible"
        self.reply=packet(self.scan,visibility)

    def report(self):
        return frame_review.evaluate(self.scan,self.reply,"p")

    def test_two_actors_have_independent_reappearance_frames(self):
        tracks=self.report()["face_tracks"]
        self.assertEqual(tracks["a"]["returns"],[[60,73]])
        self.assertEqual(tracks["b"]["returns"],[[45,56]])
        self.assertTrue({60,73,76}.issubset(tracks["a"]["frames"]))
        self.assertTrue({45,56,59}.issubset(tracks["b"]["frames"]))
        del self.reply["windows"][9]["frames"]["73"]["face_a"]
        with self.assertRaises(ValueError):
            self.report()

    def test_visible_blur_also_samples_clear_frames_on_each_side(self):
        for n in range(37,41):
            self.reply["windows"][(n-1)//8]["frames"][str(n)]["face_a"]="distorted"
        self.assertTrue({34,43}.issubset(self.report()["face_tracks"]["a"]["frames"]))

    def test_retry_recovers_slots_from_same_pass_only(self):
        row=dict(id="a",stage="image",sha256="first",decision="pass",checks=dict(face_match="pass",
                 opening_face_a="pass"),reviewed_portraits={"a":"portrait"},face_identities={"a":"same"},face_slots={"a":1})
        take=dict(image=dict(path="x",sha256="first"),image_pass=True)
        state=dict(takes={"a":take},reviews=[row])
        face_tracking.restore(state,"a")
        self.assertEqual(face_tracking.appearances(take)["a"]["slot"],1)
        for variant in (dict(withdrawn=True),dict(sha256="other"),dict(decision="uncertain")):
            take["image"].pop("approved_faces",None)
            state["reviews"]=[dict(row,**variant)]
            face_tracking.restore(state,"a")
            self.assertFalse(face_tracking.appearances(take))

    def test_repeated_late_face_changes_keep_the_opening(self):
        take=dict(image_pass=True,image=dict(sha256="still"))
        rows=[dict(id="a",stage="video",decision="repair",sha256=k,guide_sha256="still",
                   checks=dict(face_continuity="fail"),frame_review=dict(sha256=k,frames=112,checked=112,
                   issues=dict(face_distortion=37),flagged=[37])) for k in ("first","second")]
        self.assertFalse(director.restage_repeated(dict(reviews=rows),dict(id="a"),take,"still"))
        self.assertTrue(take["image_pass"])
        rows[1]["frame_review"]["opening_fault"]=True
        self.assertTrue(director.restage_repeated(dict(reviews=rows),dict(id="a",image_prompt="street",motion_prompt="walk"),take,"still"))

    def test_one_warped_frame_blocks_even_when_general_issue_is_ok(self):
        self.reply["windows"][9]["frames"]["73"]["face_a"]="distorted"
        report=self.report()
        self.assertEqual(report["flagged"],[73])
        self.assertNotIn("confirm",report)
        result=frame_review.failure(report)
        self.assertIn("3.000s",result["evidence"])
        self.assertEqual(result["checks"]["facial_naturalness"],"fail")
        self.assertFalse(director.guide_failure(result))
        self.assertIn("portrait",director.repair_direction({},result))

    def test_second_actor_changes_identity_despite_stable_first_actor(self):
        assets={key:{"images":[{"role":"identity_photo","sha256":key}]} for key in ("a","b")}
        good=dict(eyes="Eyes remain evenly spaced.",contour="Jawline matches.",geometry="stable",identity="same")
        engine=Mock()
        engine.survey_face_track.side_effect=[good,dict(good,identity="different")]
        with patch.object(frame_review,"comparison_images",side_effect=lambda *args:(args[-1],args[-1])):
            result=face_tracking.compare(engine,{}, {},self.report(),assets)
        self.assertEqual(result["decision"],"repair")
        self.assertIn("Ho",result["evidence"])
        combined=face_tracking.combine(dict(checks={},decision="repair",evidence="Smear"),result)
        self.assertTrue(combined["evidence"].startswith("Identity mismatch reported for Ho."))
        self.assertEqual([call.args[3]["sha256"] for call in engine.survey_face_track.call_args_list],["a","b"])
        self.assertIn((73,73),engine.survey_face_track.call_args_list[0].args[4])

    def test_only_cleared_matching_stills_can_establish_appearance(self):
        review=dict(decision="pass",checks=dict(face_match="pass",opening_face_a="pass",text="not_applicable"),
                    reviewed_portraits={"a":"portrait"},face_identities={"a":"same"},face_slots={"a":2})
        take=dict(image=dict(path="x",sha256="first"),image_pass=True)
        face_tracking.remember(take,dict(review,decision="uncertain"))
        self.assertFalse(face_tracking.appearances(take))
        face_tracking.remember(take,dict(review,face_slots=dict(a=2,b=2)))
        self.assertFalse(face_tracking.appearances(take))
        face_tracking.remember(take,review)
        retry=dict(image=take["image"],image_pass=True)
        self.assertEqual(face_tracking.appearances(retry)["a"]["slot"],2)
        face_tracking.remember(retry,dict(review,decision="uncertain"))
        self.assertFalse(face_tracking.appearances(retry))
        self.assertEqual(face_tracking.appearances(take)["a"]["slot"],2)
        self.assertFalse(face_tracking.appearances(dict(take,image=dict(path="y",sha256="new"))))
        later=dict(image=dict(path="y",sha256="second"),image_pass=True,video_pass=True)
        face_tracking.remember(later,review)
        assets={"a":{"approved":{"images":[dict(sha256="portrait")]}}}
        state=dict(shots=[dict(id=i,incoming=dict(cast=["a"])) for i in range(3)],takes={0:take,1:later})
        self.assertFalse(face_tracking.earlier_faces(state,1,assets))
        take["video_pass"]=True
        self.assertEqual(face_tracking.earlier_faces(state,2,assets)["a"]["sha256"],"first")
        take["hold"]=True
        self.assertEqual(face_tracking.earlier_faces(state,2,assets)["a"]["sha256"],"second")

    def test_motion_must_match_both_portrait_and_cleared_opening(self):
        assets={key:{"images":[{"role":"identity_photo","sha256":key}]} for key in ("a","b")}
        anchors=dict(a=dict(slot=1,sha256="still",portrait="a"),b=dict(slot=2,sha256="still",portrait="obsolete"))
        good=dict(eyes="Evenly spaced.",contour="Same jaw.",identity="same",geometry="stable")
        for value,decision in (("different","repair"),("unclear","uncertain"),("same","pass"),(None,"uncertain")):
            engine=Mock()
            first=dict(good,continuity=value,continuity_evidence="At frame 73 the jaw is visible.") if value else good
            engine.survey_face_track.side_effect=[first,good]
            with patch.object(frame_review,"comparison_images",side_effect=lambda *args:(args[-1],args[-1])):
                result=face_tracking.compare(engine,{}, {},self.report(),assets,anchors)
            self.assertEqual(result["decision"],decision)
            a,b=engine.survey_face_track.call_args_list
            self.assertEqual(a.kwargs["anchor"],anchors["a"])
            self.assertNotIn("anchor",b.kwargs)
            self.assertEqual(result["face_verdicts"]["b"],"pass")

    def test_no_portrait_comparison_for_obscured_performer(self):
        for w in self.reply["windows"]:
            for row in w["frames"].values():
                row.update(face_a="obscured",face_b="obscured")
        self.assertEqual(face_tracking.compare(None,{}, {},self.report(),{}),{})

    def test_hand_fault_and_first_bad_face_never_skip_a_later_actor(self):
        assets={k:{"approved":{"images":[{"role":"identity_photo","sha256":k}]}} for k in ("a","b")}
        scan=self.report()
        scan.update(flagged=[50],issues={"hand_continuity":50},evidence="Grip changed",correction="Keep grip")
        engine=Mock()
        engine.survey_face_track.side_effect=[
            dict(eyes="eye split",contour="stable",geometry="distorted",identity="same"),
            dict(eyes="wide",contour="jaw shifted",geometry="stable",identity="different")]
        job={"id":"00000000-0000-0000-0000-000000000001","project_id":"project"}
        with patch.object(frame_review,"comparison_images",side_effect=lambda *args:(args[-1],args[-1])):
            result=director.review_candidate(engine,job,{},dict(assets=assets),dict(video={}),"video",None,scan)
        self.assertEqual(result["face_verdicts"],{"a":"fail","b":"fail"})
        self.assertEqual(result["checks"]["hand_continuity"],"fail")
        self.assertIn("Grip changed",result["evidence"])
        self.assertIn("jaw shifted",result["evidence"])
        fix=director.repair_direction({"image_prompt":"medium"},result)
        self.assertIn("Keep grip",fix)
        self.assertIn("portrait",fix)

    def test_small_background_face_checked_with_adjacent_frames(self):
        self.scan["spec"]["incidental_faces"]=True
        self.reply=packet(self.scan,lambda rows:[row.update(face_a="visible",face_b="visible",
                              other_faces="check" if n=="58" else "none_readable") for n,row in rows.items()])
        self.assertIn("other_faces",frame_review.fields(frame_review.frame_plan(self.scan)))
        engine=Mock()
        for status,flagged in (("distorted",[58]),("natural",[]),("unreadable",[]),("unclear",[58])):
            report=self.report()
            engine.survey_incidental.return_value={"58":dict(appearance=status,location_and_feature="left customer jaw")}
            with patch.object(frame_review,"comparison_images",side_effect=lambda *args:(args[-1],args[-1])):
                face_tracking.review_extras(engine,{}, {},self.reply,report)
            self.assertEqual([n for _,n in engine.survey_incidental.call_args.args[-1]],[57,58,59])
            self.assertEqual(report["flagged"],flagged)
            if flagged:
                self.assertIn("left customer jaw",report["evidence"])

    def test_missing_portrait_and_non_face_failure_both_survive(self):
        report=self.report()
        with patch.object(frame_review,"comparison_images",side_effect=lambda *args:(args[-1],args[-1])):
            comparison=face_tracking.compare(None,{}, {},report,{"a":{},"b":{}})
        result=face_tracking.combine(dict(decision="repair",checks={"cast":"fail"},evidence="Extra",
                                         correction="Keep two actors."),comparison)
        self.assertEqual(result["face_verdicts"],{"a":"uncertain","b":"uncertain"})
        self.assertEqual(result["decision"],"repair")
        self.assertEqual(result["checks"]["cast"],"fail")

    def test_visible_gaze_is_inconsistent_with_no_inspectable_faces(self):
        result=dict(checks={"facial_naturalness":"pass"},evidence="Stable.",
                    observation=dict(face_motion="not_visible",face_evidence="Frame 1: Man looks at woman."))
        visual_review.check_face_motion(result)
        self.assertEqual(result["checks"]["facial_naturalness"],"uncertain")

    def resolve(self,localization=None,**changes):
        engine=Mock()
        engine.locate_face_warp.return_value=localization or {}
        for n in range(12,17):
            self.reply["windows"][1]["frames"][str(n)]["face_a"]="distorted"
        result=dict(before="clear",after="same",local_deformation="absent",
                    frames={str(n):"directional_blur" for n in range(12,17)},
                    motion_evidence="Hand and sleeve smear in the direction of the gesture.",
                    landmark_evidence="The cheek contour follows the head without stretching.")
        result.update(changes)
        engine.survey_face_motion.return_value=result
        with patch.object(frame_review,"comparison_images",side_effect=lambda *args:(args[-1],args[-1])):
            return face_tracking.resolve_motion(engine,{"face_portraits":{"a":{"sha256":"ref"}}},
                                                {},self.scan,self.reply,"p",self.report())

    def test_short_blur_with_supporting_evidence_rechecks_every_frame(self):
        resolved=self.resolve()
        self.assertFalse(resolved["flagged"])
        self.assertEqual(resolved["motion_review"][0]["context"],[6,11,12,13,14,15,16,17,22])
        self.assertEqual(self.report()["flagged"],[12,13,14,15,16])
        self.assertEqual(resolved["face_tracks"]["a"]["returns"][0],[11,17])

    def test_one_warp_overrides_blur_even_if_the_eyes_recover(self):
        frames={str(n):"occlusion" for n in range(12,17)}
        frames["14"]="warped"
        localized=dict(first_warp="14",landmark="eye",observation="The eye slides relative to the nose.")
        for report in [self.resolve(frames=frames),self.resolve(after="changed"),
                       self.resolve(local_deformation="present",localization=localized)]:
            self.assertEqual(frame_review.failure(report)["decision"],"repair")
            self.assertEqual(report["motion_review"][0]["verdict"],"distortion")

    def test_missing_or_inconclusive_motion_evidence_cannot_approve(self):
        for report in [self.resolve(frames={"12":"occlusion"}),self.resolve(after="unclear"),
                       self.resolve(before="unclear"),self.resolve(landmark_evidence="")]:
            self.assertEqual(frame_review.failure(report)["decision"],"uncertain")

    def test_all_unclear_gets_one_independent_classification_first_followup(self):
        unclear=dict(before="unclear",after="unclear",local_deformation="unclear",
                     frames={str(n):"unclear" for n in range(12,17)})
        report=self.resolve(**unclear)
        self.assertIn("initial",report["motion_review"][0])
        self.assertTrue(report["motion_uncertain"])
        _,schema=face_tracking.motion_survey("Lin",[12,13],followup=True)
        self.assertEqual(schema["required"][:2],["before","frames"])
        self.assertFalse(saved_review.reviewed(dict(review_version=6,frame_review=report)))

    def test_motion_dispute_waits_for_inflight_render(self):
        row=dict(id="a",frame_review={"motion_uncertain":True,"motion_review":[{}]})
        state={"takes":{"b":{"image_pass":True}}}
        with patch.object(saved_review,"current_rejects",return_value=[(0,row)]):
            self.assertFalse(saved_review.review_queue(state,["b"]))
            state["takes"]["b"]["video"]={"sha256":"done"}
            self.assertEqual(saved_review.review_queue(state,["b"]),[(0,row)])
            row["id"]="b"
            self.assertFalse(saved_review.review_queue(state,["b"]))

    def test_exit_after_gesture_does_not_clear_other_defects(self):
        self.reply["windows"][1]["frames"]["13"]["issue"]="disconnected"
        resolved=self.resolve(after="exit")
        self.assertEqual(resolved["flagged"],[13])
        self.assertEqual(resolved["issues"],{"disconnected":13})

    def test_unlocalized_summary_contradicts_all_five_occlusion_labels(self):
        result=dict(frames={str(n):"occlusion" for n in range(12,17)},after="exit",
                    local_deformation="present")
        proof=dict(first_warp="none",landmark="none",observation="The hand covers the cheek while turning.")
        resolved=self.resolve(**result,localization=proof)
        self.assertEqual(resolved["flagged"],[])
        self.assertEqual(resolved["motion_review"][0]["localization"],proof)
        self.assertFalse(saved_review.reviewed(dict(review_version=7,frame_review=resolved)))
        for conflict in [{},dict(proof,first_warp="17"),dict(proof,landmark="eye"),dict(proof,first_warp="unclear")]:
            report=self.resolve(**result,localization=conflict)
            self.assertEqual(frame_review.failure(report)["decision"],"uncertain")

    def test_unbounded_or_sustained_distortion_keeps_original_veto(self):
        for fault in [[1],[112],list(range(4,19))]:
            self.assertEqual(list(face_tracking.motion_windows({"distorted":fault},112,24)),[])
        row={"frame_review":{"issues":{"face_distortion":12}},"review_version":5}
        self.assertFalse(saved_review.reviewed(row))
        self.assertTrue(saved_review.reviewed(dict(row,review_version=saved_review.REVIEW_VERSION)))
        self.assertTrue(saved_review.reviewed(dict(row,frame_review={})))
