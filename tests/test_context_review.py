import unittest
from unittest.mock import patch

from studio import director, edit_continuity, frame_review, saved_review, staging, visual_review
from tests.test_frame_review import candidate, packet
from tests.test_hand_continuity import evaluate


class ContextTests(unittest.TestCase):
    def blanket(self):
        scan = candidate({},16)
        reply = packet(scan)
        for window in reply["windows"]:
            for row in window["frames"].values():
                row["issue"] = "identity_drift"
        return frame_review.evaluate(scan,reply,"p")

    def test_baseline_to_last_frame_needs_explicit_second_evidence(self):
        report = self.blanket()
        video = {"sha256":"abc","frame_review":report}
        self.assertFalse(frame_review.passed(video))
        self.assertEqual(report["confirm"],{"identity_drift":1})
        outcome = {"decision":"pass","checks":{"confirm_identity_drift":"pass"}}
        with self.assertRaises(ValueError):
            frame_review.settle(report,outcome)
        self.assertFalse(frame_review.passed(video))
        outcome["findings"] = {"confirm_identity_drift":"Matching outline and costume, face concealed throughout."}
        frame_review.settle(report,outcome)
        self.assertTrue(frame_review.passed(video))
        self.assertEqual(report["suspected"],list(range(1,17)))
        report.pop("resolved")
        self.assertFalse(frame_review.passed(video))

    def test_local_flash_or_chain_break_still_vetoes_whole_take(self):
        for issue in ("lighting","identity_drift","face_exposed","appeared","unclear"):
            scan = candidate({})
            report = frame_review.evaluate(scan,packet(scan,lambda rows:rows["5"].update(issue=issue)),"p")
            self.assertNotIn("confirm",report)
        scan = candidate({"tether":{"side":"left","name":"chain","taut":True}},16)
        def damage(rows):
            for row in rows.values():
                row["issue"]="freeze"
            rows["9"]["span"]="gap"
        result = frame_review.evaluate(scan,packet(scan,damage),"p")
        self.assertNotIn("confirm",result)
        with patch.object(director,"check_take",side_effect=AssertionError):
            outcome = director.review_candidate(None,None,None,None,None,"video",None,result)
        self.assertEqual(outcome["decision"],"repair")

    def test_incidental_surfaces_need_wrist_comparison_and_ambiguity_cannot_pass(self):
        report = evaluate("She sits.",["left_surface"]*8+["right_surface"]*8)
        self.assertEqual(report["contact_frames"],[9])
        points = frame_review.comparison_frames({"count":16},report)
        self.assertIn(8,points)
        self.assertIn(9,points)
        spec = {"compare_frames":{"source":points,"contacts":[9],"issues":report["confirm"]}}
        self.assertIn("confirm_hand_continuity",visual_review.instructions(spec,True))
        verdict = frame_review.settle(report,{"decision":"uncertain","checks":{"confirm_hand_continuity":"uncertain"}})
        self.assertEqual(verdict["checks"]["hand_continuity"],"uncertain")
        self.assertTrue(report["flagged"])
        self.assertNotIn("confirm",evaluate("Right hand covers nose.",["right_face"]*8+["left_face"]*8))

    def test_authored_positions_outrank_prior_insert_cached_cue_and_kept_pose(self):
        shot = dict(id="b",image_prompt="陶铁在左，空椅和热咖啡占右半。冷光斜穿桌面。",motion_prompt="He sits.")
        wrong = "The mug sits on the left. He lowers his left hand."
        state = {"shots":[{"id":"a"},shot],"edit_plans":{"a":{"kind":"same space","entry":wrong}}}
        entry = edit_continuity.boundary_cues(state,1)[0]
        self.assertIn("热咖啡占右半",entry)
        self.assertIn("left hand",entry)
        self.assertNotIn("on the left",entry)
        saved = staging.protect_layout(shot,{"opening":wrong,"framing":"Medium. Cup on the left. 35mm."})
        self.assertNotIn("on the left",str(saved))
        self.assertIn("35mm",saved["framing"])
        self.assertEqual(edit_continuity.layout_cue({"image_prompt":"She raises her right hand."},wrong),wrong)
        self.assertEqual(state["edit_plans"]["a"]["entry"],wrong)

    def test_saved_take_recheck_is_idempotent_with_history_and_cut_screening(self):
        report = self.blanket()
        report.pop("context_review")
        row = dict(id="s",stage="video",attempt=2,decision="repair",sha256="abc",
                   checks={"frame_continuity":"fail"},frame_review=report)
        state = {"shots":[{"id":"s","relation":"new_scene"}],"reviews":[row],
                 "takes":{"s":{"audio":{"name":"saved"},"deferred":{"family":"video"}}}}
        self.assertEqual(list(saved_review.pending(state)),[(0,row)])
        video = {"sha256":"abc","frame_review":self.blanket()}
        outcome = dict(decision="pass",checks={"confirm_identity_drift":"pass"},
                       findings={"confirm_identity_drift":"Silhouette holds."})
        with self.assertRaises(ValueError):
            director.apply_recheck(state,row,{"video":video},outcome,{})
        frame_review.settle(video["frame_review"],outcome)
        director.apply_recheck(state,row,{"video":video},outcome,{})
        self.assertFalse(list(saved_review.pending(state)))
        self.assertEqual(row["attempt"],2)
        self.assertEqual(row["recheck"]["original"]["decision"],"repair")
        self.assertTrue(state["takes"]["s"]["video_pass"])
        self.assertEqual(state["screen_next"],"s")
