import unittest
from unittest.mock import Mock, patch

from studio import director, face_tracking, frame_review, visual_review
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
        self.assertEqual([call.args[3]["sha256"] for call in engine.survey_face_track.call_args_list],["a","b"])
        self.assertIn((73,73),engine.survey_face_track.call_args_list[0].args[4])

    def test_no_portrait_comparison_for_obscured_performer(self):
        for w in self.reply["windows"]:
            for row in w["frames"].values():
                row.update(face_a="obscured",face_b="obscured")
        self.assertEqual(face_tracking.compare(None,{}, {},self.report(),{}),{})

    def test_visible_gaze_is_inconsistent_with_no_inspectable_faces(self):
        result=dict(checks={"facial_naturalness":"pass"},evidence="Stable.",
                    observation=dict(face_motion="not_visible",face_evidence="Frame 1: Man looks at woman."))
        visual_review.check_face_motion(result)
        self.assertEqual(result["checks"]["facial_naturalness"],"uncertain")
