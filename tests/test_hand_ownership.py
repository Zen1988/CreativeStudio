import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

from studio import frame_review, hand_ownership as owners, saved_review
from tests.test_hand_continuity import observe


def body(x,r):
    return {"box":[x,20,r,80]}


class OwnershipTests(unittest.TestCase):
    def test_disputed_presence_requires_frame_evidence_and_reliable_wrist_hints(self):
        engine=Mock()
        engine.survey_hands.return_value=dict(left="hidden",right="unclear",evidence="Sleeve at edge")
        body=dict(points=[[10,30]]*10+[[37,99]],scores=[1]*10+[8])
        job=dict(hand_appearance={"a":{"name":"Lin"}})
        pair,proof=owners.inspect_presence(engine,job,"a",29,body,"frame29","crop29")
        _,prompt,_,images=engine.survey_hands.call_args.args
        self.assertEqual(images,[("Full frame","frame29"),("Actor detail","crop29")])
        self.assertIn("[37, 99]",prompt)
        self.assertNotIn("[10, 30]",prompt)
        self.assertIn("unclear",pair.values())
        self.assertEqual(proof,"Sleeve at edge")

    def test_side_slots_keep_both_objects_and_an_idle_assistant_hand(self):
        def pair(left,right):
            return owners.hand_pair(dict(presence="present",left=left,right=right),True)
        self.assertEqual(pair("holding","holding"),dict(active="left_holding",second="right_holding"))
        self.assertEqual(pair("idle","holding"),dict(active="right_holding",second="idle"))
        self.assertEqual(pair("unclear","face"),dict(active="right_face",second="unclear"))

    def test_reverse_wardrobe_check_needs_distinct_matches_and_no_conflict(self):
        engine=Mock()
        actors={"a":"Lin","b":"Wu"}
        job=dict(hand_appearance={"a":{"name":"Lin","outfit":"white shirt"},
                                  "b":{"name":"Wu","outfit":"navy coat"}})
        crops=[("Body 0",{}),("Body 1",{})]
        engine.survey_hands.return_value={"Body 0":"Wu","Body 1":"Lin","evidence":"Navy and white"}
        def result(a="unclear"):
            return owners.match_outfits(engine,job,actors,crops,dict(a=a,b="unclear"))
        self.assertEqual(result(),dict(a="1",b="0"))
        self.assertEqual(engine.survey_hands.call_args.args[-1],crops)
        self.assertFalse(result("0"))
        engine.survey_hands.return_value["Body 0"]="Lin"
        self.assertFalse(result())
        job["hand_appearance"]["b"]["outfit"]="white shirt"
        self.assertFalse(result())
        self.assertEqual(engine.survey_hands.call_count,3)

    def test_follow_people_across_detection_reordering_and_exit(self):
        a,b=body(10,40),body(66,95)
        sequence=[[b,a],[a,body(75,100)],[body(84,100),a],[a]]
        tracks=owners.paths(sequence,100,100)
        self.assertEqual(tracks[0],[a]*4)
        self.assertEqual(tracks[1][-1],None)
        self.assertFalse(owners.paths(sequence+[[a,b]],100,100))
        self.assertFalse(owners.paths([[a,b]]*3+[[a]],100,100))
        self.assertFalse(owners.paths([[a,b],[body(7,35),body(15,45)]],100,100))

    def test_duplicate_identity_mapping_is_not_a_track(self):
        engine=Mock()
        engine.survey_hands.return_value=dict(a="1",b="1",evidence="same shirt")
        with patch.object(owners.wrist_pose,"load_people",return_value=lambda *_:[body(10,40),body(66,95)]), \
                patch.object(frame_review,"decode",return_value=[(1,b"")]),patch.object(owners,"crop"):
            self.assertFalse(owners.bind(engine,dict(face_portraits=dict(a={},b={}),hand_appearance={}),
                                         dict(width=100,height=100),dict(a="Lin",b="Wu"),None))

    def resolve(self,switch=False,tracked=True):
        names=dict(a="Lin",b="Wu")
        scan,reply=observe("Walk.",["left_face"]*8+["right_face"]*2,actors=names)
        original=deepcopy(reply)
        engine=Mock()
        def survey(job,prompt,schema,images):
            a="Lin" in prompt
            frames={}
            for label,_ in images[1:]:
                n=int(label.split()[-1])
                if a:
                    self.assertTrue(n<=3 or not tracked)
                left,right=("hidden","face") if switch and n>=9 else ("face","hidden")
                frames[str(n)]=dict(presence="out" if a and n>3 else "present",
                                    left=left,right=right)
            return dict(evidence="Independent sleeve check",frames=frames)
        engine.survey_hands.side_effect=survey
        tracks=dict(a=[body(66,95)]*3+[None]*7,b=[body(10,40)]*10) if tracked else {}
        with patch.object(owners,"bind",return_value=tracks),patch.object(owners,"crop"), \
                patch.object(frame_review,"decode",return_value=enumerate([b""]*10,1)):
            updated,audit=owners.resolve(engine,dict(face_portraits=names,hand_appearance=names),
                                         scan,reply,frame_review.evaluate(scan,reply,"p"))
        self.assertEqual(original,reply)
        return frame_review.evaluate(scan,updated,"p"),audit

    def test_exit_clears_only_departed_actors_carry(self):
        report,audit=self.resolve()
        self.assertEqual(audit["actors"]["a"]["exit_frame"],4)
        self.assertEqual(report["hand_end"],{"b":{"face":"left"}})
        self.assertFalse(report["flagged"])

    def test_remaining_actors_switch_still_fails(self):
        report,audit=self.resolve(switch=True)
        self.assertEqual(report["issues"]["hand_continuity"],9)
        self.assertIn("Wu",report["evidence"])
        self.assertNotIn("Lin",report["evidence"])

    def test_visual_fallback_does_not_assert_a_confirmed_exit(self):
        report,audit=self.resolve(tracked=False)
        self.assertIsNone(audit["actors"]["a"]["exit_frame"])
        self.assertFalse(report["flagged"])

    def test_only_disputed_v8_hands_need_a_new_review(self):
        self.assertTrue(saved_review.reviewed({"review_version":8}))
        self.assertFalse(saved_review.reviewed(dict(review_version=8,
                                                    frame_review={"issues":{"hand_continuity":57}})))

    def test_uncertain_motion_cannot_clear_a_confirmed_switch(self):
        report=dict(flagged=[12],motion_uncertain=True,issues={"face_distortion":12,"hand_continuity":12},
                    evidence="Comparison needed",correction="Keep gestures legible")
        self.assertEqual(frame_review.failure(report)["decision"],"repair")
        self.assertEqual(frame_review.failure(dict(report,hand_uncertain=True))["decision"],"uncertain")
