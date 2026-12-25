import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

from studio import (contracts, director, edit_continuity as cuts, film_edit,
                    frame_review, physical_logic as logic, saved_review, shot_conditioning)
from tests.test_hand_continuity import observe


class ContinuityRechecks(unittest.TestCase):
    def test_held_object_without_holder_needs_an_independent_consistent_reading(self):
        from studio.image_review_worker import physical_survey
        plan={"actors":{"a":"Lin"},"stop":False,"props":{"p":dict(
            name="Key",mode="hold",first="hand",last="hand",holder="a",recipient="a")}}
        def reading(hand,who):
            return {"p":{"frame_1":dict(evidence="Fingers close around key.",support=hand,holder=who)}}
        for side,expected in [("right_hand","pass"),("left_hand","uncertain")]:
            with patch("studio.image_review_worker.review_json",side_effect=[
                    reading("right_hand","none"),reading(side,"a")]) as ask:
                observed=physical_survey(None,plan,[{},{}],False)
                self.assertEqual(ask.call_count,2)
                self.assertEqual(logic.verify(plan,observed,1,False)[0],expected)
        with patch("studio.image_review_worker.review_json",return_value=reading("unsupported","none")) as ask:
            observed=physical_survey(None,plan,[{},{}],False)
            self.assertEqual(ask.call_count,1)
            self.assertEqual(logic.verify(plan,observed,1,False)[0],"fail")

    def test_grip_repair_preserves_the_authored_ending(self):
        shot=dict(original_motion_prompt="望向一行脚印。焦点落到地上。",motion_prompt="Look down.")
        outcome=dict(checks=dict(action_completion="fail",opening_contact="uncertain"),correction="Keep the grip.")
        fix=director.repair_direction(shot,outcome)
        self.assertIn("footprints",fix)
        self.assertIn("Keep the grip.",fix)

    def test_adjusting_glasses_does_not_transfer_them_or_another_actors_files(self):
        assets={"a":{"name":"Lin","kind":"character"},"b":{"name":"Ho","kind":"character"},
                "g":{"name":"Round glasses","kind":"prop","description":"Lin wears round glasses."}}
        shot=dict(image_prompt="Ho holds papers. Lin wears glasses.",
                  motion_prompt="Lin raises her right hand to her face and adjusts the glasses.",
                  incoming={"cast":["a","b"]},outgoing={"cast":["a","b"]})
        plan=logic.resolve(shot,assets,{})
        self.assertFalse(plan["props"])
        self.assertEqual(plan["worn"]["g"]["wearer"],"a")
        self.assertFalse(shot_conditioning.handoff(shot))
        self.assertNotIn("grip",logic.direction(plan,True))
        plan["appearance"]={"a":{"outfit":"white shirt"},"b":{"outfit":"black suit"}}
        question,schema=logic.survey(plan,2,True)
        self.assertIn("white shirt",question)
        self.assertIn("separate similar items",question)
        self.assertIn("last visible moment",question)
        self.assertNotIn("load-bearing",question)
        self.assertNotIn("black suit",question)
        self.assertIn("wearer",schema["properties"]["g"]["properties"])
        report={"g":dict(wearer="a",support="worn",evidence="Frames stay on Lin's nose.")}
        self.assertEqual(logic.verify(plan,report,2,True)[0],"pass")
        report["g"]["wearer"]="b"
        self.assertEqual(logic.verify(plan,report,2,True)[0],"fail")
        shot["motion_prompt"]="Lin takes off the glasses and hands them to Ho."
        self.assertEqual(logic.resolve(shot,assets,{})["props"]["g"]["mode"],"transfer")

    def test_table_can_support_a_cup_while_someone_lowers_a_hand(self):
        shot=dict(image_prompt="Lin sits. The desk holds a cup.",motion_prompt="Lin lowers his left hand.",
                  incoming={"cast":["a"]},outgoing={"cast":["a"]})
        assets={"a":{"name":"Lin","kind":"character"},"p":{"name":"cup","kind":"prop"}}
        self.assertFalse(logic.resolve(shot,assets,{}).get("props"))

    def test_subject_label_and_independent_full_frame(self):
        shot={"image_prompt":"The man Lin is positioned on the far left of the frame."}
        self.assertEqual(cuts.layout_targets(shot),{"The man Lin":"left"})
        shot["original_image_prompt"]="Lin on the left. Cup on the right."
        targets=cuts.layout_targets(shot)
        self.assertEqual(targets,{"Lin":"left","Cup":"right"})
        crop=dict(item_0="B",item_1="B",evidence="A has a person and B a cup.")
        whole=dict(item_0="A",item_1="B",evidence="Torso left, cup right.")
        self.assertIsNone(cuts.confirm_layout(targets,crop,whole))
        self.assertEqual(cuts.confirm_layout(targets,crop,dict(whole,item_0="B"))["decision"],"repair")
        self.assertEqual(cuts.confirm_layout(targets,crop,dict(whole,item_1="A"))["decision"],"uncertain")
        self.assertEqual(cuts.confirm_layout(targets,crop,{})["decision"],"uncertain")

    def test_invented_impact_invalidates_cached_join(self):
        a=dict(id="a",image_prompt="A courier carries a parcel.",motion_prompt="She stops at the counter.",
               incoming={"cast":[]},outgoing={"cast":[],"held_props":{"p":"Lin's left arm"}},
               duration=3,relation="new_scene")
        b=dict(a,id="b",image_prompt="A marble.",motion_prompt="It rolls.",outgoing={"cast":[]})
        self.assertTrue(logic.conflicts_with_hold(a,"The bundle meets the desk surface."))
        self.assertFalse(logic.conflicts_with_hold(dict(a,motion_prompt="She taps the parcel against the counter."),
                                                   "Parcel against the counter."))
        state=dict(shots=[a,b],takes={},edit_plans={"a":{"lead":"A desk impact."}})
        beats=[film_edit.beat(state,i) for i in range(2)]
        state["production_bible"]={"joins":{"a":dict(bridge="The parcel hits the counter.",
                                        fingerprint=film_edit.fingerprint(beats,0,state,{}))}}
        model=Mock()
        model.text.return_value={"text":'{"a":{"mode":"cause_effect","why":"Desk impact","bridge":"It hits the desk."}}'}
        job={"id":"16e453f9-1059-4dab-904a-1fbd2ac845bf"}
        self.assertTrue(film_edit.step(model,job,state,{},Mock()))
        self.assertEqual(state["production_bible"]["joins"]["a"]["mode"],"visual_echo")
        self.assertNotIn("a",state["edit_plans"])
        self.assertFalse(film_edit.step(model,job,state,{},Mock()))

    def test_disagreement_needs_evidence_but_corroborated_switch_is_a_failure(self):
        prop=dict(mode="hold",name="Pin",holder="a",first="hand")
        physical={"props":{"pin":prop},"actors":{"a":"Lin"},"stop":False,"door":False}
        scan,reply=observe("She holds a pin.",["left_holding"]*8+["right_holding"]*8,physical=physical)
        scan["spec"]["physical"]=physical
        reply["fingerprint"]=contracts.digest([scan,"p"])
        for w in reply["windows"]:
            for row in w["frames"].values():
                row["grip_pin"]="left_hand"
        report=frame_review.evaluate(scan,reply,"p")
        self.assertIn(9,report["contact_frames"])
        self.assertTrue({8,9}.issubset(frame_review.comparison_frames(scan,report)))
        self.assertTrue(report["flagged"])
        with self.assertRaises(ValueError):
            frame_review.settle(report,dict(decision="pass",checks={}))
        for row in reply["windows"][1]["frames"].values():
            row["grip_pin"]="right_hand"
        self.assertNotIn("confirm",frame_review.evaluate(scan,reply,"p"))
        reply["windows"][0]["frames"]["1"]["grip_pin"]="unsupported"
        self.assertNotIn("confirm",frame_review.evaluate(scan,reply,"p"))

    def test_saved_still_recheck_once_retains_older_verdict_and_does_not_approve_video(self):
        shot=dict(id="a",relation="new_scene")
        row=dict(id="a",stage="image",decision="repair",sha256="abc",attempt=4,
                 checks={"screen_layout":"fail"},recheck={"original":{"decision":"uncertain"}})
        take=dict(audio={"sha256":"audio"},rejected={"sha256":"abc","graph_path":"saved"},hold={"family":"image"})
        state=dict(shots=[shot],takes={"a":take},reviews=[row])
        self.assertEqual(list(saved_review.current_rejects(state)),[(0,row)])
        row["review_version"]=3
        self.assertFalse(list(saved_review.current_rejects(state)))
        row["checks"]["screen_layout"]="uncertain"
        self.assertEqual(list(saved_review.current_rejects(state)),[(0,row)])
        for change in ({"video_pass":True},{"after_step":True},{"image_pass":True},{"rejected":{"sha256":"other"}}):
            modified=deepcopy(state)
            modified["takes"]["a"].update(change)
            self.assertFalse(list(saved_review.current_rejects(modified)))
        candidate={"image":{"sha256":"abc"}}
        director.apply_recheck(state,row,candidate,dict(decision="pass",checks={"screen_layout":"pass"}),shot)
        self.assertTrue(candidate["image_pass"])
        self.assertNotIn("video_pass",candidate)
        self.assertEqual(row["earlier_rechecks"][0]["original"]["decision"],"uncertain")
        self.assertEqual(row["attempt"],4)
        self.assertFalse(list(saved_review.current_rejects(state)))

    def test_saved_cutaway_needs_approved_predecessor_and_never_breaks_an_overlap(self):
        row=dict(id="b",stage="image",decision="uncertain",sha256="abc",attempt=2)
        take=dict(audio={"sha256":"audio"},rejected={"sha256":"abc","graph_path":"saved"})
        state=dict(shots=[dict(id="a",relation="new_scene"),dict(id="b",relation="cut")],
                   takes={"a":{},"b":take},reviews=[row])
        self.assertFalse(list(saved_review.current_rejects(state)))
        state["takes"]["a"].update(video_pass=True,video={"sha256":"prev"})
        self.assertEqual(list(saved_review.current_rejects(state)),[(1,row)])
        state["shots"][1]["relation"]="continue"
        self.assertFalse(list(saved_review.current_rejects(state)))
