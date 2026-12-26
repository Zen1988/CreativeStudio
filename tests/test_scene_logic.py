import unittest
from studio import director, scene_logic, local_repair, flux_caption


class Reviewer:
    def __init__(self,*answers):
        self.answers=iter(answers)
        self.calls=[]

    def survey_opening(self,job,question,schema,images):
        self.calls.append((question,images))
        return next(self.answers)

    def director_review(self,job,prompt,images):
        return dict(checks=dict.fromkeys(job["checks"],"pass"),
                    findings=dict.fromkeys(job["findings"],"Everything is steady."),evidence="All clear.")


class SceneLogicTests(unittest.TestCase):
    def test_disputed_contour_is_not_a_reveal(self):
        spec=dict(required_people=["A"],face_policy={"a":dict(mode="hidden")})
        visibility={"a":dict(first="obscured",most_visible="features")}
        for exposure,verdict in (("contour_only","pass"),("interior","fail"),("unclear","uncertain")):
            values=dict(scripted_visibility="pass",face_visibility="fail",anatomy="fail")
            engine=Reviewer(dict(exposure=exposure,evidence="Sample 2 at the brow."))
            scene_logic.recheck(engine,{},[],spec,values,{"face_visibility":"Nose outline."},visibility,True)
            self.assertEqual(values["face_visibility"],verdict)
            self.assertEqual(values["anatomy"],"fail")

    def test_invented_destination_vs_authored_camera(self):
        spec=dict(visible_cast=[],relation="new_scene",authored_direction="The pen turns and stops.")
        for camera,verdict in (("matches","pass"),("conflict","fail")):
            values=dict(action="fail",blocking="fail",physical_logic="pass",stability="pass")
            engine=Reviewer(dict(start="Cup left, pen right.",movement="Pen turns and stops.",end="Pen remains right.",
                                 action="completed",camera=camera,continuity="continuous",endpoint="matches"))
            scene_logic.recheck(engine,{},[],spec,values,{},None,True)
            self.assertEqual(values["action"],verdict)

    def test_intent_needs_observable_evidence(self):
        spec=dict(authored_direction="She pauses before the door.",visual_cue="A brief hesitation.")
        engine=Reviewer(dict(self.normal,performance="She walks straight through."),
                        dict(evidence="She never slows or pauses.",cue="contradicted"))
        checks=scene_logic.inspect(engine,{},[],spec,True)
        self.assertEqual(checks["dramatic_beat"][0],"fail")
        self.assertNotIn("hesitation",engine.calls[0][0])
    normal=dict(light_evidence="Light falls across the table from a window offscreen.",origin="plausible",
                interaction_evidence="The cup rests on the table.",interaction="plausible")
    ray=dict(normal,origin="body_emission",light_evidence="A ray starts at her fingertips.")
    unexpected=dict(verdict="unexplained",observation="A ray follows her fingers with no lamp or reflection.",quote="")
    def inspect(self,reviewer,direction="Lift her wrist toward the lamp.",**extra):
        return director.inspect(reviewer,{},[("Bible reference for someone",{}),("Candidate image",{"path":"still"})],
                                dict(authored_direction=direction,**extra))

    def test_steady_effect_can_veto_a_pass(self):
        engine=Reviewer(self.ray,self.unexpected)
        result=self.inspect(engine)
        self.assertEqual(result["decision"],"repair")
        self.assertEqual(result["checks"]["scene_lighting"],"fail")
        self.assertTrue(local_repair.structural(result["checks"]))
        self.assertNotIn("lamp.",engine.calls[0][0])
        self.assertTrue(all(len(images)==1 for _,images in engine.calls))

    def test_exception_requires_specific_authored_effect(self):
        reply=dict(verdict="scripted",observation="The beam begins at the fingers.",quote="light shoots from her hand")
        self.assertEqual(self.inspect(Reviewer(self.ray,reply),"A beam of light shoots from her hand.")["decision"],"pass")
        self.assertEqual(self.inspect(Reviewer(self.ray,reply))["decision"],"uncertain")
        shot=dict(original_image_prompt="A dancer.",image_prompt="The beam starts here.",motion_prompt="Fire a beam.")
        self.assertEqual(scene_logic.direction(shot,{},False),"A dancer.")

    def test_shadow_is_independent_of_face_visibility(self):
        obs=dict(self.normal,shadow="cutout",hands="brightly_lit",shadow_evidence="Flat mask and bright skin.")
        result=self.inspect(Reviewer(obs,self.unexpected),"Face and hands stay dark.",concealed_face=True)
        self.assertEqual(result["checks"]["scene_lighting"],"fail")
        self.assertEqual(self.inspect(Reviewer(self.normal))["decision"],"pass")

    def test_unmotivated_motion_and_incomplete_answers(self):
        obs=dict(self.normal,interaction="unsupported",interaction_evidence="The cup lifts alone.")
        engine=Reviewer(obs,dict(self.unexpected,observation="The cup rises without contact."))
        checks=scene_logic.inspect(engine,{},[],{"authored_direction":"A cup rests."},True)
        self.assertEqual(checks["scene_causality"][0],"fail")
        self.assertIn("fixed background",engine.calls[0][0])
        self.assertEqual(self.inspect(Reviewer({},{},{}))["decision"],"uncertain")
        explained=dict(verdict="ordinary",observation="A rim of window light falls behind the cup.",quote="")
        self.assertEqual(self.inspect(Reviewer(dict(self.normal,origin="unclear"),explained))["decision"],"pass")

    def test_silhouette_has_its_own_reference_and_check(self):
        body=dict(role="full_body_back")
        role=dict(kind="character",name="Dancer",images=[dict(role="dress")],performer=dict(name="Lin",resemblance=True,
                  images=[body],direction="Low ponytail."))
        shot=dict(image_prompt="In shadow.",motion_prompt="Walk",incoming={"cast":["a"]},outgoing={"cast":["a"]})
        data=flux_caption.constraints(shot,{"a":role},[body])
        self.assertIn("Lin",data["labels"][0])
        self.assertIn("Low ponytail",data["locks"][0])
        engine=Reviewer(dict(hair="conflict",hair_evidence="High bun versus low ponytail.",
                             build="compatible",build_evidence="Shoulders have similar slope."))
        result=scene_logic.resemblance(engine,{},("Lin",body),[],dict(performers=["Dancer"],authored_direction="Walk"),False)
        self.assertEqual(result[0],"fail")
