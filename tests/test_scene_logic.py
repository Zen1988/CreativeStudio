import unittest
from studio import director, scene_logic, local_repair, flux_caption, saved_review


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
    def test_visible_singing_is_separate_from_audio(self):
        spec=dict(voice_contract=dict(mode="offscreen_vocal"),authored_direction="A figure in shadow.")
        for status,expected in (("no_visible_singing","pass"),("conflict","fail"),("eligible_only","uncertain")):
            engine=Reviewer(dict(singing=status,evidence="Sample 2 shows a silhouette in profile."))
            values=dict(voice_gender_match="not_applicable",stability="fail")
            scene_logic.recheck(engine,{},[],spec,values,{},None,True)
            self.assertEqual(values,dict(voice_gender_match=expected,stability="fail"))
        row=dict(stage="video",decision="uncertain",checks=dict(voice_gender_match="not_applicable"))
        self.assertFalse(saved_review.reviewed(dict(row,review_version=11)))
        self.assertTrue(saved_review.reviewed(dict(row,review_version=saved_review.REVIEW_VERSION)))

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
    normal=dict(space="plausible",space_evidence="The desk has clear space on its left.",
                background="plausible",background_evidence="An empty chair stays behind the desk.",
                light_evidence="Light falls across the table from a window offscreen.",origin="plausible",
                interaction_evidence="The cup rests on the table.",interaction="plausible")
    ray=dict(normal,origin="body_emission",light_evidence="A ray starts at her fingertips.")
    unexpected=dict(verdict="unexplained",observation="A ray follows her fingers with no lamp or reflection.",quote="")
    def inspect(self,reviewer,direction="Lift her wrist toward the lamp.",**extra):
        return director.inspect(reviewer,{},[("Bible reference for someone",{}),("Candidate image",{"path":"still"})],
                                dict(authored_direction=direction,**extra))

    def test_grip_comment_needs_a_separate_lighting_check(self):
        first=dict(self.normal,origin="inconsistent")
        crossed=dict(self.unexpected,observation="Light is consistent. However the physical interaction seems impossible.")
        second=dict(source="Window on the left.",spill="Highlights on the same cheek.",defect="none",lighting="coherent")
        result=self.inspect(Reviewer(first,crossed,second))
        self.assertEqual(result["checks"]["scene_lighting"],"pass")
        refused=self.inspect(Reviewer(first,crossed,dict(second,defect="Light comes from fingers.")))
        self.assertNotEqual(refused["checks"]["scene_lighting"],"pass")

    def test_steady_effect_can_veto_a_pass(self):
        engine=Reviewer(self.ray,self.unexpected)
        result=self.inspect(engine)
        self.assertEqual(result["decision"],"repair")
        self.assertEqual(result["checks"]["scene_lighting"],"fail")
        self.assertTrue(local_repair.structural(result["checks"]))
        self.assertNotIn("lamp.",engine.calls[0][0])
        self.assertTrue(all(len(images)==1 for _,images in engine.calls))

    def test_background_or_obstacle_vetoes_otherwise_good_take(self):
        for obs,reason in ((dict(space="blocked"),"The door swings through a fixed table."),
                           (dict(background="duplicate"),"The same bystander appears twice.")):
            reviewer=Reviewer(dict(self.normal,**obs),dict(self.unexpected,observation=reason))
            result=self.inspect(reviewer)
            self.assertEqual(result["decision"],"repair")
            self.assertIn(reason,result["findings"]["scene_surroundings"])
            self.assertEqual(result["checks"]["scene_surroundings"],"fail")
        result=self.inspect(Reviewer(dict(self.normal,space_evidence="unknown"),{}))
        self.assertEqual(result["decision"],"uncertain")

    def test_light_comment_cannot_reject_a_coherent_passage_without_a_geometry_check(self):
        observed=dict(self.normal,space="blocked",background_evidence="The architecture is coherent.")
        verdict=dict(self.unexpected,observation="The lamp seems too dim for the wall.")
        spatial=dict(geometry="clear",conflict="none",clearance="Clear footpath between walls.",
                     landmark="The doorway and wall align.")
        self.assertEqual(self.inspect(Reviewer(observed,verdict,spatial))["checks"]["scene_surroundings"],"pass")
        blocked=dict(spatial,geometry="conflict",conflict="The left door enters the fixed railing.")
        self.assertEqual(self.inspect(Reviewer(observed,verdict,blocked))["checks"]["scene_surroundings"],"fail")
        vague=dict(spatial,geometry="conflict")
        self.assertEqual(self.inspect(Reviewer(observed,verdict,vague))["checks"]["scene_surroundings"],"uncertain")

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

    def test_light_path_and_silhouette_conflicts_are_rechecked(self):
        old=dict(review_version=11,decision="repair",checks=dict(performer_match="pass",silhouette_match="fail"))
        self.assertFalse(saved_review.reviewed(old))
        self.assertTrue(saved_review.reviewed(dict(old,review_version=saved_review.REVIEW_VERSION)))
        self.assertTrue(saved_review.reviewed(dict(old,decision="pass")))
        self.assertTrue(saved_review.reviewed(dict(old,checks=dict(old["checks"],physical_contact="fail"))))
        dispute=dict(self.unexpected,observation="The rim light consistently grazes the hand.")
        for path,status in (("surface_only","pass"),("free_ray","fail"),("unclear","uncertain")):
            reply=dict(path=path,evidence="Examined the gap between hand and table.")
            result=self.inspect(Reviewer(self.ray,dispute,reply))
            self.assertEqual(result["checks"]["scene_lighting"],status)
        first=dict(outline="outside_view",hair="compatible",hair_evidence="Matching low tie.",build="conflict",
                   build_evidence="Shoulders look compact in the tighter crop.")
        for second,status in ((dict(first,build="compatible"),"pass"),(first,"fail"),({},"uncertain")):
            result=scene_logic.resemblance(Reviewer(first,second),{},("A",{}),[],dict(performers=["A"],
                                           authored_direction="Profile in shadow."),False,matched=True)
            self.assertEqual(result[0],status)

    def test_unmotivated_motion_and_incomplete_answers(self):
        obs=dict(self.normal,interaction="unsupported",interaction_evidence="The cup lifts alone.")
        engine=Reviewer(obs,dict(self.unexpected,observation="The cup rises without contact."))
        checks=scene_logic.inspect(engine,{},[],{"authored_direction":"A cup rests."},True)
        self.assertEqual(checks["scene_causality"][0],"fail")
        self.assertIn("fixed background",engine.calls[0][0])
        self.assertEqual(self.inspect(Reviewer({},{},{},{}))["decision"],"uncertain")
        explained=dict(verdict="ordinary",observation="A rim of window light falls behind the cup.",quote="")
        self.assertEqual(self.inspect(Reviewer(dict(self.normal,origin="unclear"),explained))["decision"],"pass")

    def test_support_is_not_proof_of_attachment(self):
        obs=dict(self.normal,scale="plausible",scale_evidence="Links are smaller than the paving.",
                 connection="disconnected",connection_evidence="The ring lies beside a separate chain.")
        spec=dict(prop_scale=["tether"],authored_direction="One tether ends in a small ring.")
        engine=Reviewer(obs,dict(self.unexpected,observation="The chain leaves the frame without reaching the ring."))
        checks=scene_logic.inspect(engine,{},[],spec,False)
        self.assertEqual(checks["scene_causality"][0],"fail")
        self.assertEqual(checks["scene_surroundings"][0],"pass")
        self.assertNotIn("small ring",engine.calls[0][0])
        self.assertIn("small ring",engine.calls[1][0])

    def test_plausible_label_cannot_clear_a_disconnected_fitting(self):
        self.assertFalse(scene_logic.separated("There is no gap between them. It is not detached from the chain."))
        obs=dict(self.normal,scale="plausible",scale_evidence="Links are smaller than the paving.",
                 connection="plausible",connection_evidence="The ring is detached from the main chain.")
        for observed,required,expected in (("gap","joined","fail"),("gap","separate","pass"),
                                           ("obscured","joined","uncertain"),("joined","joined","uncertain")):
            engine=Reviewer(obs,dict(trace=obs["connection_evidence"],observed=observed,required=required))
            spec=dict(prop_scale=["tether"],authored_direction="Show the end fitting.")
            checks=scene_logic.inspect(engine,{},[],spec,False)
            self.assertEqual(checks["prop_connection"][0],expected)
        engine=Reviewer(dict(obs,connection_evidence="The loop rests on paving."),
                        dict(trace="An oval link passes through the ring.",observed="joined",required="joined"))
        spec=dict(prop_scale=["chain"],authored_direction="The chain ends in a ring.")
        self.assertEqual(scene_logic.inspect(engine,{},[],spec,False)["prop_connection"][0],"pass")

    def test_joint_detail_resolves_contradiction_without_revealing_script(self):
        from pathlib import Path
        import tempfile
        from PIL import Image
        from studio import media
        full=dict(trace="The link continues into the long chain.",observed="joined",required="joined")
        direction="A tether ends in one collar ring."
        self.assertEqual(scene_logic.check_joint(Reviewer(full),{},[],direction,conflict=True)[0],"uncertain")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"frame.png"
            Image.new("RGB",(100,60)).save(path)
            frame=media.import_file(Path(tmp),str(path),"image")
            frame["joint_region"]=[10,5,95,50]
            engine=Reviewer(full,dict(trace="Bare ground separates the ring and chain.",observed="gap"))
            engine.directory=lambda job:Path(tmp)
            result=scene_logic.check_joint(engine,{},[("Candidate image",frame)],direction,conflict=True)
            self.assertEqual(result[0],"fail")
            prompt,items=engine.calls[1]
            disputed=Reviewer(full,dict(trace=full["trace"],observed="joined"))
            disputed.directory=engine.directory
            result=scene_logic.check_joint(disputed,{},[("Candidate image",frame)],direction,conflict=True)
            self.assertEqual(result[0],"uncertain")
            self.assertNotIn(direction,prompt)
            self.assertNotIn(full["trace"],prompt)
            with Image.open(media.verify(items[0][1])) as detail:
                self.assertEqual(detail.size,(85,45))

    def test_hair_and_costume_cannot_clear_a_conflicting_outline(self):
        obs=dict(hair="compatible",hair_evidence="Both have low ponytails.",
                 build="compatible",build_evidence="Similar narrow shoulders.",
                 outline_evidence="The long pointed chin in profile differs from the short round contour.")
        for shape,expected in (("conflict","fail"),("outside_view","pass"),("unclear","uncertain")):
            engine=Reviewer(dict(obs,outline=shape))
            status,_,fix=scene_logic.resemblance(engine,{},("A",{}),[],
                dict(performers=["A"],authored_direction="Hidden face."),False)
            self.assertEqual(status,expected)
            self.assertIn("jaw",fix)
        self.assertTrue(local_repair.structural({"performer_match":"fail"}))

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
