import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch

from studio import local_repair,portrait_repair,portrait_views as pv,profile_casting as pc


class CastingTest(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        (self.root/"media").mkdir()
        def photo(raw):
            sha=hashlib.sha256(raw).hexdigest()
            path=self.root/"media"/(sha+".png")
            path.write_bytes(raw)
            return dict(path=str(path),sha256=sha)
        self.ref=dict(photo(b"master"),role="identity_photo")
        self.assets={"a":dict(name="A",images=[self.ref])}
        self.views={k:dict(photo(k.encode()),model=k,angle="profile",status="candidate",
                             source=self.ref["sha256"],side="right") for k in ("flux2","qwen")}
        self.item=self.views["flux2"]
        feature=lambda s:dict(observation=s,shape="consistent")
        self.mark=dict(direction="right",pose="profile",outline="complete",anatomy="natural",
                       likeness="convincing",lower_face=feature("Both have a squared jaw and flat chin."),
                       midface=feature("Both have full cheeks and a straight nasal bridge."),
                       brow=feature("Both have a low brow and hooded upper eyelid."))
        self.ballots=[dict(reviewer=name,results=dict(flux2=self.mark,qwen=dict(self.mark,pose="turned")))
                      for name in ("one","two")]
        self.winner=pc.select(self.views,self.ballots,{})
        self.studio=Mock(engine=Mock(config={"image":{},"image_quality":{"model":"one"}},scans_every_frame=True))
        self.studio.project_root.return_value=self.root

    def test_only_the_published_master_enters_each_graph(self):
        for key in pc.MODELS:
            graph=pc.graph(self.ref,"right",key)
            inputs=[v["inputs"]["image"] for v in graph.values() if isinstance(v["inputs"].get("image"),str)]
            self.assertEqual(inputs,[self.ref["path"]],key)
        with self.assertRaises(ValueError):
            pc.graph(self.item,"right","flux3")

    def test_all_regions_and_both_votes_required(self):
        self.assertTrue(pv.verified(self.winner,self.ref,"profile","right"))
        self.assertEqual(len(self.winner["shape_checks"]),2)
        for delta in [dict(direction="left"),dict(outline="cropped"),dict(pose="turned"),
                      dict(likeness="resemblance_only"),dict(anatomy="distorted"),
                      dict(lower_face=dict(shape="consistent",observation="Both have stubble and age lines.")),
                      dict(brow=dict(shape="consistent",observation="The eyelid does not match the original.")),
                      dict(midface=dict(self.mark["midface"],shape="unreadable"))]:
            self.ballots[1]["results"]["flux2"]=dict(self.mark,**delta)
            self.assertIsNone(pc.select(self.views,self.ballots,{}))
        self.ballots[1]["results"]["flux2"]=self.mark
        self.assertIsNone(pc.select(self.views,self.ballots,{self.item["sha256"]}))
        for vote in self.ballots:
            vote["results"]["qwen"]=self.mark
        self.assertIsNone(pc.select(self.views,self.ballots,{}))

    def test_withdrawal_applies_to_saved_cuts_but_not_new_master(self):
        other=dict(self.views["qwen"],angle="three_quarter")
        pc.retire(self.root,self.ref,[self.winner,other],"casting mismatch")
        blocked=pc.withdrawn(self.root,self.ref)
        self.assertFalse(pv.verified(self.winner,self.ref))
        self.assertEqual(pv.references(dict(profile=self.winner),self.ref),[])
        self.assertEqual(set(pc.reset_pair({},blocked)),set(pv.ANGLES))
        self.assertEqual(pc.withdrawn(self.root,dict(self.ref,sha256="c"*64)),{})
        with self.assertRaises(ValueError):
            pc.retire(self.root,self.ref,[dict(self.item,source="wrong")],"bad")

    def test_old_cut_cannot_pass_with_a_withdrawn_patch(self):
        pc.retire(self.root,self.ref,[self.winner],"withdraw")
        image=dict(sha256="old",repair_history=[dict(kind="face",actor="a",angle_view=self.winner)])
        pc.bind_withdrawals(self.root,image,self.assets)
        outcome=dict(decision="pass",checks={})
        actor={"a":dict(approved=self.assets["a"])}
        pc.enforce_dispute(image,actor,outcome)
        self.assertEqual(outcome["decision"],"repair")
        self.assertEqual(pc.profile_needed(outcome),["a"])
        image["repair_history"].append(dict(kind="face",actor="a",angle="new"))
        image["sha256"]="repaired"
        pc.bind_withdrawals(self.root,image,self.assets)
        result=dict(decision="pass")
        pc.enforce_dispute(image,actor,result)
        self.assertEqual(result["decision"],"pass")

    def test_one_worker_cannot_win_by_default(self):
        result=pc.compare(self.studio.engine,{},self.ref,dict(a=self.item,b=self.item),{},Mock())
        self.assertIsNone(result["selected"])
        self.studio.engine.survey_opening.assert_not_called()

    def test_recheck_separates_candidate_framing_from_cropped_master(self):
        engine=self.studio.engine
        pose=dict(subjects="one",visible_eyes="one",nose_tip="inside",mouth_and_chin="inside",
                  pose="profile",direction="right")
        grade=dict(anatomy="natural",likeness="convincing")
        for k,phrase in [("lower_face","Angular jaw and flat chin"),("midface","Broad cheeks, wide nose"),
                         ("brow","Low brow ridge, hooded eyelid")]:
            grade[k]=dict(shape="consistent",candidate=phrase,original=phrase)
        engine.survey_opening.side_effect=[pose,grade,dict(pose,visible_eyes="both")]
        first=dict(self.mark,outline="cropped",likeness="unclear")
        mark=pc.confirm_profile(engine,{},self.ref,self.item,first)
        self.assertTrue(pc.supported(mark,"right"))
        self.assertEqual(mark["first_reading"],first)
        self.assertEqual(len(engine.survey_opening.call_args_list[0].args[3]),1)
        self.assertFalse(pc.supported(pc.confirm_profile(engine,{},self.ref,self.item,self.mark),"right"))
        self.assertTrue(pc.ruled_out(dict(first,midface=dict(shape="conflict"))))
        self.assertTrue(pc.ruled_out(dict(first,likeness="different")))

    def test_detector_flags_multiple_people_crop_and_visible_far_eye(self):
        def person(nose,far,confidence):
            return dict(points=[(nose,420),(far,300),(510,300),(250,350),(250,350)],
                        scores=[15,confidence,16,7,14])
        self.assertIn("Multiple",pc.framing_issue(768,[{},{}],"right"))
        self.assertIn("nose",pc.framing_issue(768,[person(750,700,9)],"right"))
        self.assertIn("Both eyes",pc.framing_issue(768,[person(620,610,15)],"right"))
        self.assertEqual(pc.framing_issue(768,[person(620,560,8)],"right"),"")
        self.assertFalse(pc.supported(dict(self.mark,framing_issue="Cropped"),"right"))

    def test_bounded_landscape_retry_and_cache(self):
        first=dict(source=self.ref["sha256"],selected=None,candidates=dict(self.views),
                   votes=[dict(reviewer="one",results=dict(flux2=dict(outline="cropped")))])
        retry=dict(source=self.ref["sha256"],selected=None,candidates={},
                   votes=[dict(reviewer="one",results=dict(flux2_landscape=dict(outline="complete")))])
        def generate(*args,model):
            return dict(self.item,model=model,variant=args[6] if len(args)>6 else 0)
        with patch.object(pc,"available",return_value=["flux2","flux3"]), \
             patch.object(pv,"generate",side_effect=generate) as render, \
             patch.object(pc,"compare",side_effect=[first,retry]) as compare:
            args=(self.studio,dict(project_id="p"),"a",self.ref,"right",Mock())
            record=pc.audition(*args)
            self.assertIn("flux3_landscape",record["candidates"])
            self.assertIsNone(pc.audition(*args)["selected"])
            self.assertEqual(render.call_count,6)
            self.assertEqual(compare.call_count,2)
            self.assertTrue(compare.call_args.kwargs["isolated"])

    def test_ranking_disagreement_excludes_both(self):
        with patch.object(pc,"check_framing",return_value={}), \
             patch.object(pc,"reviewers",return_value=[self.studio.engine]*2), \
             patch.object(pc,"inspect",return_value=self.mark), \
             patch.object(pc,"confirm_profile",return_value=self.mark), \
             patch.object(pc,"choose",side_effect=[dict(choice="flux2"),dict(choice="qwen")]):
            result=pc.compare(self.studio.engine,{},self.ref,self.views,{},Mock())
        self.assertIsNone(result["selected"])

    def test_failed_side_view_requires_comparison_before_another_repair(self):
        state={"portrait_views":{"a":dict(profile=self.winner)}}
        shot=dict(relation="new_scene",incoming=dict(cast=["a"]))
        image=dict(sha256="o",conditioning=dict(visible_cast=["a"]),
                   repair_history=[dict(kind="face",actor="a",angle=self.winner["sha256"])])
        outcome=dict(face_identities=dict(a="different"),checks=dict(opening_face_a="fail"))
        args=(self.studio,dict(project_id="p"),state,shot,self.assets,{},image,outcome,Mock())
        record=dict(source=self.ref["sha256"],candidates=self.views,votes=self.ballots,selected=None)
        with patch.object(pc,"audition",return_value=record) as audition, \
             patch.object(local_repair,"landmarks",return_value=(None,None)), \
             patch.object(portrait_repair,"geometry",return_value=dict(pose="right profile")):
            self.assertTrue(pc.retry_profiles(*args))
            self.assertFalse(pc.retry_profiles(*args))
            audition.assert_called_once()
        self.assertFalse(pv.verified(self.winner,self.ref))
        self.assertIn("retained",pc.unresolved(image,self.assets,state["portrait_views"]))
        self.assertIsNone(pc.unresolved(dict(image,sha256="new"),self.assets,state["portrait_views"]))
        self.assertEqual(len(pc.screening(state["profile_comparisons"])["a"]["cards"]),2)
        self.assertEqual(pc.profile_needed(dict(outcome,ocular_only=["a"])),[])

    def test_verified_recast_enters_only_the_disputed_patch(self):
        state={}
        self.assets["a"]["version"]=1
        shot=dict(id="s",relation="new_scene",incoming=dict(cast=["a"]))
        image=dict(self.item,graph_path="graph.json",conditioning=dict(
            shot_id="s",visible_cast=["a"],asset_versions={"a":1}),
            repair_history=[dict(kind="face",actor="a",angle="old",regions=[[337,182,70,82,3]])])
        outcome=dict(decision="repair",face_identities=dict(a="different"),
                     checks=dict(cast="pass",framing="pass",opening_face_a="fail"))
        engine=self.studio.engine
        engine.directory.return_value=self.root
        engine.survey_opening.return_value=dict(obstruction="none",features="The jaw tapers to a flat chin.")
        people=[dict(eyes=[[378,200],[395,203]],span=17,nose=[400,233],ears=[[275,201]],wrists=[])]
        verdict=dict(source=self.ref["sha256"],selected=self.winner)
        with patch.object(pc,"audition",return_value=verdict), \
             patch.object(local_repair,"landmarks",return_value=((800,600),people)), \
             patch.object(portrait_repair,"models",return_value=["flux2","qwen"]), \
             patch.object(portrait_repair,"crop",return_value={}):
            self.assertTrue(pc.retry_profiles(self.studio,{},state,shot,self.assets,{},image,outcome,Mock()))
            shot["portrait_views"]=state["portrait_views"]
            self.assertIsNone(pc.unresolved(image,self.assets,shot["portrait_views"]))
            args=(engine,{},shot,self.assets,{},dict(image=image),outcome)
            plan=local_repair.next_plan(*args)
            self.assertEqual(plan["guide"],self.ref)
            self.assertEqual(plan["angle_view"],self.winner)
            self.assertEqual(plan["actor"],"a")
            image["repair_history"][0]["actor"]="b"
            self.assertIsNone(local_repair.next_plan(*args))

    def test_animal_does_not_enter_human_shape_trials(self):
        self.assets["a"]["design_spec"]={"species":"dog"}
        cache={"a":dict(profile=dict(self.item,status="declined"))}
        with patch.object(pc,"audition") as trial:
            pv.prepare(self.studio,{},dict(incoming=dict(cast=["a"])),self.assets,{},cache,Mock())
            trial.assert_not_called()

    def test_audition_cache_is_bound_to_master_and_withdrawals(self):
        with patch.object(pc,"available",return_value=["flux2","qwen"]), \
             patch.object(pv,"generate",side_effect=lambda *a,model:self.views[model]), \
             patch.object(pc,"compare",return_value=dict(source=self.ref["sha256"],selected=self.winner)) as compare:
            self.studio.engine.config["image_quality"]["peer"]=dict(model=self.ref["path"],mmproj=self.ref["path"])
            args=(self.studio,dict(project_id="p"),"a",self.ref,"right",Mock())
            self.assertEqual(pc.audition(*args)["selected"],self.winner)
            self.assertEqual(pc.audition(*args)["selected"],self.winner)
            compare.assert_called_once()
            pc.retire(self.root,self.ref,[self.winner],"reject")
            self.assertIsNone(pc.audition(*args)["selected"])
