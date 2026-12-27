import unittest
import uuid
from pathlib import Path
from unittest.mock import Mock, patch

from studio import review_panel as panel, still_models, director, scene_logic


class ReviewPanelTests(unittest.TestCase):
    clear=dict(verdict="pass",issue="none",location="left",evidence="Diffuse light falls from upper left.",
               repair="none",accept="no")
    fault=dict(verdict="fail",issue="source",location="upper left",evidence="Beam begins at her index finger.",
               repair="Remove only the beam over her hand.",accept="no")

    def setUp(self):
        self.job=dict(id=str(uuid.uuid4()))
        self.engine=Mock()
        self.engine.config={"image_quality":dict(model=director.__file__,mmproj=__file__,
                                                 peer=dict(model=panel.__file__,mmproj=__file__))}
        self.images=[("Candidate image",dict(sha256="frame"))]

    def run_panel(self,*answers):
        self.engine._vision_once.side_effect=answers
        return panel.review(self.engine,self.job,self.images,"Soft morning light.","scene_lighting",
                            ("fail","Inconsistent lighting because of the cup."))

    def test_blind_then_evidence_response(self):
        result=self.run_panel(self.clear,self.clear,self.clear)
        self.assertEqual(result["decision"],"pass")
        calls=[x.args for x in self.engine._vision_once.call_args_list]
        self.assertEqual([Path(x[1]["model"]).name for x in calls],["review_panel.py","director.py","review_panel.py"])
        self.assertTrue(all(x[3]==self.images for x in calls))
        self.assertNotIn("cup",calls[0][2])
        self.assertIn("cup",calls[1][2])
        self.assertEqual(len(set(x[0]["id"] for x in calls)),3)

    def test_explicit_agreement_on_fix(self):
        result=self.run_panel(self.fault,dict(self.fault,accept="yes"))
        self.assertEqual(result["decision"],"fail")
        self.assertEqual(result["repair"],self.fault["repair"])

    def test_no_consensus_preserves_original(self):
        result=self.run_panel(self.fault,self.clear,self.fault)
        self.assertEqual((result["decision"],result["repair"]),("uncertain",""))
        self.assertEqual(len(result["rounds"]),4)
        self.assertEqual(self.run_panel(dict(review_declined=True))["decision"],"uncertain")
        self.assertEqual(self.run_panel(dict(self.clear,issue="source"))["decision"],"uncertain")

    def test_recheck_cannot_waive_another_gate_or_change_pixels(self):
        row=dict(checks={"scene_lighting":"fail"},sha256="frame")
        result=dict(decision="repair",checks={"scene_lighting":"pass","identity":"fail"})
        self.engine._vision_once.side_effect=[self.clear]*3
        panel.revisit(self.engine,self.job,dict(image=self.images[0][1]),"Morning.",row,result)
        self.assertEqual(result["panel"][0]["decision"],"pass")
        self.assertEqual(result["decision"],"repair")
        self.assertEqual(result["checks"]["identity"],"fail")
        with self.assertRaises(ValueError):
            panel.revisit(self.engine,self.job,dict(image=dict(sha256="other")),"Morning.",row,result)

    def test_same_checkpoint_is_not_another_vote(self):
        self.engine.config["image_quality"]["peer"]["model"]=director.__file__
        self.assertEqual(self.run_panel()["decision"],"uncertain")
        self.engine._vision_once.assert_not_called()

    def test_panel_cannot_clear_unrelated_defects(self):
        obs=dict(space="plausible",space_evidence="Room beside the door.",
                 background="plausible",background_evidence="The fence stays still.",
                 origin="detached",light_evidence="A ray appears above the hand.",
                 interaction="impossible",interaction_evidence="The cup is in midair.")
        self.engine.survey_opening.return_value=obs
        reports=[]
        with patch.object(scene_logic,"confirm",return_value=("fail","Confirmed.")), patch.object(
                panel,"review",side_effect=[dict(decision="pass",reason="Window reflection.",repair=""),
                    dict(decision="uncertain",reason="Cannot locate support.",repair="")]):
            checks=scene_logic.inspect(self.engine,self.job,self.images,dict(authored_direction="Outside."),False,reports)
        self.assertEqual(checks["scene_lighting"][0],"pass")
        self.assertEqual(checks["scene_causality"][0],"uncertain")
        self.assertEqual(len(reports),2)


class KreaTests(unittest.TestCase):
    def test_layout_and_reference_routes(self):
        req=dict(prompt="Rainy lane.",seed=42,width=1024,height=576,image_ingredients=[])
        graph=still_models.graph("krea2",req)
        self.assertEqual(graph["model"]["inputs"]["unet_name"],still_models.KREA)
        self.assertEqual(graph["encoder"]["inputs"]["type"],"krea2")
        self.assertEqual(graph["latent"]["class_type"],"EmptyLatentImage")
        self.assertEqual(graph["sample"]["inputs"]["steps"],6)
        req["image_ingredients"]=[dict(path="xiaoyu.png",role="identity_photo")]
        graph=still_models.graph("krea2",req)
        self.assertEqual(graph["layout_model"]["inputs"]["unet_name"],still_models.KREA)
        self.assertEqual(graph["model"]["inputs"]["unet_name"],still_models.FLUX2)
        self.assertIn("xiaoyu.png",str(graph))
        self.assertEqual(graph["guide"]["inputs"]["positive"],["layout_guide_positive",0])
