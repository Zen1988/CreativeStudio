import copy
import unittest
from unittest.mock import patch

from studio import director_chat, preparation, projection


class DirectorChatTests(unittest.TestCase):
    def test_only_proposes_valid_actions_for_known_subjects(self):
        p = {"assets":{"dog":{"kind":"character","name":"Wang Cai","approved":None}}}
        def ask(action, subject):
            def infer(prompt, schema):
                self.assertIn("Wang Cai", prompt)
                self.assertIn("dog", schema["properties"]["subject"]["enum"])
                return {"action":action, "subject":subject, "extra":"ignored"}
            return director_chat.translate(p, "Show the dog", infer)
        self.assertEqual(ask("review", "dog"), {"action":"review","subject":"dog"})
        self.assertEqual(ask("train_saved", "")["action"], "train_saved")
        for action, subject in [("train",""), ("train","invented"), ("train_saved","dog"),
                                ("publish_lora","dog"), ("execute",""), ("review",None)]:
            self.assertEqual(ask(action,subject)["action"], "clarify")
        with self.assertRaises(ValueError):
            director_chat.translate(p, " ", None)

    def test_approved_projection_reuses_verified_source_without_training(self):
        master = dict(sha256="source",role="silhouette_profile")
        a = dict(id="beast",kind="character",form="shadow",name="Beast",
                 approved=dict(version=1,form="shadow",kind="character",images=[master]))
        design = dict(approved=True,version=1,source="source",description="A projected shadow",
                      outline={"sha256":"outline"},preview={"sha256":"preview"})
        p = dict(mode="silent",assets={"beast":a},shadow_designs={"beast":design})
        before = copy.deepcopy(p)
        self.assertTrue(preparation.readiness(p)[0]["fixed_shadow"])
        with patch("studio.projection.media.verify") as verify:
            applied = projection.with_designs(p)["assets"]["beast"]["approved"]
            self.assertEqual(verify.call_count,2)
            self.assertEqual(applied["images"][0]["sha256"],"preview")
            self.assertEqual(applied["shadow_outline"]["sha256"],"outline")
        self.assertEqual(p,before)
        a["approved"]["version"]=2
        self.assertIsNone(projection.locked_design(p,"beast"))
        self.assertNotEqual(preparation.readiness(p)[0]["stage"],"ready")
