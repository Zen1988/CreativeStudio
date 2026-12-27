import unittest
from PIL import Image
from studio import character_angles, film_skills, preparation, ember_title, typography


class RevealSkillTests(unittest.TestCase):
    def test_performer_and_feature_donor_are_distinct(self):
        def entry(name):
            return dict(kind="character",name=name,approved=dict(name=name,images=[
                dict(role="identity_photo",sha256=name)]))
        p=dict(assets={k:entry(k) for k in ("lead","guest","masked")},
               performance_roles=dict(masked=dict(body="lead")),mode="music")
        self.assertEqual(set(character_angles.inputs(p,"")),{"lead","guest"})
        self.assertEqual(len(preparation.readiness(p)),2)
        shot=dict(asset_ids=["lead"],performance_spec=dict(actor="lead",body="lead",
                  outfit="ivory",hair="tied",features="guest"))
        cast=film_skills.cast_for_shot(shot,p)
        self.assertEqual(list(cast),["lead"])
        self.assertEqual(cast["lead"]["images"],p["assets"]["lead"]["approved"]["images"])
        self.assertIn("feature_reveal",film_skills.select(shot))

    def test_ink_placement_and_fade(self):
        blank=Image.new("RGB",(640,360))
        first=ember_title.brush_impact(blank,0,120,placement="left")
        last=ember_title.brush_impact(blank,119,120,placement="left")
        self.assertFalse(first.getbbox() or last.getbbox())
        hit=ember_title.brush_impact(blank,48,120,placement="left")
        self.assertTrue(any(r>80 and g<16 for r,g,b in hit.crop((0,0,320,360)).getdata()))
        self.assertTrue(any(g>180 for r,g,b in hit.crop((320,0,640,360)).getdata()))
        cues=typography.shadow_titles(dict(shots=[],production_bible=dict(ink_title_splash="left"),
                    titles=[dict(look="ink"),dict(look="white")]))
        self.assertEqual(cues[0]["ink_splash"],"left")
        self.assertNotIn("ink_splash",cues[1])

    def test_diffusion_is_confined_to_lower_mask(self):
        g=character_angles.shadow_graph("shape","wall",size=(1216,736),
                        floor=(696,611,101,46),leg_fade=(397,34,.78))
        self.assertEqual(g["leg_zone"]["inputs"]["y"],397)
        self.assertEqual(g["composite"]["inputs"]["mask"],["faded",0])
        self.assertEqual(g["composite"]["inputs"]["destination"],["ground",0])
