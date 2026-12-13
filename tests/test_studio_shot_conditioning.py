import unittest
from studio.shot_conditioning import constraints, image_inputs, restage_body, build_profiles, video_prompt
from tests.test_studio_production import shot_plan


class ConditioningTests(unittest.TestCase):
    def setUp(self):
        self.shot = shot_plan(False)['shots'][0]
        self.assets = {
            'lin': {'name':'Lin','kind':'character','description':'Chinese woman','images':[{'role':'design_sheet','path':'lin.png'}],
                    'clarifications':{'ending':{'answer':'The bad person is smiling at the end'}}},
            'tower': {'name':'Tower','kind':'location','description':'Old wall','images':[{'path':'tower.png'}]}}

    def test_final_expression_answer_does_not_leak_into_early_shots(self):
        prompt, refs = image_inputs(self.shot,self.assets,'cinematic')
        self.assertNotIn('bad person',prompt)
        self.assertIn('neutral or serious',prompt)
        self.assertEqual(len(refs),2)

    def test_scripted_smile_is_preserved_only_for_its_subject(self):
        self.shot['image_prompt']='Lin faces a mirror. Her reflection smiles while she looks afraid.'
        rule=constraints(self.shot,self.assets)
        self.assertIn('smiling reflection does not make the real person smile',rule)
        self.assertNotIn('neutral or serious',rule)

    def test_shadow_uses_one_outline_reference_and_wall_material_rules(self):
        self.assets['lin'].update(form='shadow',description='Physical monster with many sharp teeth',images=[{'role':'design_sheet','path':'sheet.png'},{'role':'silhouette_profile','path':'profile.png'}])
        self.shot['image_prompt']='A horned wolf shadow on a damp wall.'
        self.shot['incoming']['cast']=self.shot['outgoing']['cast']=[]
        prompt,refs=image_inputs(self.shot,self.assets,'cinematic')
        self.assertEqual(refs[0]['path'],'profile.png')
        self.assertNotIn('Physical monster with many sharp teeth',prompt)
        self.assertIn('Plaster texture, cracks and rain streaks continue',prompt)
        self.assertIn('no animal materializes',prompt)

    def test_pov_and_offscreen_cast_do_not_receive_body_reference(self):
        self.shot['image_prompt']='First-person POV moving into the alley.'
        prompt,refs=image_inputs(self.shot,self.assets,'cinematic')
        self.assertEqual([r['path'] for r in refs],['tower.png'])
        self.assertIn('observer is behind the camera',prompt)
        self.shot['image_prompt']='An empty room.'
        self.shot['incoming']['cast']=self.shot['outgoing']['cast']=[]
        self.assertEqual(len(image_inputs(self.shot,self.assets,'')[1]),1)

    def test_explicit_no_smile_keeps_neutral_policy(self):
        self.shot['image_prompt']='Lin, not smiling, stands by the wall.'
        self.assertIn('neutral or serious',constraints(self.shot,self.assets))

    def test_generation_uses_single_character_and_location_views(self):
        self.assets['lin']['images'].append({'role':'full_body_front','path':'one_lin.png'})
        self.assets['tower']['images'].append({'role':'establishing_wide','path':'one_view.png'})
        prompt,refs=image_inputs(self.shot,self.assets,'')
        self.assertEqual([r['path'] for r in refs],['one_lin.png','one_view.png'])
        self.assertIn('exactly ONE of each named individual',prompt)
        self.shot['image_prompt']='First-person POV following Lin into the alley.'
        self.assertEqual(len(image_inputs(self.shot,self.assets,'')[1]),2)

    def test_restage_reclaims_the_scene_slot_for_full_body(self):
        self.shot.update(image_prompt="Lin crouches",relation="new_scene",body_restage=True,simplify_cast=True)
        self.assets["lin"]["images"]=[{"role":"identity_photo","path":"face.png"}]
        self.assertFalse(restage_body(self.shot,self.assets))
        self.assets["lin"]["images"].append({"role":"full_body_front","path":"build.png"})
        self.assets["object"]={"name":"Torch","kind":"prop","description":"torch","images":[{"path":"torch.png"}]}
        self.assertTrue(restage_body(self.shot,self.assets))
        prompt,refs=image_inputs(self.shot,self.assets,"")
        self.assertEqual([r["path"] for r in refs],["face.png","tower.png","torch.png","build.png"])
        self.assertIn("staggered legs",prompt)
        self.shot["relation"]="continue"
        self.assertFalse(restage_body(self.shot,self.assets))

    def test_first_take_uses_published_height_and_build_in_both_prompts(self):
        actor=self.assets["lin"]
        actor.update(description="成年侦探，约 164 厘米。 Visible reference details (written direction takes priority): guessed tall.",
                     design_spec={"body":"slight build"})
        for caption in (image_inputs(self.shot,self.assets,"")[0],video_prompt(self.shot,self.assets)):
            self.assertIn("slight build",caption)
            self.assertIn("164 厘米",caption)
        self.assertNotIn("guessed",str(build_profiles(self.shot,self.assets)))
        actor.update(description="Adult with dwarfism.",design_spec={},design_notes="height: 125 cm\nbuild: short limbs")
        prompt=video_prompt(self.shot,self.assets)
        self.assertIn("125 cm",prompt)
        self.assertIn("short limbs",prompt)
        self.assertIn("dwarfism",prompt)
        self.assertNotIn("164",prompt)
