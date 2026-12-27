import tempfile
import unittest
from pathlib import Path
from PIL import Image,ImageDraw
from studio import ember_title,projection,typography


class ProjectionTitleTests(unittest.TestCase):
    def test_title_splash_has_one_impact_and_clears_for_credits(self):
        frames=[ember_title.ink_spray((512,288),n,126) for n in (0,32,65,125)]
        self.assertIsNone(frames[0].getbbox())
        self.assertTrue(frames[1].getbbox())
        self.assertEqual(frames[1].tobytes(),frames[2].tobytes())
        self.assertIsNone(frames[-1].getbbox())

    def test_feature_reveal_only_composites_four_patches(self):
        from studio import feature_reveal
        marks={k:((2,2,40,25),(8,8,40,25),6) for k in ("left_eye","right_eye","mouth","nose")}
        g=feature_reveal.graph("body","face",marks)
        self.assertEqual(g["left_eye"]["inputs"]["destination"],["performer",0])
        self.assertEqual([k for k,v in g.items() if v["class_type"]=="ImageCompositeMasked"],list(marks))
        self.assertEqual(g["result"]["inputs"]["images"],["nose",0])
        with self.assertRaises(ValueError):
            feature_reveal.graph("body","face",dict(marks,jaw=marks["mouth"]))

    def test_shadow_must_connect_to_wall_edge(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"shape.png"
            img=Image.new("L",(1024,576),255)
            draw=ImageDraw.Draw(img)
            draw.ellipse((150,120,700,450),fill=0)
            img.save(path)
            self.assertIsNone(projection.matte(path))
            draw.rectangle((530,205,1023,421),fill=0)
            img.save(path)
            mask=projection.matte(path)
            self.assertIsNotNone(mask)
            self.assertEqual(mask.getpixel((0,500)),0)
            self.assertEqual(mask.getpixel((580,320)),255)

    def test_white_title_uses_exact_mask_then_fades_to_black(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            layer=Image.new("RGBA",(160,90))
            layer.putpixel((80,45),(0,0,0,255))
            ember_title.render(layer,base,32)
            with Image.open(base/"frame-0013.png") as pic:
                self.assertEqual(pic.getpixel((80,45)),(248,247,241))
            with Image.open(base/"frame-0031.png") as pic:
                self.assertIsNone(pic.getbbox())

    def test_ember_scene_picks_post_render_without_touching_story_footage(self):
        from studio import story_rhythm,black_hold
        shots=[dict(id=str(i),incoming=dict(location_id="set"),outgoing=dict(location_id="set"),duration=3) for i in range(4)]
        shots[0]["image_prompt"]="Lightning on the cracked wall."
        shots[1]["image_prompt"]="A cast shadow on the same wall."
        shots[2]["motion_prompt"]="Fade to black with sparks. Clear center for title."
        state=dict(shots=shots,titles=[dict(start=6,end=9,look="ink"),dict(start=9,end=12,look="white")])
        state["production_bible"]=dict(light_reveals=story_rhythm.light_reveals(state))
        self.assertTrue(black_hold.requested(state,2))
        cue=typography.shadow_titles(state)[0]
        self.assertEqual(cue["background"],"embers")
        self.assertEqual(cue["black_before"],18)
        shots[2]["incoming"]["cast"]=["person"]
        self.assertFalse(black_hold.requested(state,2))
        self.assertNotIn("background",story_rhythm.light_reveals(state)[2])

    def test_flash_only_on_scheduled_title(self):
        state=dict(shots=[],titles=[dict(start=2,end=4,look="ink"),dict(start=4,end=6,look="white")],
                   production_bible=dict(light_reveals=[dict(beat="title",frame=48)]))
        title,credit=typography.shadow_titles(state)
        self.assertTrue(title["lightning"])
        self.assertNotIn("lightning",credit)
        self.assertNotIn("lightning",state["titles"][0])
