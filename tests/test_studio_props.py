from pathlib import Path
import tempfile
import unittest
from PIL import Image, ImageChops
from studio.prop_design import label_box, render_label


class PropLetteringTests(unittest.TestCase):
    def test_exact_chinese_title_is_composited_inside_label_only(self):
        font = Path(r"C:\Windows\Fonts\msyh.ttc")
        if not font.exists():
            self.skipTest("Windows CJK font is not installed")
        with tempfile.TemporaryDirectory() as directory:
            source, target = Path(directory)/"blank.png", Path(directory)/"labelled.png"
            Image.new("RGB", (1024, 1024), "#8a6b42").save(source)
            render_label(source, target, "记录", "0.25,0.18,0.5,0.16", font)
            with Image.open(source) as before, Image.open(target) as after:
                bounds = ImageChops.difference(before, after).getbbox()
                self.assertIsNotNone(bounds)
                self.assertGreaterEqual(bounds[0], 256)
                self.assertGreaterEqual(bounds[1], 184)
                self.assertLessEqual(bounds[2], 769)
                self.assertLessEqual(bounds[3], 349)
                self.assertGreater(len(after.crop(bounds).getcolors(100000) or []), 3)

    def test_label_box_rejects_invalid_and_out_of_frame_coordinates(self):
        for value in ("bad", "0,0,1", "0.8,0,0.5,0.5", "0,0,-1,1", "nan,0,0.5,0.5"):
            with self.assertRaises(ValueError):
                label_box(value)

    def test_missing_font_produces_an_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "label_font"):
            render_label("unused.png", "unused-output.png", "记录", "0,0,1,1", "missing-font-file.ttf")

    def test_complex_title_uses_correct_font_glyphs_and_transparent_background(self):
        from studio.typography import render_title
        font = Path(r"C:\Windows\Fonts\simkai.ttf")
        if not font.exists():
            self.skipTest("Kai font is not installed")
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory)/"first.png", Path(directory)/"second.png"
            render_title("饕餮", first, font)
            render_title("饕餮", second, font)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            from studio.media import import_file
            managed = import_file(Path(directory)/"managed", str(first), "image")
            with Image.open(managed["path"]) as title:
                self.assertEqual(title.mode, "RGBA")
                self.assertEqual(title.getpixel((0, 0))[3], 0)
                bounds = title.getchannel("A").getbbox()
                self.assertIsNotNone(bounds)
                self.assertGreaterEqual(bounds[0], 99)
                self.assertLessEqual(bounds[2], 1437)


if __name__ == "__main__":
    unittest.main()
