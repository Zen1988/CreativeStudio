import json
import tempfile
import unittest
from pathlib import Path

from studio import director


class ScreeningLibraryTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.folder=self.root/"jobs"/"direct"
        self.folder.mkdir(parents=True)
        (self.root/"media").mkdir()
        self.state=dict(rows=[],shots=[],takes={},reviews=[])

    def media(self,key,suffix=".png"):
        path=self.root/"media"/(key*64+suffix)
        path.touch()
        return dict(path=str(path),sha256=key*64)

    def screen(self):
        (self.folder/"cut.json").write_text(json.dumps(self.state))
        return director.screening(self.folder,dict(id="direct",status="running"))

    def test_exact_guide_and_separate_image_reviews(self):
        old=self.media("a",".jpg")
        replacement=self.media("b")
        video=self.media("c",".mp4")
        self.state["takes"]["shot_029"]=dict(image=replacement,image_pass=True)
        row=dict(id="shot_029",attempt=1,decision="repair",stage="image")
        self.state["reviews"]=[
            dict(row,sha256=old["sha256"],decision="pass"),
            dict(row,stage="video",sha256=video["sha256"],guide_sha256=old["sha256"],superseded_by_split=True),
            dict(row,sha256=replacement["sha256"],attempt=2,evidence="Different wall"),
            dict(row,sha256="../outside"),dict(row,sha256="d"*64)]
        result=self.screen()
        self.assertEqual([r["order"] for r in result["images"]],[0,2])
        self.assertEqual(result["images"][1]["evidence"],"Different wall")
        self.assertEqual(result["clips"][0]["starting_image"],old["path"])
        self.assertTrue(result["clips"][0]["earlier"])
        self.assertFalse(result["images"][1]["earlier"])
        self.state["reviews"][1].pop("guide_sha256")
        self.assertIsNone(self.screen()["clips"][0]["starting_image"])

    def test_held_source_is_not_also_pending(self):
        image=self.media("e")
        self.state["takes"]["s"]=dict(image=image,hold={"family":"image"})
        self.state["reviews"]=[dict(id="s",stage="image",sha256=image["sha256"],attempt=2,decision="repair")]
        self.assertEqual([r["decision"] for r in self.screen()["images"]],["repair"])

    def test_include_other_pending_batch_members(self):
        guide=self.media("a")
        self.state["takes"]={
            "shot_003":dict(image=guide,image_pass=True,video=self.media("b",".mp4")),
            "shot_004":dict(image=self.media("c"),attempts={"image":2}),
            "shot_005":dict(image=self.media("d"),image_pass=True,video_pass=True)}
        result=self.screen()
        self.assertEqual(len(result["images"]),1)
        self.assertEqual(result["images"][0]["attempt"],3)
        self.assertEqual(result["clips"][0]["decision"],"pending")
        self.assertEqual(result["clips"][0]["starting_image"],guide["path"])
