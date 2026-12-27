import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from studio import direction_prompt, director, preparation, film_skills
from studio.atomic_write import atomic_write_json
from studio.service import Studio
from studio.store import Store,Conflict


class DirectionTest(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store=Store(temp.name)
        self.engine=Mock(config={})
        self.app=Studio(self.store,self.engine)
        self.engine.directory.side_effect=lambda job: self.app.project_root(job["project_id"])/"jobs"/job["id"]
        def setup(p):
            p["assets"]={k:dict(id=k,kind=kind,name=k,approved={"version":1}) for k,kind in
                         [("hall","location"),("solo","character")]}
            p["director"]=dict(job="original",brief="dance",basis=director.basis(p),film=dict(path="old.mp4"))
        self.project=self.store.create("Music","An empty hall","silent",initialize=setup)
        self.root=self.app.project_root(self.project["id"])/"jobs"/"original"
        self.root.mkdir(parents=True)
        ids=["a","b","c"]
        self.state=dict(shots=[dict(id=k,duration=2,relation="continue" if k=="b" else "new_scene",
                        asset_ids=["hall"],outgoing={"location_id":"hall"}) for k in ids],
                        rows=[dict(id=k,summary="Empty",duration=2) for k in ids],
                        takes={k:dict(audio=k,video_pass=True) for k in ids},reviews=[],models={})
        atomic_write_json(self.root/"cut.json",self.state)
        self.change=dict(opening="One singer-dancer",motion="Turn",ending="Still",camera="Tilt",
                         lighting="Selective rim light",assets=["hall","solo"],relation="new_scene")

    def test_preview_apply_resume_and_stale(self):
        self.engine.text.side_effect=[dict(text=json.dumps(i)) for i in (
            dict(shots=["a"],intent="One performer"),dict(a=self.change))]
        p=self.project
        res=self.app.command(p["id"],dict(action="preview_direction",instruction="Only one singer",revision=p["revision"]))
        self.app.tick()
        job=self.store.job(res["job"]["id"])
        self.assertEqual(job["status"],"completed",job["error"])
        p=self.store.get(p["id"])
        self.assertIn("film",p["director"])
        self.assertEqual(p["direction_preview"]["dirty"],["a","b"])
        saved=self.app.command(p["id"],dict(action="apply_direction",target=job["id"],revision=p["revision"]))["project"]
        self.assertNotIn("film",saved["director"])
        self.assertEqual(json.loads((self.root/"cut.json").read_bytes()),self.state)
        state=direction_prompt.load(self.app,saved)
        self.assertEqual(state["takes"]["a"]["audio"],"a")
        self.assertNotIn("video_pass",state["takes"]["b"])
        self.assertTrue(state["takes"]["c"]["video_pass"])
        self.assertEqual(state["rows"][0]["cast"],["solo"])
        self.assertTrue(state["rows"][0]["scene_bible"]["direction_override"])
        with self.assertRaises(Conflict):
            direction_prompt.apply(self.app,saved,job["id"])

    def test_unknown_actor_and_preparation(self):
        with self.assertRaises(ValueError):
            direction_prompt.revise(self.project,self.state,dict(a=dict(self.change,assets=["hall","alien"])),"job","test")
        preparation.require_ready(self.project)
        with self.assertRaises(ValueError):
            preparation.require_ready(dict(self.project,preparation_required=True))
        skills=film_skills.select(dict(image_prompt="One singer-dancer in silhouette in a dark room"))
        self.assertIn("solo",skills)
        self.assertIn("low_key",skills)
        self.assertIn("projection",film_skills.select(dict(wall_plate=True)))
