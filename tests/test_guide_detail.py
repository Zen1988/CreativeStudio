import json
from pathlib import Path
import tempfile
import unittest
import uuid
from unittest.mock import Mock,patch

from PIL import Image

from studio import director,guide_detail,media,workflows
from studio.comfy import Client,Pending


class GuideDetailTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        def source(name,color):
            path=self.root/name
            Image.new("RGB",(320,180),color).save(path)
            return media.import_file(self.root,str(path),"image")
        self.a=source("a.png","red")
        self.b=dict(source("b.png","blue"),source="post_approach")
        self.take=dict(image_pass=True,image=self.a,exit_plan=dict(source=self.a["sha256"],guide=self.b))
        self.job=dict(id=str(uuid.uuid4()),project_id="p",director=True)
        self.studio=Mock()
        self.studio.engine.directory.side_effect=lambda job:self.root
        self.studio._managed.side_effect=lambda pid,item,kind:media.import_file(self.root,item["path"],kind)

    def test_uses_separate_reference_latents_and_soft_schedules(self):
        graph=guide_detail.pair_graph(dict(opening=self.a,gatepost=self.b))
        for k,item in (("opening",self.a),("gatepost",self.b)):
            self.assertEqual(graph[k+"_source"]["inputs"]["image"],item["path"])
            self.assertEqual(graph[k+"_sample"]["inputs"]["latent_image"],[k+"_canvas",0])
            self.assertEqual(graph[k+"_canvas"]["inputs"]["pixels"],[k+"_full_size",0])
            self.assertEqual(graph[k+"_full_size"]["inputs"]["width"],2048)
            self.assertEqual(graph[k+"_full_size"]["inputs"]["height"],1152)
            self.assertEqual(graph[k+"_result"]["inputs"]["images"],[k+"_decode",0])
            for name,node in graph.items():
                if name.startswith(k+"_"):
                    for val in node["inputs"].values():
                        if isinstance(val,list):
                            self.assertTrue(val[0].startswith(k+"_"))
                            self.assertIn(val[0],graph)
        self.assertNotEqual(graph["opening_schedule"]["inputs"],graph["gatepost_schedule"]["inputs"])

    def test_pair_is_published_together_and_never_passes_an_image(self):
        path=self.root/"cut.json"
        path.write_text(json.dumps(dict(shots=[dict(id="a"),dict(id="b")],takes=dict(a=self.take))))
        original=path.read_bytes()
        client=self.studio.engine.client
        client.graph.return_value={k+"_result":dict(images=[dict(filename=k)]) for k in ("opening","gatepost")}
        def download(item,dst):
            Image.new("RGB",workflows.SHOT_STILL_SIZE,"black" if item["filename"]=="opening" else "white").save(dst)
        client.download.side_effect=download
        with patch.object(director.handoff,"active_exit",return_value=self.b):
            record=director.regenerate_guides(self.studio,self.job,"a")
        self.assertEqual(record["status"],"candidate")
        self.assertEqual(original,path.read_bytes())
        self.assertEqual(len(director.guide_references(self.root,"a",self.take)),2)
        self.take["exit_plan"]["guide"]=self.a
        self.assertFalse(director.guide_references(self.root,"a",self.take))

    def test_rejects_changed_or_unapproved_source(self):
        for take in (dict(self.take,image_pass=False),dict(self.take,image=self.b)):
            with self.assertRaises(ValueError):
                guide_detail.render(self.studio,self.job,"a",take)
        self.studio.engine.client.graph.assert_not_called()

    def test_only_queue_behind_named_running_video(self):
        client=Client()
        client.director_run=True
        queue=dict(queue_running=[[0,"live"]],queue_pending=[])
        client.request=Mock(side_effect=lambda path,*a:{"/history/pair":{},"/queue":queue,"/prompt":dict(prompt_id="pair")}[path])
        for parent in (None,"other"):
            with self.assertRaises(Pending):
                client.graph("pair",{},self.root,after_prompt=parent)
            self.assertFalse((self.root/"submission.json").exists())
        with self.assertRaises(Pending):
            client.graph("pair",{},self.root,after_prompt="live")
        self.assertTrue((self.root/"submission.json").exists())
        queue["queue_pending"]=[[1,"pair"]]
        with self.assertRaises(Pending):
            client.graph("pair",{},self.root,after_prompt="live")
        self.assertEqual(sum(call.args[0]=="/prompt" for call in client.request.call_args_list),1)
