import copy
import unittest
from studio.flux3 import graph_for_flux3


class Flux3Tests(unittest.TestCase):
    def test_native_clip_sampler_and_model_scheduler_are_adapted_together(self):
        graph={'clip':{'class_type':'CLIPLoader','inputs':{'clip_name':'qwen3vl.safetensors','type':'flux2'}},
               'guide':{'class_type':'CFGGuider','inputs':{'model':['lora',0],'cfg':1}},
               'schedule':{'class_type':'Flux2Scheduler','inputs':{'width':1024,'height':576,'steps':8}},
               'sampler':{'class_type':'KSamplerSelect','inputs':{'sampler_name':'dpmpp_sde'}}}
        original=copy.deepcopy(graph)
        result=graph_for_flux3(graph)
        self.assertEqual(graph,original)
        self.assertEqual(result['clip']['inputs']['type'],'flux3')
        self.assertEqual(result['schedule']['class_type'],'BasicScheduler')
        self.assertEqual(result['schedule']['inputs']['model'],['lora',0])
        self.assertEqual(result['schedule']['inputs']['steps'],16)
        self.assertEqual(result['sampler']['inputs']['sampler_name'],'euler')

    def test_fixed_evaluation_caption_does_not_reload_planning_model(self):
        import tempfile,uuid
        from pathlib import Path
        from unittest.mock import Mock
        from studio.engine import LiveEngine
        from studio.comfy import Pending
        with tempfile.TemporaryDirectory() as root:
            engine=LiveEngine(Path(root),{'image':{'clip_name':'encoder','vae_name':'vae','unet_name':'flux3-image-klein-int8-convrot.safetensors'}})
            engine.text=Mock(side_effect=AssertionError('Fixed captions must not reload the LLM'))
            engine.client=Mock()
            engine.client.graph.side_effect=Pending('Submitted')
            with self.assertRaises(Pending):
                engine.image({'id':str(uuid.uuid4()),'project_id':'test','full_scene_caption':True},'A complete photographic scene description.',[])
            engine.text.assert_not_called()
            self.assertEqual(engine.client.graph.call_args.args[1]['caption']['inputs']['text'],'A complete photographic scene description.')
