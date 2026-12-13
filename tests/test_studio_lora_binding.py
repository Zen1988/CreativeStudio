import unittest
from unittest.mock import Mock
from studio.lora_binding import resolve, verify_graph
from studio.workflows import image


class LoraBindingTests(unittest.TestCase):
    def test_windows_paths_are_resolved_and_silent_fallback_is_blocked(self):
        client = Mock()
        path = r"CreativeStudio\candidates\identity.safetensors"
        client.request.return_value = {"LoraLoaderModelOnly":{"input":{"required":{"lora_name":[[path]]}}}}
        request = dict(width=1024,height=576,seed=42,prompt="Lin",unet_name="unet",vae_name="vae",
                       clip_name="clip",use_custom_loras=True,lora_count=1,lora_1=path.replace("\\","/"))
        resolve(client,request)
        client.request.assert_called_once_with("/object_info/LoraLoaderModelOnly")
        self.assertEqual(request["lora_1"],path)
        graph = image(request)
        verify_graph(graph, request)
        graph["adapter_1"]["inputs"]["strength_model"] = 0
        with self.assertRaisesRegex(ValueError,"dropped or changed"):
            verify_graph(graph,request)
        graph["guide"]["inputs"]["model"] = ["model",0]
        with self.assertRaisesRegex(ValueError,"dropped or changed"):
            verify_graph(graph,request)
        request["lora_1"] = "unknown.safetensors"
        with self.assertRaisesRegex(ValueError,"not registered"):
            resolve(client,request)
