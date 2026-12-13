import ast
import asyncio
from pathlib import Path
import unittest
from unittest.mock import Mock


class ModelRefreshTests(unittest.TestCase):
    def route(self):
        tree=ast.parse(Path('studio/comfy_bridge/__init__.py').read_text(encoding='utf-8'))
        fn=next(n for n in tree.body if isinstance(n,ast.AsyncFunctionDef) and n.name=='refresh_models')
        fn.decorator_list=[]
        paths=Mock();paths.filename_list_cache={'loras':'old'};paths.get_filename_list.return_value=['new_adapter.safetensors']
        web=Mock();web.json_response.side_effect=lambda data,status=200:(status,data)
        scope={'folder_paths':paths,'web':web}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'bridge_route','exec'),scope)
        return scope['refresh_models'],paths

    def request(self,remote='127.0.0.1',categories=None,origin=None):
        request=Mock(remote=remote,host='127.0.0.1:8188',headers={'Origin':origin} if origin else {})
        async def body():return {'categories':categories if categories is not None else ['loras']}
        request.json=body
        return request

    def test_refresh_is_local_scoped_and_clears_stale_registry(self):
        route,paths=self.route()
        status,result=asyncio.run(route(self.request()))
        self.assertEqual(status,200)
        self.assertEqual(result,{'loras':['new_adapter.safetensors']})
        self.assertNotIn('loras',paths.filename_list_cache)
        paths.cache_helper.clear.assert_called_once()
        self.assertEqual(asyncio.run(route(self.request(remote='192.0.2.1')))[0],403)
        self.assertEqual(asyncio.run(route(self.request(origin='https://untrusted.example')))[0],403)
        self.assertEqual(asyncio.run(route(self.request(categories=['../../private'])))[0],400)
