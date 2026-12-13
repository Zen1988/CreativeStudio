"""Isolated ComfyUI extension: open Studio and start its existing project library."""
import importlib.util
import json
from pathlib import Path
import threading
import time
import folder_paths
from aiohttp import web
from server import PromptServer

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
WEB_DIRECTORY = "./web"


@PromptServer.instance.routes.post('/creative_studio/refresh_models')
async def refresh_models(request):
    if request.remote not in {'127.0.0.1','::1'} or (request.headers.get('Origin') and request.headers['Origin']!='http://'+request.host):
        return web.json_response({'error':'Local same-origin requests only'},status=403)
    data=await request.json()
    categories=data.get('categories',['loras'])
    allowed={'loras','diffusion_models','text_encoders','vae'}
    if not isinstance(categories,list) or not categories or any(category not in allowed for category in categories):
        return web.json_response({'error':'Unsupported model category'},status=400)
    folder_paths.cache_helper.clear()
    for category in categories:folder_paths.filename_list_cache.pop(category,None)
    return web.json_response({category:folder_paths.get_filename_list(category) for category in categories})


def start():
    try:
        settings = json.loads((Path(__file__).parent / "bridge.json").read_text(encoding="utf-8-sig"))
        root = Path(settings["repo"]).resolve()
        spec = importlib.util.spec_from_file_location("_creative_studio_startup", root / "studio" / "startup.py")
        startup = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(startup)
        config_path = root / "studio" / "config.local.json"
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
        # ComfyUI loads extensions before its HTTP listener is ready.
        for _ in range(300):
            if startup.comfy_available(config.get("comfy_url", "http://127.0.0.1:8188")):
                url = startup.ensure_studio(root, config_path, root / "studio_data", settings.get("port", 8767))
                print(f"[Creative Studio] Ready: {url}", flush=True)
                return
            time.sleep(1)
        print("[Creative Studio] ComfyUI API did not become ready. Use Start Creative Studio.cmd.", flush=True)
    except Exception as exc:
        print(f"[Creative Studio] Automatic startup failed: {exc}", flush=True)


threading.Thread(target=start, name="creative-studio-startup", daemon=True).start()
