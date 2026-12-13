"""Validate installed FLUX 3 files before changing the local Studio profile."""
import argparse
import json
from pathlib import Path
from studio.atomic_write import atomic_write_json
from .comfy import Client
from .flux3 import FILES


def check(config):
    client=Client(config.get('comfy_url','http://127.0.0.1:8188'))
    registry=client.request('/object_info')
    for name in ('CLIPLoader','BasicScheduler','CFGGuider','EmptyFlux2LatentImage'):
        if name not in registry: raise ValueError('ComfyUI lacks '+name)
    if 'flux3' not in registry['CLIPLoader']['input']['required']['type'][0]:
        raise ValueError('This ComfyUI version lacks native FLUX 3 text encoding.')
    for setting,node,field in (('unet_name','UNETLoader','unet_name'),('clip_name','CLIPLoader','clip_name'),('vae_name','VAELoader','vae_name')):
        if FILES[setting] not in registry[node]['input']['required'][field][0]:
            raise ValueError('Download the official model file first: '+FILES[setting])
    return {**config,'image':{**config.get('image',{}),**FILES}}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--apply',action='store_true')
    args=parser.parse_args();path=Path(args.config)
    old=json.loads(path.read_text(encoding='utf-8'));new=check(old)
    if args.apply:
        backup=path.with_name(path.name+'.before-flux3.json')
        if not backup.exists():atomic_write_json(str(backup),old)
        atomic_write_json(str(path),new)
    print('FLUX 3 profile '+('saved; restart idle Studio to load it' if args.apply else 'validated; configuration unchanged'))


if __name__=='__main__':main()
