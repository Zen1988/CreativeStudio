"""Reviewed character datasets and a pinned, isolated AI Toolkit trainer."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import uuid
from PIL import Image
from studio.atomic_write import atomic_write_json
from . import contracts, media
from .comfy import Pending, Uncertain

FAMILY='flux2_klein_4b'
BASE='black-forest-labs/FLUX.2-klein-base-4B'
FAMILIES={FAMILY:BASE,'flux3':'black-forest-labs/flux-3-image-klein-base'}
VIEWS=('neutral portrait, front view','neutral portrait, side view','full body, plain clothes, standing outdoors','medium shot walking in rain, serious expression')


class TrainingCancelled(Exception):pass


def settings(data,asset):
    family=data.get('family',FAMILY)
    if family not in FAMILIES: raise ValueError('Unsupported training model family.')
    trigger=str(data.get('trigger') or 'studio_'+asset['id']).strip()
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{2,79}',trigger):
        raise ValueError('Use a unique trigger containing 3–80 letters, numbers or underscores.')
    steps=int(data.get('steps',1000)); rank=int(data.get('rank',16)); resolution=int(data.get('resolution',512))
    if not 1<=steps<=4000 or rank not in {4,8,16,32} or resolution not in {512,768,1024}:
        raise ValueError('Training: steps 1–4000, rank 4/8/16/32, resolution 512/768/1024.')
    available={r['path']:r for r in (asset.get('approved') or {}).get('images',[]) if r.get('role')!='design_sheet'}
    available.update({r['path']:r for r in asset.get('training_images',[])})
    rows=[]; seen=set()
    for row in data.get('images',[]):
        path=row.get('path'); source=available.get(path)
        if not source or row.get('reviewed') is not True:
            raise ValueError('Select individually reviewed single-person training references.')
        media.verify(source)
        digest=source['sha256']
        if digest in seen: raise ValueError('Duplicate training images are not allowed.')
        caption=str(row.get('caption','')).strip()
        if trigger not in caption or not 8<=len(caption)<=2000:
            raise ValueError('Each caption must describe the image and contain the trigger.')
        with Image.open(path) as image:
            if min(image.size)<256: raise ValueError('Training images must be at least 256 pixels on each side.')
        rows.append({**source,'caption':caption,'reviewed':True}); seen.add(digest)
    if len(rows)<5 or len(rows)>100:
        raise ValueError('Select 5–100 unique reviewed images. More varied approved images are preferable to near-duplicates.')
    if data.get('reviewed_dataset') is not True:
        raise ValueError('Confirm the complete dataset has one correct identity and no deformed faces or multi-view sheets.')
    return {'version':1,'family':family,'base_model':FAMILIES[family],'trigger':trigger,'steps':steps,'rank':rank,
            'resolution':resolution,'seed':42,'images':rows,'asset_version':asset['approved']['version'],
            'dataset_reviewed':True}


def fingerprint(asset):
    return contracts.digest([asset.get('lora_training'),(asset.get('approved') or {}).get('version')])


def config_for(spec,dataset,output,name):
    step=spec['steps']
    return {'job':'extension','config':{'name':name,'process':[{'type':'sd_trainer','training_folder':str(output),
        'device':'cuda:0','trigger_word':spec['trigger'],
        'network':{'type':'lora','linear':spec['rank'],'linear_alpha':spec['rank']},
        'save':{'dtype':'float16','save_every':min(250,step),'max_step_saves_to_keep':2},
        'datasets':[{'folder_path':str(dataset),'caption_ext':'txt','caption_dropout_rate':0.05,'cache_latents_to_disk':True,'resolution':[spec['resolution']]}],
        'train':{'batch_size':1,'steps':step,'gradient_checkpointing':True,'train_unet':True,'train_text_encoder':False,
                 'noise_scheduler':'flowmatch','timestep_type':'weighted','optimizer':'adamw8bit','lr':0.0001,'dtype':'bf16',
                 'skip_first_sample':True,'disable_sampling':True},
        'model':{'name_or_path':spec['base_model'],'arch':spec['family'],'quantize':True,'quantize_te':True,'qtype':'qfloat8','low_vram':True},
        'sample':{'sampler':'flowmatch','sample_every':min(250,step),'width':512,'height':512,'prompts':[spec['trigger']+', '+v for v in VIEWS],'seed':42,'guidance_scale':4,'sample_steps':20}}]},
        'meta':{'name':name,'version':'1.0','studio_dataset':contracts.digest(spec)}}


def validate_weights(path,family=FAMILY):
    path=Path(path)
    with path.open('rb') as source:
        raw=source.read(8)
        if len(raw)!=8: raise ValueError('Invalid safetensors file.')
        size=struct.unpack('<Q',raw)[0]
        if size>16*1024*1024: raise ValueError('Invalid safetensors header size.')
        header=json.loads(source.read(size))
    tensors={k:v for k,v in header.items() if k!='__metadata__'}
    if not tensors or not any('lora' in k.lower() for k in tensors):
        raise ValueError('Output is not a LoRA safetensors checkpoint.')
    if not any('lora_A' in k or 'lora_down' in k for k in tensors) or not any('lora_B' in k or 'lora_up' in k for k in tensors):
        raise ValueError('LoRA checkpoint is missing its paired adapter matrices.')
    for value in tensors.values():
        offsets=value.get('data_offsets',[])
        if len(offsets)!=2 or not 0<=offsets[0]<=offsets[1]<=path.stat().st_size-8-size:
            raise ValueError('LoRA tensor data is incomplete.')
    return {'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'family':family,'tensor_count':len(tensors)}


def backend_status(config):
    return {'ready':bool(config.get('verified') and config.get('python') and Path(config['python']).is_file() and config.get('toolkit') and (Path(config['toolkit'])/'run.py').is_file()),
            'family':config.get('default_family',FAMILY),'supported_families':list(FAMILIES),'default_family':config.get('default_family',FAMILY),'base_model':FAMILIES[config.get('default_family',FAMILY)],'python':config.get('python',''),'toolkit':config.get('toolkit','')}


def require_models(backend,family):
    profile=(backend.get('model_paths') or {}).get(family) or {}
    for key in ('base','text_encoder','vae'):
        if not profile.get(key) or not Path(profile[key]).is_file():
            raise ValueError(f'Training {family}: download/configure the {key} weights first. No gated download will be attempted automatically.')
    return profile


def train(engine,job,asset):
    backend=engine.config.get('lora_training') or {}
    if not backend_status(backend)['ready']:
        raise ValueError('LoRA trainer is not installed/configured. See the trainer setup status.')
    directory=engine.directory(job)
    result=directory/'training_result.json'
    if result.exists():
        value=json.loads(result.read_text(encoding='utf-8'))
        if value.get('cancelled'):raise TrainingCancelled('Training cancelled by the user; partial checkpoints were not published.')
        if value.get('error'): raise ValueError(value['error'])
        return value
    marker=directory/'training_started.json'
    if marker.exists():
        pid=json.loads(marker.read_text()).get('pid')
        if not pid:raise Uncertain('Training launch was interrupted. Inspect training_worker.log before resolving; no automatic duplicate launch.')
        if os.name=='nt':
            import ctypes
            handle=ctypes.windll.kernel32.OpenProcess(0x1000,False,pid)
            if handle: ctypes.windll.kernel32.CloseHandle(handle); raise Pending('LoRA training is running; see training.log.')
        else:
            try: os.kill(pid,0); raise Pending('LoRA training is running.')
            except ProcessLookupError: pass
        raise Uncertain('Training worker ended without a result. Inspect training.log before retrying.')
    if not engine.client.idle(): raise Pending('Waiting for ComfyUI before LoRA training.')
    engine.client.request('/free',{'unload_models':True,'free_memory':True})
    spec=asset['lora_training']; dataset=directory/'dataset'; dataset.mkdir(exist_ok=True)
    for index,row in enumerate(spec['images']):
        original=Path(media.verify(row)); name=f'{index:03d}'+original.suffix.lower()
        shutil.copy2(original,dataset/name)
        (dataset/f'{index:03d}.txt').write_text(row['caption'],encoding='utf-8')
    atomic_write_json(str(directory/'dataset_manifest.json'),spec)
    cfg=config_for(spec,dataset,directory/'output','character_'+job['id'].replace('-',''))
    paths=require_models(backend,spec['family'])
    model=cfg['config']['process'][0]['model']
    model['name_or_path']=paths['base']
    if spec['family']=='flux3':
        model.update(te_name_or_path=paths['text_encoder'],model_kwargs={'ae_path':paths['vae']})
    else:
        model['vae_path']=paths['vae']
    atomic_write_json(str(directory/'train_config.json'),cfg)
    request={'toolkit':backend['toolkit'],'config':str(directory/'train_config.json'),'directory':str(directory),'steps':spec['steps'],
             'trigger':spec['trigger'],'family':spec['family'],'source_basis':fingerprint(asset),'backend_revision':backend.get('revision','')}
    atomic_write_json(str(directory/'training_request.json'),request)
    flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    atomic_write_json(str(marker),{'state':'launching'})
    with (directory/'training_worker.log').open('wb') as log:
        process=subprocess.Popen([backend['python'],'-X','utf8','-B',str(Path(__file__).parent/'lora_worker.py'),str(directory/'training_request.json')],
                                 stdout=log,stderr=log,creationflags=flags)
    atomic_write_json(str(marker),{'pid':process.pid})
    raise Pending('LoRA training started in the shared GPU queue.')


def evaluate(engine,job,asset,run):
    backend=engine.config.get('lora_training') or {}
    root=Path(backend.get('comfy_lora_dir',''))
    if not backend.get('comfy_lora_dir') or not root.is_dir(): raise ValueError('Configure the ComfyUI LoRA directory for evaluation.')
    if run['family']!=model_family(engine.config['image']['unet_name']):
        raise ValueError('Evaluation must use the same model family as the trained LoRA. Switch to compatible image weights first.')
    weights=validate_weights(run['weights']['path'],run['family'])
    if weights['sha256']!=run['weights']['sha256']: raise ValueError('Training weights changed after training.')
    relative=Path('CreativeStudio')/'candidates'/run['job_id']/'identity.safetensors'
    dest=root/relative; dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists(): shutil.copy2(weights['path'],dest)
    if engine.config.get("refresh_bridge"):
        engine.client.request('/creative_studio/refresh_models',{'categories':['loras']})
    directory=engine.directory(job); checkpoint=directory/'evaluation.json'
    images=json.loads(checkpoint.read_text()) if checkpoint.exists() else []
    for index,view in enumerate(VIEWS[len(images):],start=len(images)):
        child={**job,'id':str(uuid.uuid5(uuid.UUID(job['id']),str(index))),
               'image_overrides':{'use_custom_loras':True,'lora_count':1,'lora_1':relative.as_posix(),'strength_1':0.8},'image_size':[768,768],'full_scene_caption':True}
        prompt=(f"A photographic single-subject evaluation image of {run['trigger']}: {asset['approved']['description']}. "
                f"The requested framing and action are: {view}. The trained individual is the only main subject in the frame. "
                "Natural facial anatomy and the same recognizable identity are visible, with relaxed closed lips and a serious expression. "
                "Soft natural illumination reveals facial structure without harsh shadows. The background is uncluttered and visually separate from the subject. "
                "The profile view shows only a single side of one head, not multiple views; the full-body view includes the complete body and feet. "
                "For the rainy walking view, the background is a quiet outdoor lane with wet pavement and diffuse daylight. "
                "Clothing belongs to this individual, with clear fabric texture and natural proportions. No text, collage, duplicated people or additional faces are present.")
        image=engine.image(child,prompt,[],seed=1000+index)
        images.append({**media.import_file(engine.directory(job).parents[1],image['path'],'image'),'test':view,'seed':1000+index,'lora_bindings':image.get('lora_bindings',[])})
        atomic_write_json(str(checkpoint),images)
    return {'job_id':run['job_id'],'images':images,'model':engine.config['image']['unet_name'],'weights_sha256':weights['sha256'],
            'adapter_graph_verified':all(len(row.get('lora_bindings',[]))==1 for row in images)}


def model_family(name):
    value=name.lower()
    if 'flux3' in value or 'flux-3' in value or 'flux_3' in value: return 'flux3'
    if 'klein' in value and '4b' in value: return FAMILY
    return 'unknown'


def publish(config,asset,run):
    evaluation=run.get('evaluation') or {}
    if run['steps']<200: raise ValueError('Short smoke-test training runs cannot be published. Train at least 200 steps and evaluate the result.')
    if len(evaluation.get('images',[]))!=len(VIEWS) or evaluation.get('weights_sha256')!=run['weights']['sha256']:
        raise ValueError('Complete and review all four held-out evaluation images before publishing.')
    if evaluation.get('adapter_graph_verified') is not True:
        raise ValueError('LoRA loading was not verified in the evaluation graphs. Rerun evaluation; image generation alone is not an adapter test.')
    if evaluation.get('model')!=config['image']['unet_name'] or model_family(evaluation['model'])!=run['family']:
        raise ValueError('Evaluate the LoRA using the current compatible generation model before publishing.')
    for image in evaluation['images']: media.verify(image)
    weights=validate_weights(run['weights']['path'],run['family'])
    if weights['sha256']!=run['weights']['sha256']: raise ValueError('LoRA weights changed; evaluation is invalid.')
    root=Path(config['lora_training']['comfy_lora_dir'])
    if not root.is_dir(): raise ValueError('ComfyUI LoRA directory is unavailable.')
    relative=Path('CreativeStudio')/'published'/asset['id']/(run['job_id']+'.safetensors')
    dest=root/relative; dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(weights['path'],dest)
    return {**weights,'path':str(dest),'name':relative.as_posix(),'trigger':run['trigger'],'job_id':run['job_id'],'model':evaluation['model'],'strength':0.8}
