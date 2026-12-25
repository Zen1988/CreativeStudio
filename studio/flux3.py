"""Native FLUX 3 Comfy graph adaptation; weights remain user-installed."""
import copy
import json
from pathlib import Path

FILES={'unet_name':'flux3-image-klein-int8-convrot.safetensors',
       'clip_name':'qwen3vl_4b_bf16.safetensors','vae_name':'flux2-vae.safetensors'}
BASE="flux3-image-klein-base-bf16.safetensors"
# Model, sampling steps, guidance. Never apply a distilled schedule to Base.
PROFILES={"A":(FILES["unet_name"],16,1.0),"B":(FILES["unet_name"],24,1.0),
          "C":(FILES["unet_name"],32,1.0),"D":(BASE,50,3.5)}


def category(shot,assets):
    from . import shot_conditioning as conditioning
    people=conditioning.required_people(shot,assets)
    if not people:
        return "environment"
    if len(people)==1:
        return "solo"
    return "handoff" if conditioning.handoff(shot) else "ensemble"


def calibration(root,kind):
    """Optional local observations. The file cannot supply model paths or settings."""
    path=Path(root)/"flux3_calibration.json"
    try:
        data=json.loads(path.read_text(encoding="utf-8"))
        if data.get("version")!=1:
            return {}
        scores=data["scores"][kind]
        return {k:float(v) for k,v in scores.items()
                if k in PROFILES and type(v) in (int,float) and 0<=v<=1}
    except (OSError,ValueError,TypeError,KeyError,AttributeError):
        return {}


def select(state,shot,kind,available,prior):
    """Rank installed profiles by a small calibration prior and reviewed stills of this kind."""
    pool=[k for k,(name,_,_) in PROFILES.items() if name in available]
    if not pool:
        return None
    samples={k:[] for k in pool}
    tried=set()
    seen=set()
    for r in reversed(state.get("reviews",[])):
        profile=r.get("flux_profile") or {}
        key=profile.get("id")
        digest=r.get("sha256")
        if (r.get("stage")!="image" or profile.get("category")!=kind or key not in samples
                or not digest or digest in seen or r.get("superseded_by_split")
                or r.get("superseded_by_direction")):
            continue
        seen.add(digest)
        passed=r.get("decision")=="pass" and not r.get("withdrawn")
        if r.get("id")==shot["id"] and not passed:
            tried.add(key)
        if r.get("decision") in ("pass","repair") and len(samples[key])<20:
            samples[key].append(int(passed))
    # A single benchmark is worth one observation. With no evidence prefer
    # the faster native default. A retry explores an untried compatible setting.
    def quality(key):
        results=samples[key]
        return (sum(results)+prior.get(key,.5)+.5)/(len(results)+2)
    candidates=[k for k in pool if k not in tried] or pool
    key=max(candidates,key=lambda k:(quality(k),-PROFILES[k][1]))
    name,steps,cfg=PROFILES[key]
    return dict(id=key,category=kind,unet_name=name,steps=steps,cfg=cfg,
                observations=len(samples[key]),calibration=prior.get(key),
                scores={k:round(quality(k),4) for k in pool},tried=sorted(tried))


def choose(engine,state,shot,assets):
    config=engine.config["image"]
    if (state.get("models",{}).get("image") or config.get("unet_name")!=FILES["unet_name"]
            or config.get("auto_flux3",True) is False or config.get("use_custom_loras")
            or "flux3_steps" in config or "flux3_cfg" in config):
        return None
    kind=category(shot,assets)
    prior=calibration(engine.root,kind)
    available={FILES["unet_name"]}
    if "D" in prior or any((r.get("flux_profile") or {}).get("category")==kind for r in state.get("reviews",[])):
        try:
            if BASE in engine.client.request("/models/diffusion_models",timeout=5):
                available.add(BASE)
        except (ValueError,OSError):
            pass
    return select(state,shot,kind,available,prior)


def graph_for_flux3(graph,request=None):
    result=copy.deepcopy(graph)
    request=request or {}
    name=request.get("unet_name") or result.get("model",{}).get("inputs",{}).get("unet_name","")
    base="klein-base" in name.lower()
    steps=request.get("flux3_steps",50 if base else 16)
    cfg=request.get("flux3_cfg",3.5 if base else 1.0)
    if type(steps)!=int or not 1<=steps<=150 or type(cfg) not in (float,int) or not 0<cfg<=30:
        raise ValueError("Invalid FLUX 3 sampling settings.")
    guider=next((v for v in result.values() if v['class_type']=='CFGGuider'),None)
    if not guider: raise ValueError('FLUX 3 requires the supported CFGGuider graph.')
    model=guider['inputs']['model']
    for node in result.values():
        if node['class_type']=='CLIPLoader':node['inputs']['type']='flux3'
        elif node['class_type']=='KSamplerSelect':node['inputs']['sampler_name']='euler'
        elif node['class_type']=='CFGGuider':node['inputs']['cfg']=float(cfg)
        elif node['class_type']=='Flux2Scheduler':
            node.update(class_type='BasicScheduler',inputs={'model':model,'scheduler':'simple','steps':steps,'denoise':1.0})
    return result
