"""Local MiniMax H3 Ref2VA trial for independent motion takes."""
import math
import re

from . import repair_memory, workflows

MODEL="minimax_h3_ref2va_pruned_int8_convrot.safetensors"
ENCODER="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO="minimax_h3_video_vae_fp16.safetensors"
AUDIO="minimax_h3_audio_vae_fp32.safetensors"
NAME="MiniMax H3 Ref2VA"


def installed(client):
    def required(node):
        return client.request("/object_info/"+node,timeout=6)[node]["input"]["required"]
    try:
        clip=required("CLIPLoader")
        vaes=required("VAELoader")["vae_name"][0]
        sampler=required("KSamplerSelect")["sampler_name"]
        choices=sampler[0] if isinstance(sampler[0],list) else sampler[1]["options"]
        return (MODEL in required("UNETLoader")["unet_name"][0] and ENCODER in clip["clip_name"][0]
                and "minimax" in clip["type"][0] and VIDEO in vaes and AUDIO in vaes
                and "res_multistep" in choices
                and bool(required("MiniMaxH3ReferenceToVideo")) and bool(required("MiniMaxH3AddGuide")))
    except (OSError,KeyError,ValueError,IndexError,TypeError):
        return False


def retry(state,shot,take,config):
    """Switch once on a confirmed compound breakdown or two motion failures."""
    motion=config.get("h3_motion_retries")
    if (not (motion or config.get("h3_dance_retries")) or config.get("use_custom_loras")
            or state.get("models",{}).get("video") or shot.get("relation")!="new_scene"
            or not take.get("image_pass") or not 4<=shot.get("duration",0)<=15
            or any(shot.get(k) for k in ("dialogue","projection_plate","wall_plate","surface_parent",
                                        "empty_end_guide","lock_projection","lock_visibility","extend_motion"))):
        return False
    script=" ".join(shot.get(k,"") for k in ("original_motion_prompt","motion_prompt"))
    if any(left["id"]==shot["id"] and right.get("relation")=="continue"
           for left,right in zip(state.get("shots",[]),state.get("shots",[])[1:])):
        return False
    if not motion and not re.search(r"\b(?:danc(?:e(?:rs?|s|d)?|ing)|choreograph\w*)\b|舞者|舞蹈|跳舞|起舞|舞步",script,re.I):
        return False
    digest=(take.get("image") or {}).get("sha256")
    failed=set()
    compound=False
    for row in repair_memory.failures(state,shot["id"],"video"):
        if row.get("video_model")==NAME:
            return False
        if (not digest or row.get("guide_sha256")!=digest or row.get("decision")!="repair"
                or row.get("withdrawn") or not row.get("sha256")):
            continue
        if repair_memory.rejected_opening(row):
            continue
        if motion and row.get("video_model")=="LTX 2.5":
            faults={k for k,v in row.get("checks",{}).items() if v=="fail"}
            if (faults & {"physical_contact","hand_continuity","scene_causality"} and
                    faults & {"face_visibility","face_continuity","identity_drift"}):
                compound=True
        if any(row.get("checks",{}).get(k)=="fail" for k in (
                "face_continuity","identity_drift","face_distortion","hand_continuity","physical_contact",
                "anatomical_motion","action_completion","frame_continuity","blocking","freeze")):
            failed.add(row["sha256"])
    return compound or len(failed)>=2


def graph(request,still,audio,duration):
    """Guide frame zero and the soundtrack. Studio muxes the original audio after trimming."""
    if request["fps"]!=24 or request.get("use_custom_loras") or not 4<=duration<=15:
        raise ValueError("Incompatible H3 motion trial settings.")
    g,add=workflows.graph_builder()
    length=max(124,5+17*math.ceil((duration*24-5)/17))
    model=add("model","UNETLoader",unet_name=MODEL,weight_dtype="default")
    clip=add("encoder","CLIPLoader",clip_name=ENCODER,type="minimax",device="default")
    vae=add("vae","VAELoader",vae_name=VIDEO)
    audio_vae=add("audio_vae","VAELoader",vae_name=AUDIO)
    first=workflows.load_image(add,"still",still)
    sound=add("sound","VHS_LoadAudio",audio_file=str(audio),seek_seconds=0.,duration=0.)
    prompt="Start in the exact pose and framing of <Picture 1>. Keep the same performers and wardrobe. "+request["i2v_prompt"]
    positive=add("reference","MiniMaxH3ReferenceToVideo",clip=clip,vae=vae,audio_vae=audio_vae,
                 width=request["width"],height=request["height"],length=length,prompt=prompt,
                 ref_image_size="match",**{"ref_images.ref_image_0":first})
    latent=["reference",1]
    positive=add("anchor","MiniMaxH3AddGuide",positive=positive,latent=latent,frame_idx=0,
                 image=first,vae=vae,audio=sound,audio_vae=audio_vae)
    guide=add("guide","BasicGuider",model=model,conditioning=positive)
    noise=add("noise","RandomNoise",noise_seed=request["seed"])
    sampler=add("sampler","KSamplerSelect",sampler_name="res_multistep")
    sigmas=add("schedule","BasicScheduler",model=model,scheduler="simple",steps=20,denoise=1.)
    samples=add("sample","SamplerCustomAdvanced",noise=noise,guider=guide,
                sampler=sampler,sigmas=sigmas,latent_image=latent)
    frames=workflows.decode_video(add,samples,vae,request["width"],request["height"])
    add("result","VHS_VideoCombine",images=frames,frame_rate=24.,loop_count=0,
        filename_prefix=request["output_prefix"],format="video/h264-mp4",pix_fmt="yuv420p",
        crf=16,save_metadata=True,trim_to_audio=False,pingpong=False,save_output=True)
    return g
