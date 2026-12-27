"""Local ComfyUI API graph builders. No canvas or workflow-builder service."""
from . import lora_binding
from .flux3 import graph_for_flux3


# The coarse pass is half-size and needs both dimensions divisible by 32.
# Decode a padded canvas and discard four rows per edge for 16:9 delivery.
VIDEO_CANVAS=(1920,1088)
VIDEO_SIZE=(1920,1080)
# Exact 16:9 with both axes aligned to the still models' latent grids.
SHOT_STILL_SIZE=(2048,1152)


def decode_video(add,latent,vae,width,height):
    if (width,height)!=VIDEO_CANVAS:
        return add("decode","VAEDecode",samples=latent,vae=vae)
    decoded=add("decode","VAEDecodeTiled",samples=latent,vae=vae,tile_size=640,overlap=96,
                temporal_size=48,temporal_overlap=16)
    return add("delivery","ImageCrop",image=decoded,width=VIDEO_SIZE[0],height=VIDEO_SIZE[1],x=0,y=4)


def graph_builder():
    graph = {}

    def add(key, kind, **inputs):
        if key in graph:
            raise ValueError(f"Duplicate graph key {key}")
        graph[key] = {"class_type":kind, "inputs":inputs}
        return [key, 0]

    return graph, add


def adapted(add, request, model, prefix=""):
    for i, (name, weight) in enumerate(lora_binding.bindings(request, prefix), 1):
        model = add(f"{prefix}adapter_{i}", "LoraLoaderModelOnly",
                    model=model, lora_name=name, strength_model=weight)
    return model


def load_image(add, key, path):
    return add(key, "VHS_LoadImagePath", image=str(path), custom_width=0, custom_height=0)


def encode(add, prompt, encoder, family):
    if not prompt.strip():
        raise ValueError("A prompt is required.")
    clip = add("encoder", "CLIPLoader", clip_name=encoder, type=family, device="default")
    pos = add("caption", "CLIPTextEncode", text=prompt, clip=clip)
    return pos, add("negative", "ConditioningZeroOut", conditioning=pos)


def image(request):
    graph, add = graph_builder()
    w, h = request["width"], request["height"]
    model = add("model", "UNETLoader", unet_name=request["unet_name"], weight_dtype="default")
    model = adapted(add, request, model)
    vae = add("vae", "VAELoader", vae_name=request["vae_name"])
    pos, neg = encode(add, request["prompt"], request["clip_name"], "flux2")
    for i, ref in enumerate(request.get("image_ingredients", [])):
        source = load_image(add, f"ref_{i}", ref["path"])
        pixels = add(f"scale_{i}", "ImageScaleToTotalPixels", image=source,
                     upscale_method="nearest-exact", megapixels=1.0, resolution_steps=1)
        latent = add(f"latent_{i}", "VAEEncode", pixels=pixels, vae=vae)
        pos = add(f"positive_{i}", "ReferenceLatent", conditioning=pos, latent=latent)
        neg = add(f"negative_{i}", "ReferenceLatent", conditioning=neg, latent=latent)
    guide = add("guide", "CFGGuider", model=model, positive=pos, negative=neg, cfg=1.0)
    sampled = add("sample", "SamplerCustomAdvanced",
                  guider=guide, noise=add("noise", "RandomNoise", noise_seed=request["seed"]),
                  sampler=add("sampler", "KSamplerSelect", sampler_name="dpmpp_sde"),
                  sigmas=add("schedule", "Flux2Scheduler", steps=8, width=w, height=h),
                  latent_image=add("empty", "EmptyFlux2LatentImage", width=w, height=h, batch_size=1))
    decoded = add("decode", "VAEDecode", samples=sampled, vae=vae)
    add("result", "PreviewImage", images=decoded)
    if "flux3" in request["unet_name"].lower():
        graph = graph_for_flux3(graph,request)
    return graph


def video(request, still, audio, frames, previous="", skip=0, overlap=9):
    if str(request.get("ltx_version")) != "2.5" or request.get("model_mode") != "diffusion_model":
        raise ValueError("Studio's video workflow requires LTX 2.5 in diffusion_model mode.")
    if "audio" in request["vae_name"].lower() or request["audio_vae_name"] == request["vae_name"]:
        raise ValueError("Select separate video and audio VAEs.")
    if frames < 9 or (frames-1) % 8 or skip < 0:
        raise ValueError("Invalid LTX frame count or continuation offset.")
    graph, add = graph_builder()
    w, h, fps = request["width"], request["height"], float(request["fps"])
    model = add("model", "DiffusionModelLoaderKJ", model_name=request["diffusion_model_name"],
                weight_dtype="default", compute_dtype="default", patch_cublaslinear=False,
                sage_attention="disabled", enable_fp16_accumulation=False)
    vae = add("vae", "VAELoaderKJ", vae_name=request["vae_name"], device="main_device", weight_dtype="bf16")
    audio_vae = add("audio_vae", "VAELoaderKJ", vae_name=request["audio_vae_name"],
                    device="main_device", weight_dtype="bf16")
    pos, neg = encode(add, request["i2v_prompt"], request["clip_name1"], "ltxv")
    pos = add("timing", "LTXVConditioning", positive=pos, negative=neg, frame_rate=fps)
    neg = ["timing", 1]
    # Studio has already cut, padded and aligned one audio track for this shot.
    sound = add("sound", "VHS_LoadAudio", audio_file=str(audio), seek_seconds=0.0, duration=0.0)
    encoded = add("encode_sound", "LTXVAudioVAEEncode", audio=sound, audio_vae=audio_vae)
    mask = add("mask", "SolidMask", value=0.0, width=w, height=h)
    soundtrack = add("locked_sound", "SetLatentNoiseMask", samples=encoded, mask=mask)
    if previous:
        source = add("context", "VHS_LoadVideoPath", video=str(previous), force_rate=0.0,
                     custom_width=0, custom_height=0, frame_load_cap=overlap,
                     skip_first_frames=skip, select_every_nth=1)
        first = source
    else:
        source = load_image(add, "still", still)
        first = add("prepare", "LTXVPreprocess", image=source, img_compression=33)
    latent = add("empty", "EmptyLTXVLatentVideo", width=w//2, height=h//2, length=frames, batch_size=1)
    stages = [
        ("first_pass_", first, request["seed"], "1., 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"),
        ("second_pass_", source, 0, "0.909375, 0.725, 0.421875, 0.0"),
    ]
    detail_target=None
    for i,(prefix, guide_image, seed, schedule) in enumerate(stages, 1):
        guided = add(f"image_{i}", "LTXVImgToVideoInplace", vae=vae, image=guide_image, latent=latent,
                     strength=float(request.get(f"pass{i}_inplace_strength",1)),
                     bypass=request.get(f"pass{i}_inplace_bypass",False))
        if i==1 and request.get("movement_reference"):
            # Keep the body blocking from a previous take. Exclude the actors' heads
            # and never feed its audio, its opening, or its rejected exit to the sampler.
            move=request["movement_reference"]
            if previous or not request.get("land_at_end"):
                raise ValueError("Movement guides need a fresh opening and a separate landing.")
            for n,top in move["marks"]:
                if not 1<n<request["guide_frame"] or not 0<top<1:
                    raise ValueError("Invalid movement reference frame or mask.")
                part=f"motion_{n}"
                photo=add(part,"VHS_LoadVideoPath",video=move["path"],force_rate=0.0,
                          custom_width=0,custom_height=0,frame_load_cap=1,skip_first_frames=n-1,
                          select_every_nth=1)
                y=round(top*h)
                blank=add(part+"_blank","SolidMask",value=0.0,width=w,height=h)
                body=add(part+"_body","SolidMask",value=1.0,width=w,height=h-y)
                attention=add(part+"_mask","MaskComposite",destination=blank,source=body,
                              x=0,y=y,operation="add")
                pos=add(part+"_guide","LTXVAddGuide",positive=pos,negative=neg,vae=vae,latent=guided,
                        image=photo,frame_idx=n-1,strength=.56,attention_mask=attention)
                neg,guided=[part+"_guide",1],[part+"_guide",2]
        if i==1 and (not previous or request.get("repair_reveal") or request.get("land_at_end")) and request.get("end_guide"):
            # Remove guide latents after each pass. The second pass needs the original
            # destination pixels, since the first pass encodes them at half resolution.
            end = load_image(add,"target_image",request["target_image"]) if request.get("target_image") else source
            if request.get("push_crop"):
                width,height,x,y = request["push_crop"]
                end = add("closer_view","ImageCrop",image=source,width=width,height=height,x=x,y=y)
            pos = add("end_guide","LTXVAddGuide",positive=pos,negative=neg,vae=vae,latent=guided,
                      image=end,frame_idx=request.get("guide_frame",-1),strength=request["end_guide"])
            neg, guided = ["end_guide",1], ["end_guide",2]
            if ((w,h)==VIDEO_CANVAS and request.get("target_image")
                    and (request.get("land_at_end") or request.get("repair_reveal"))):
                detail_target=end
        elif i==2 and detail_target:
            pos=add("detail_guide","LTXVAddGuide",positive=pos,negative=neg,vae=vae,latent=guided,
                    image=detail_target,frame_idx=request["guide_frame"],strength=request["end_guide"])
            neg,guided=["detail_guide",1],["detail_guide",2]
        guide = add(f"guide_{i}", "CFGGuider", model=adapted(add,request,model,prefix),
                    positive=pos, negative=neg, cfg=1.0)
        av = add(f"av_{i}", "LTXVConcatAVLatent", video_latent=guided, audio_latent=soundtrack)
        sampler = add(f"sampler_{i}", "KSamplerSelect",
                      sampler_name=request.get(f"pass{i}_sampler_name","euler_ancestral"))
        sigmas = add(f"schedule_{i}", "ManualSigmas", sigmas=request.get(f"pass{i}_sigmas",schedule))
        noise = add(f"noise_{i}", "RandomNoise", noise_seed=seed)
        add(f"sample_{i}", "SamplerCustomAdvanced", guider=guide, sampler=sampler,
            sigmas=sigmas, noise=noise, latent_image=av)
        latent = add(f"split_{i}", "LTXVSeparateAVLatent", av_latent=[f"sample_{i}",1])
        if i == 1:
            pos = add("crop", "LTXVCropGuides", positive=pos, negative=neg, latent=latent)
            neg, soundtrack = ["crop",1], ["split_1",1]
            up = add("upscale_model", "LatentUpscaleModelLoader", model_name=request["upscale_model_name"])
            latent = add("upscale", "LTXVLatentUpsampler", samples=["crop",2], upscale_model=up, vae=vae)
    if detail_target:
        add("detail_crop","LTXVCropGuides",positive=pos,negative=neg,latent=latent)
        latent=["detail_crop",2]
    decoded = decode_video(add,latent,vae,w,h)
    add("result", "VHS_VideoCombine", images=decoded, audio=sound, frame_rate=fps,
        loop_count=0, filename_prefix=request["output_prefix"], format="video/h264-mp4", pix_fmt="yuv420p",
        crf=16, save_metadata=True, trim_to_audio=False, pingpong=False, save_output=True)
    return graph
