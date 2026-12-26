"""Resolve adapter names using the standard ComfyUI model-only loader."""
import math


def canonical(name):
    return name.replace("\\", "/").casefold()


def bindings(request, prefix=""):
    if not request.get("use_custom_loras"):
        return []
    count = int(request.get("lora_count", 0))
    if not 1 <= count <= 32:
        raise ValueError("Choose between 1 and 32 LoRAs, or disable custom LoRAs.")
    result = []
    for i in range(1, count+1):
        name = request.get(f"lora_{i}", "")
        default = request.get(f"strength_{i}", 1.0)
        weight = float(request.get(f"{prefix}strength_{i}", default))
        if not name or name == "[none]" or not math.isfinite(weight):
            raise ValueError(f"Invalid LoRA in slot {i}.")
        result.append((name, weight))
    return result


def resolve(client, request):
    requested = bindings(request)
    if not requested:
        return
    node = client.request("/object_info/LoraLoaderModelOnly")["LoraLoaderModelOnly"]
    slot = node["input"]["required"]["lora_name"]
    choices = slot[0] if isinstance(slot[0], list) else slot[1]["options"]
    names = {canonical(name):name for name in choices}
    for index,(name,_) in enumerate(requested,1):
        if canonical(name) not in names:
            raise ValueError(f"LoRA not registered in ComfyUI: {name}. Refresh the model list.")
        request[f"lora_{index}"] = names[canonical(name)]


def verify_graph(graph, request, video=False):
    """Walk backwards from each active guider so disconnected loaders cannot pass."""
    if not video and graph.get("model",{}).get("class_type")=="CheckpointLoaderSimple":
        link=graph.get("sample",{}).get("inputs",{}).get("model")
        for i in reversed(range(sum(n.get("class_type")=="IPAdapterAdvanced" for n in graph.values()))):
            face=graph.get(f"face_{i}",{})
            if link!=[f"face_{i}",0] or face.get("class_type")!="IPAdapterAdvanced":
                raise ValueError("Disconnected SDXL portrait conditioning.")
            link=face["inputs"]["model"]
        if bindings(request) or link!=["model",0]:
            raise ValueError("Incompatible SDXL model or adapter.")
        return
    if not video and graph.get("model",{}).get("class_type")=="UnetLoaderGGUF":
        if (bindings(request) or graph.get("sample",{}).get("inputs",{}).get("model")!=["norm",0]
                or graph.get("norm",{}).get("class_type")!="CFGNorm"
                or graph["norm"]["inputs"]["model"]!=["shift",0]
                or graph.get("shift",{}).get("class_type")!="ModelSamplingAuraFlow"
                or graph["shift"]["inputs"]["model"]!=["model",0]):
            raise ValueError("Unexpected model chain in Qwen starting image.")
        return
    passes = [("guide_1","first_pass_"), ("guide_2","second_pass_")] if video else [("guide","")]
    for node_id, prefix in passes:
        expected = bindings(request, prefix)
        link = graph.get(node_id, {}).get("inputs", {}).get("model")
        for name, weight in reversed(expected):
            loader = graph.get(link[0], {}) if link else {}
            opts = loader.get("inputs", {})
            if (loader.get("class_type") != "LoraLoaderModelOnly" or link[1] != 0
                    or canonical(opts.get("lora_name", "")) != canonical(name)
                    or opts.get("strength_model") != weight):
                raise ValueError(f"The saved {node_id} workflow dropped or changed a requested LoRA.")
            link = opts.get("model")
        if link != ["model", 0]:
            raise ValueError(f"Unexpected model chain in {node_id}. Keep the original renderer for older unfinished jobs.")
