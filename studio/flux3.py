"""Native FLUX 3 Comfy graph adaptation; weights remain user-installed."""
import copy

FILES={'unet_name':'flux3-image-klein-int8-convrot.safetensors',
       'clip_name':'qwen3vl_4b_bf16.safetensors','vae_name':'flux2-vae.safetensors'}


def graph_for_flux3(graph):
    result=copy.deepcopy(graph)
    guider=next((v for v in result.values() if v['class_type']=='CFGGuider'),None)
    if not guider: raise ValueError('FLUX 3 requires the supported CFGGuider graph.')
    model=guider['inputs']['model']
    for node in result.values():
        if node['class_type']=='CLIPLoader':node['inputs']['type']='flux3'
        elif node['class_type']=='KSamplerSelect':node['inputs']['sampler_name']='euler'
        elif node['class_type']=='CFGGuider':node['inputs']['cfg']=1.0
        elif node['class_type']=='Flux2Scheduler':
            node.update(class_type='BasicScheduler',inputs={'model':model,'scheduler':'simple','steps':16,'denoise':1.0})
    return result
