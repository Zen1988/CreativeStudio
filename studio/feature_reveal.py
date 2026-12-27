"""Feature-only reveal. Coordinates are measured on each registered portrait pair."""
from . import workflows


def graph(performer,donor,marks,*,lift=0,opacity=1.,exposure=0.):
    """Feather inside the named rectangles. No changes to the head or body around them."""
    if set(marks)!={"left_eye","right_eye","nose","mouth"} or not 0<opacity<=1:
        raise ValueError("Register both eyes, the nose and the mouth.")
    g,add=workflows.graph_builder()
    result=add("performer","LoadImage",image=performer)
    face=add("donor","LoadImage",image=donor)
    for name,(src,dst,edge) in marks.items():
        sx,sy,sw,sh=src
        x,y,w,h=dst
        if (min(x,y,sx,sy)<0 or min(sw,sh,w,h,edge)<1 or
                2*edge>min(w,h) or not all(type(k) is int for k in [*src,*dst,edge])):
            raise ValueError("Invalid landmark patch.")
        cut=add(name+"_crop","ImageCrop",image=face,x=sx,y=sy,width=sw,height=sh)
        patch=add(name+"_fit","ImageScale",image=cut,width=w,height=h,upscale_method="bicubic",crop="disabled")
        if exposure:
            patch=add(name+"_exposure","ImageBlend",image1=patch,image2=patch,blend_mode="screen",blend_factor=exposure)
        if lift:
            light=add(name+"_tint","EmptyImage",color=lift,width=w,height=h,batch_size=1)
            patch=add(name+"_balance","ImageBlend",image1=patch,image2=light,blend_mode="screen",blend_factor=1.)
        solid=add(name+"_solid","SolidMask",value=opacity,width=w,height=h)
        mask=add(name+"_fade","FeatherMask",mask=solid,left=edge,right=edge,top=edge,bottom=edge)
        result=add(name,"ImageCompositeMasked",destination=result,source=patch,
                   mask=mask,x=x,y=y,resize_source=False)
    add("result","PreviewImage",images=result)
    return g
