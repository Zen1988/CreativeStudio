"""Exact Unicode title assets; image models do not draw the characters."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def render_title(text, target, font_path, layout="horizontal"):
    if not Path(font_path).is_file():
        raise ValueError("Chinese calligraphy font was not found. Configure calligraphy_font in Studio settings.")
    displayed = "\n".join(text.replace("\n", "")) if layout == "vertical" else text
    canvas = Image.new("RGBA", (1536, 1024), (255, 255, 255, 0))
    draw = ImageDraw.Draw(canvas)
    for size in range(700, 15, -1):
        font = ImageFont.truetype(str(font_path), size)
        bounds = draw.multiline_textbbox((0, 0), displayed, font=font, align="center", spacing=24)
        if bounds[2]-bounds[0] <= 1336 and bounds[3]-bounds[1] <= 824:
            break
    else:
        raise ValueError("Title text is too long for this reference canvas.")
    x = (1536-(bounds[2]-bounds[0]))/2-bounds[0]
    y = (1024-(bounds[3]-bounds[1]))/2-bounds[1]
    draw.multiline_text((x, y), displayed, font=font, fill=(0, 0, 0, 255), align="center", spacing=24)
    canvas.save(target)


def generate(engine, job, asset, project, managed):
    spec = asset.get("design_spec") or {}
    text = spec.get("exact_text", "").strip()
    if not text:
        raise ValueError("Enter exact calligraphy/title text before generating.")
    from . import platform_utils
    config = getattr(engine, "config", {})
    selected = spec.get("text_font", "kaishu")
    fonts = {"kaishu": platform_utils.resolve_font("kaishu", config),
             "heiti": platform_utils.resolve_font("heiti", config),
             "sans": platform_utils.resolve_font("sans", config)}
    target = engine.directory(job) / "exact_title.png"
    render_title(text, target, fonts[selected], spec.get("text_layout", "horizontal"))
    return managed(project["id"], {"path": str(target), "exact_text": text,
        "text_method": "font_render", "font_style": selected, "transparent": True}, "image")


def composite_titles(engine, job, film, cues):
    """Use glyph masks after motion rendering, so lettering survives every frame."""
    from . import media, platform_utils
    from PIL import ImageFilter
    directory = engine.directory(job)
    source = media.probe(film["path"], engine.ffprobe)
    video = next(s for s in source["streams"] if s["codec_type"]=="video")
    width, height = video["width"],video["height"]
    font = platform_utils.resolve_font("kaishu", getattr(engine, "config", {}))
    if not Path(font).is_file():
        font = platform_utils.resolve_font("sans", getattr(engine, "config", {}))
    command = [engine.ffmpeg,"-y","-v","error","-i",film["path"]]
    filters = []
    stream = "0:v"
    for i,cue in enumerate(cues,1):
        path = directory/f"title_{i}.png"
        render_title(cue["text"],path,font,cue["layout"])
        with Image.open(path) as source_image:
            mask = source_image.getchannel("A")
            if not mask.getbbox():
                raise ValueError("Title has no visible characters.")
            mask = mask.crop(mask.getbbox())
            scale = min(width*.7/mask.width, height*(.65 if cue["layout"]=="vertical" else .28)/mask.height)
            mask = mask.resize((max(1,round(mask.width*scale)),max(1,round(mask.height*scale))),Image.Resampling.LANCZOS)
        layer = Image.new("RGBA",(width,height))
        if cue["look"]=="shadow":
            mask = mask.filter(ImageFilter.GaussianBlur(max(.6,height/540))).point(lambda a:a*.80)
        layer.paste("white" if cue["look"]=="white" else "black",
                    ((width-mask.width)//2,(height-mask.height)//2,(width-mask.width)//2+mask.width,(height-mask.height)//2+mask.height),mask)
        layer.save(path)
        command += ["-i",str(path)]
        filters.append(f"[{stream}][{i}:v]overlay=enable='gte(t,{cue['start']})*lt(t,{cue['end']})'[v{i}]")
        stream = f"v{i}"
    target = directory/"film_titled.mp4"
    media.run(command+["-filter_complex",";".join(filters),"-map",f"[{stream}]","-map","0:a:0",
                       "-c:v","libx264","-pix_fmt","yuv420p","-c:a","copy",str(target)],timeout=900)
    return {**film,"path":str(target),"titles":cues}
