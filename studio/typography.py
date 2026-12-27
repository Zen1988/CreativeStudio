"""Exact Unicode title assets; image models do not draw the characters."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


STUDIO_CREDITS = {
    "en": "Made with Creative Studio\nSoftware by Zen CHAN",
    "zh": "本片使用 Creative Studio 生成\n软件开发：Zen CHAN",
    "zh-hant": "本片使用 Creative Studio 生成\n軟體開發：Zen CHAN",
    "ja": "Creative Studio で制作\nソフトウェア開発：Zen CHAN",
    "ko": "Creative Studio로 제작\n소프트웨어 개발: Zen CHAN",
    "ms": "Dihasilkan dengan Creative Studio\nPerisian oleh Zen CHAN",
    "id": "Dibuat dengan Creative Studio\nPengembang perangkat lunak: Zen CHAN",
    "fr": "Réalisé avec Creative Studio\nLogiciel développé par Zen CHAN",
    "es": "Creado con Creative Studio\nSoftware desarrollado por Zen CHAN",
    "pt": "Criado com Creative Studio\nSoftware desenvolvido por Zen CHAN",
    "de": "Erstellt mit Creative Studio\nSoftware von Zen CHAN",
}


def credit_language(project, override="auto"):
    """Prefer the declared language of the work. Render prompts are often translated."""
    import re
    music=(project.get("music") or {}) if project.get("mode")=="music" else {}
    for label in (override,project.get("language"),(music.get("alignment") or {}).get("language")):
        lang=str(label or "").strip().lower().replace("_","-")
        if lang in ("","auto","unknown","und"):
            continue
        if lang.startswith(("zh-hant","zh-tw","zh-hk","zh-mo")):
            return "zh-hant"
        code={"english":"en","chinese":"zh","mandarin":"zh","中文":"zh"}.get(lang,lang.split("-")[0])
        return code if code in STUDIO_CREDITS else "en"
    dialogue=" ".join(str(line.get("text","")) for s in project.get("shots",[])
                      for line in s.get("dialogue",[]) if isinstance(line,dict))
    for source in (music.get("lyrics"),dialogue,project.get("story"),project.get("title")):
        text=str(source or "")
        if not any(c.isalpha() for c in text):
            continue
        if re.search("[ぁ-ヿ]",text):
            return "ja"
        if re.search("[가-힣]",text):
            return "ko"
        han=len(re.findall("[一-鿿]",text))
        if han and han*3>=len(re.findall("[A-Za-z]",text)):
            return "zh-hant" if re.search("[這個來說體見開發裡邊鏡臺點們過還從]",text) else "zh"
        return "en"
    return "en"


def studio_credit(seconds, titles, *, language="en"):
    """Reserve a quiet corner within the existing runtime, preferring the last open interval."""
    if seconds<=0:
        raise ValueError('A positive running time is required for the studio credit.')
    for cue in titles:
        text="".join(cue.get("text","").casefold().split())
        visible=min(seconds,cue["end"])-max(0,cue["start"])
        if visible>=min(1.5,seconds*.9) and "creativestudio" in text and "zenchan" in text:
            return None
    end=seconds-min(.5,seconds*.1)
    gaps=[]
    cursor=0.
    for cue in sorted(titles,key=lambda c:c["start"]):
        start=min(end,cue["start"])
        if cursor<start:
            gaps.append((cursor,start))
        cursor=max(cursor,cue["end"])
    if cursor<end:
        gaps.append((cursor,end))
    # If the entire timeline has centered lettering, keep the two-line credit in the corner.
    lo,hi=max([gap for gap in gaps if gap[1]-gap[0]>=min(1.5,end)] or [(0.,end)],key=lambda g:(min(3,g[1]-g[0]),g[1]))
    return dict(text=STUDIO_CREDITS[language],language=language,start=max(lo,hi-3),end=hi)


def studio_layer(target,width,height,config,text):
    """Render a small high-contrast signature independent of the calligraphy font."""
    from . import platform_utils
    font_path=platform_utils.resolve_font("sans",config)
    try:
        font=ImageFont.truetype(font_path,54)
    except OSError:
        if not text.isascii():
            raise ValueError("Set label_font to a font supporting the software credit language.")
        font=ImageFont.load_default()
    bounds=ImageDraw.Draw(Image.new("L",(1,1))).multiline_textbbox((0,0),text,font=font,spacing=10,align="right")
    canvas=Image.new("RGBA",(round(bounds[2]-bounds[0])+20,round(bounds[3]-bounds[1])+20))
    ImageDraw.Draw(canvas).multiline_text((10-bounds[0],10-bounds[1]),text,font=font,fill="white",align="right",
                        spacing=10,stroke_width=3,stroke_fill=(0,0,0,210))
    ink=canvas.crop(canvas.getbbox())
    ratio=min(width*.28/ink.width,height*.077/ink.height)
    ink.resize((max(1,round(ink.width*ratio)),max(1,round(ink.height*ratio))),Image.Resampling.LANCZOS).save(target)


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


def shadow_titles(state):
    """Find authored ink cues that take over from a projected silhouette."""
    from . import edit_continuity, shot_conditioning
    titles = [dict(c) for c in state["titles"]]
    clock = 0
    for a,b in zip(state["shots"],state["shots"][1:]):
        clock += a["duration"]
        if edit_continuity.shared_surface(a,b) and shot_conditioning.projected(a,{}):
            for cue in titles:
                if cue["look"] in ("ink","shadow") and abs(cue["start"]-clock)<1/24:
                    cue["from_projection"] = True
    strikes=state.get("production_bible",{}).get("light_reveals",[])
    for cue in titles:
        if cue["look"]=="ink" and state.get("production_bible",{}).get("ink_title_splash"):
            cue.setdefault("ink_splash",state["production_bible"]["ink_title_splash"])
        for event in strikes:
            if event["beat"]!="title" or event["frame"]!=round(cue["start"]*24):
                continue
            cue["lightning"]=True
            if event.get("background")=="embers":
                cue.update(background="embers",black_before=min(18,(event["frame"]-strikes[1]["frame"])//4))
                cue.pop("from_projection",None)
    return titles


def ink_transition(frame, layer, directory, count=24):
    """Contract the last projected shadow toward the actual glyph strokes during the flash."""
    from PIL import ImageChops, ImageOps, ImageFilter
    w,h=layer.size
    glyph=layer.getchannel("A")
    ink=ImageOps.invert(frame.convert("L")).filter(ImageFilter.GaussianBlur(max(1,h/110)))
    ink=ImageOps.autocontrast(ink,cutoff=6).point(lambda x: max(0,(x-94)*1.45))
    for i in range(count+1):
        u=i/count
        t=u*u*(3-2*u)
        # The dark area narrows as the strokes resolve. The last frame is
        # the unmodified Unicode title and is held by the overlay filter.
        if i==count:
            out=layer
        else:
            size=round(w*(1-.52*t)),round(h*(1-.64*t))
            mass=Image.new("L",layer.size)
            mass.paste(ink.resize(size,Image.Resampling.BILINEAR),((w-size[0])//2,(h-size[1])//2))
            mass=mass.point(lambda x:x*min(1,5*u)*(1-t))
            strokes=glyph.filter(ImageFilter.GaussianBlur(max(.05,h*.032*(1-t)**2)))
            strokes=strokes.point(lambda x:min(255,x*min(1,2*t)*(1+3*(1-t))))
            out=Image.new("RGBA",layer.size)
            out.putalpha(ImageChops.lighter(mass,strokes))
        out.save(directory/f"ink-{i:03}.png",compress_level=1)


def covers(path,text):
    """Reject missing glyphs, including fonts that return the same visible .notdef box."""
    try:
        font=ImageFont.truetype(str(path),96)
    except OSError:
        return False
    def shape(c):
        mask=font.getmask(c)
        return mask.size,bytes(mask)
    missing=shape(chr(0x10ffff))
    return all(key!=missing and any(key[1]) for key in (shape(c) for c in set(text) if not c.isspace()))


def brush_font(text,settings,default):
    import os
    from . import platform_utils
    options=[settings.get("ink_title_font")]
    if any("\u4e00"<=c<="\u9fff" for c in text):
        options.append(Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"STXINGKA.TTF")
    options.extend([default,platform_utils.resolve_font("sans",settings)])
    for path in options:
        if path and Path(path).is_file() and covers(path,text):
            return str(path)
    raise ValueError("No installed title font covers all characters. Set ink_title_font to a compatible font.")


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
        settings=getattr(engine,"config",{})
        embers=cue["look"]=="ink" and (cue.get("background")=="embers" or settings.get("ink_title_background")=="embers")
        ink_font=settings.get("ink_title_font") if cue["look"]=="ink" else None
        if embers or ink_font:
            ink_font=brush_font(cue["text"],settings,font)
        render_title(cue["text"],path,ink_font or font,cue["layout"])
        with Image.open(path) as source_image:
            mask = source_image.getchannel("A")
            if not mask.getbbox():
                raise ValueError("Title has no visible characters.")
            mask = mask.crop(mask.getbbox())
            fraction=.65 if cue["layout"]=="vertical" else .43 if ink_font else .28
            if cue["look"]=="ink":
                fraction=max(.12,min(.85,float(cue.get("ink_height",.61 if embers else fraction))))
            scale = min(width*.7/mask.width,height*fraction/mask.height)
            mask = mask.resize((max(1,round(mask.width*scale)),max(1,round(mask.height*scale))),Image.Resampling.LANCZOS)
        layer = Image.new("RGBA",(width,height))
        if cue["look"]=="shadow":
            mask = mask.filter(ImageFilter.GaussianBlur(max(.6,height/540))).point(lambda a:a*.80)
        layer.paste("white" if cue["look"]=="white" else "black",
                    ((width-mask.width)//2,(height-mask.height)//2,(width-mask.width)//2+mask.width,(height-mask.height)//2+mask.height),mask)
        layer.save(path)
        if embers:
            from . import ember_title
            if cue.get("black_before"):
                stop=round(cue["start"]*24)
                first=max(0,stop-cue["black_before"]-8)
                filters.append(f"[{stream}]fade=out:s={first}:n=8:enable='between(n,{first},{stop-1})'[dark{i}]")
                stream=f"dark{i}"
            folder=directory/f"embers-{i}"
            count=max(1,round((cue["end"]-cue["start"])*24))
            ember_title.render(layer,folder,count,flash=bool(cue.get("lightning")),
                               splash=cue.get("ink_splash",settings.get("ink_title_splash",False)))
            command+=["-framerate","24","-t",str(count/24),"-i",str(folder/"frame-%04d.png")]
            filters.append(f"[{i}:v]setpts=PTS+{cue['start']}/TB[sparks{i}]")
            filters.append(f"[{stream}][sparks{i}]overlay=enable='gte(t,{cue['start']})*lt(t,{cue['end']})'[v{i}]")
            stream=f"v{i}"
            continue
        if cue.get("from_projection") and cue["start"]>=.5:
            folder=directory/f"ink-{i}"
            folder.mkdir(exist_ok=True)
            sample=folder/"projection.png"
            media.run([engine.ffmpeg,"-y","-v","error","-ss",str(cue["start"]-.45),
                       "-i",film["path"],"-frames:v","1",str(sample)])
            with Image.open(sample) as last:
                ink_transition(last,layer,folder)
            start=cue["start"]-.25
            command += ["-framerate","24","-i",str(folder/"ink-%03d.png")]
            filters.append(f"[{i}:v]setpts=PTS+{start}/TB[ink{i}]")
            filters.append(f"[{stream}][ink{i}]overlay=repeatlast=1:enable='gte(t,{start})*lt(t,{cue['end']})'[v{i}]")
            stream=f"v{i}"
            continue
        command += ["-i",str(path)]
        filters.append(f"[{stream}][{i}:v]overlay=enable='gte(t,{cue['start']})*lt(t,{cue['end']})'[v{i}]")
        stream = f"v{i}"
    target = directory/"film_titled.mp4"
    media.run(command+["-filter_complex",";".join(filters),"-map",f"[{stream}]","-map","0:a:0",
                       "-c:v","libx264","-pix_fmt","yuv420p","-c:a","copy",str(target)],timeout=900)
    return {**film,"path":str(target),"titles":cues}
