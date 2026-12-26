"""Read a structured, picture-bearing production bible without launching Office."""
import base64
import copy
import io
import math
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image, ImageOps

from . import contracts, media, scene_blueprint

LIMIT = 32*1024*1024
CHARACTER_VIEWS = {"portrait":"identity_photo", "front":"full_body_front",
                   "back":"full_body_back", "profile":"full_body_profile",
                   "three quarter":"full_body_three_quarter", "closeup":"face_closeup"}


def xml(archive, name):
    raw = archive.read(name)
    if len(raw)>6*1024*1024 or b'<!' in raw.replace(b'\0',b''):
        raise ValueError("Use a standard Word document without embedded XML declarations or comments.")
    return ET.fromstring(raw)


def word(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if len(archive.filelist)>2000 or sum(i.file_size for i in archive.filelist)>128*1024*1024:
            raise ValueError("The expanded Word document exceeds the import limit.")
        links = {r.get("Id"):r.get("Target") for r in xml(archive,"word/_rels/document.xml.rels")
                 if r.get("Type","").endswith("/image") and r.get("TargetMode")!="External"}
        body = xml(archive,"word/document.xml")
        rel = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
        for paragraph in body.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"):
            style = paragraph.find("./{*}pPr/{*}pStyle")
            if style is not None and "Title" in style.attrib.values():
                continue
            text = []
            for run in paragraph.iter():
                tag = run.tag.split("}")[-1]
                if tag == "t":
                    text.append(run.text or "")
                elif tag in ("br","cr","tab"):
                    text.append(" " if tag=="tab" else "\n")
                elif tag in ("blip","imagedata"):
                    yield "".join(text)
                    text = []
                    target = links.get(run.get(rel+"embed") or run.get(rel+"id"),"")
                    name = posixpath.normpath(posixpath.join("word",target)).lstrip("/")
                    if not name.startswith("word/media/"):
                        raise ValueError("Embed each picture in the document. Linked pictures cannot be imported.")
                    yield archive.read(name)
            yield "".join(text)


def rich_text(data):
    # A deliberately small RTF reader. Only text and inline PNG/JPEG groups
    # are imported. Never open objects, external links, fields or file paths.
    stream = data.decode("latin1").replace(r"{\*\shppict",r"{\shppict")
    stack, skip, uc, fallback, encoding = [], False, 1, 0, "cp1252"
    text, picture = [], None
    token = re.compile(r"\\([A-Za-z]+)(-?\d+)? ?|((?:\\'[a-fA-F0-9]{2})+)|\\(.)|([{}])|([^\\{}\r\n]+)")
    for match in token.finditer(stream):
        word_id, number, hex_byte, symbol, brace, plain = match.groups()
        if brace == "{":
            if len(stack)>100:
                raise ValueError("RTF nesting is too deep.")
            stack.append((skip,uc))
        elif brace == "}":
            if not stack:
                raise ValueError("Malformed RTF.")
            if picture and picture["depth"] == len(stack):
                yield "".join(text)
                text = []
                yield bytes.fromhex("".join(picture["parts"]))
                picture = None
            skip,uc = stack.pop()
        elif word_id=="bin":
            raise ValueError("Use DOCX for binary RTF pictures.")
        elif word_id in ("fonttbl","colortbl","stylesheet","info","header","footer","object","fldinst","nonshppict","listtable","listoverridetable","generator","picprop","themedata","datastore") or symbol=="*":
            skip = True
        elif skip:
            continue
        elif word_id=="pict":
            picture = {"depth":len(stack),"parts":[]}
        elif picture:
            if plain:
                picture["parts"].append(plain)
        elif word_id=="ansicpg" and number in ("1252","936","950","65001"):
            encoding = "cp"+number
        elif word_id=="uc":
            uc = int(number)
        elif word_id=="u":
            text.append(chr(int(number) % 65536))
            fallback = uc
        elif word_id in ("par","line","cell"):
            yield "".join(text)
            text = []
        elif word_id=="tab":
            text.append(" ")
        elif plain or hex_byte or symbol in ("{","}","\\"):
            raw = plain or (bytes.fromhex(hex_byte.replace("\\'","")).decode("latin1") if hex_byte else symbol)
            piece = raw[fallback:]
            fallback = max(0, fallback-len(raw))
            if piece:
                text.append(piece.encode("latin1").decode(encoding))
    if stack:
        raise ValueError("Incomplete RTF document.")
    yield "".join(text)


def sections(data):
    if len(data)>LIMIT:
        raise ValueError("Choose a bible up to 32 MB.")
    if data.startswith(b"PK"):
        parts = word(data)
    elif data.startswith(b"{\\rtf"):
        parts = rich_text(data)
    else:
        raise ValueError("Choose a Word DOCX or RTF bible.")
    blocks = []
    count = pixels = 0
    for part in parts:
        if isinstance(part,bytes):
            if not blocks or blocks[-1]["kind"] in ("film","title","script","chapter","continuity"):
                raise ValueError("Place each picture underneath a character, scene, location, style or prop heading.")
            count += 1
            with Image.open(io.BytesIO(part), formats=["PNG","JPEG","WEBP"]) as im:
                pixels += im.width*im.height
                if count>64 or pixels>100_000_000 or im.width*im.height>24_000_000:
                    raise ValueError("Use up to 64 pictures, each under 24 megapixels and 100 megapixels total.")
                im = ImageOps.exif_transpose(im)
                im.thumbnail((2048,2048))
                output = io.BytesIO()
                im.convert("RGBA" if "A" in im.getbands() else "RGB").save(output,format="PNG")
                blocks[-1]["images"].append(output.getvalue())
            continue
        for line in part.encode("utf-16","surrogatepass").decode("utf-16").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line=="Scene references and lettering":
                continue
            heading = re.fullmatch(r"\[([^:：\]]+)(?:[:：]\s*(.+))?\]",line)
            if heading:
                kind = heading[1].lower().strip()
                name = (heading[2] or "").strip()
                unnamed_ok = {"film","script","continuity"}
                if kind not in contracts.KINDS | {"film","scene","title","shadow","script","chapter","continuity"} or (kind not in unnamed_ok and not name):
                    raise ValueError("Unknown or unnamed section "+line[:100])
                if len(blocks)>=300 or len(name)>200:
                    raise ValueError("Use up to 300 sections and shorter section names.")
                blocks.append({"kind":kind,"name":name,"fields":{},"images":[]})
                field = "description"
            elif blocks:
                if blocks[-1]["kind"] in ("script","chapter"):
                    fields = blocks[-1]["fields"]
                    fields["text"] = (fields.get("text","")+"\n"+line).strip()
                    continue
                label = re.fullmatch(r"([A-Za-z ]{1,32})[:：]\s*(.*)",line)
                if label:
                    field = label[1].strip().lower().replace(" ","_")
                    line = label[2]
                fields = blocks[-1]["fields"]
                fields[field] = (fields.get(field,"")+"\n"+line).strip()
    if not blocks or blocks[0]["kind"]!="film" or sum(b["kind"]=="film" for b in blocks)!=1:
        raise ValueError("Start with one [Film] section. Download the example for the full format.")
    if sum(len(str(b["fields"])) for b in blocks)>260000:
        raise ValueError("Use a shorter bible (260,000 characters maximum).")
    return blocks


def title_cue(text,start,end,look="shadow",layout="horizontal"):
    start, end = float(start),float(end)
    if not text.strip() or len(text)>80 or not (math.isfinite(start) and 0<=start<end<=960):
        raise ValueError("Each title needs up to 80 characters and start/end seconds within the film.")
    if look not in ("shadow","ink","white") or layout not in ("horizontal","vertical"):
        raise ValueError("Choose shadow, ink or white lettering and horizontal or vertical layout.")
    return {"text":text,"start":start,"end":end,"look":look,"layout":layout}


def _parse_continuity(block):
    fields = block["fields"]
    note_parts = [f"{k.replace('_',' ')}: {v}" for k, v in fields.items() if v]
    return {
        "from_title": block["name"] or fields.get("from", "") or fields.get("chapter", ""),
        "location_name": fields.get("location", ""),
        "cast_names": [s.strip() for s in re.split("[,，]", fields.get("cast", "")) if s.strip()],
        "last_summary": fields.get("summary") or fields.get("description", ""),
        "last_scene_plan": scene_blueprint.from_bible_fields(fields),
        "continuity_note": " | ".join(note_parts)[:1500],
        "fields": fields,
    }


def _build_script_package(raw_script, explicit_chapters):
    if explicit_chapters:
        chapters = []
        for idx, ch in enumerate(explicit_chapters, 1):
            text = ch["text"].strip()
            if not text:
                continue
            parts = scene_blueprint.split_chapters(text)
            if len(parts) == 1:
                parts[0]["title"] = ch["title"] or f"Chapter {idx}"
            else:
                for p_i, part in enumerate(parts, 1):
                    part["title"] = f"{ch['title']} (Part {p_i})" if ch["title"] else f"Chapter {idx}.{p_i}"
            chapters.extend(parts)
        for i, ch in enumerate(chapters, 1):
            ch["index"] = i
            ch["id"] = f"chapter_{i:03d}"
        full_text = "\n\n".join(ch["text"] for ch in chapters)
        return {"text": full_text, "chapters": chapters, "active_chapter": 1, "source": "bible"}
    if raw_script.strip():
        chapters = scene_blueprint.split_chapters(raw_script)
        return {"text": raw_script.strip(), "chapters": chapters, "active_chapter": 1, "source": "bible"}
    return None


def parse(data):
    try:
        blocks = sections(data)
    except (KeyError,ET.ParseError,zipfile.BadZipFile,OSError,RuntimeError,TypeError,UnicodeError,Image.DecompressionBombError) as exc:
        raise ValueError("Unable to read this bible. Save as DOCX with inline PNG or JPEG pictures.") from exc
    film = blocks[0]["fields"]
    if not film.get("title"):
        raise ValueError("Supply Title and Story under [Film], with up to 12,000 story characters.")
    if film.get("mode","silent").lower() not in ("silent","dialogue","music"):
        raise ValueError("Mode must be silent, dialogue or music.")
    seconds = int(film.get("seconds",60))
    if not 6<=seconds<=960:
        raise ValueError("Seconds must be between 6 and 960.")
    assets, scenes, titles, performers = {}, {}, [], {}
    script_parts, explicit_chapters, continuity = [], [], None
    for b in blocks[1:]:
        kind, name, fields, pictures = b["kind"],b["name"],b["fields"],b["images"]
        if kind=="script":
            if fields.get("text"):
                script_parts.append(fields["text"])
            continue
        if kind=="chapter":
            if fields.get("text"):
                explicit_chapters.append({"title":name,"text":fields["text"]})
            continue
        if kind=="continuity":
            continuity = _parse_continuity(b)
            continue
        if kind=="title":
            titles.append(title_cue(name,fields.get("start",0),fields.get("end",4),
                                    fields.get("look","shadow").lower(),fields.get("layout","horizontal").lower()))
            if len(titles)>12:
                raise ValueError("Use up to 12 title cues.")
            continue
        if kind=="scene":
            shot = int(fields.get("shot",0))
            mode = fields.get("use","start").lower()
            if not 1<=shot<=160 or str(shot) in scenes or mode not in ("start","reference") or len(pictures)>1:
                raise ValueError("Each scene needs a unique Shot number (1–160), at most one image and Use set to start or reference.")
            plan = scene_blueprint.from_bible_fields(fields)
            scenes[str(shot)] = {"name":name,"use":mode,"fields":fields,"scene_plan":plan,"images":pictures}
            continue
        key = f"asset_{len(assets)+1:03d}"
        if any(a["name"].casefold()==name.casefold() for a in assets.values()):
            raise ValueError("Use a unique name for each asset, including "+name)
        spec = {k:v for k,v in fields.items() if k in ("face","hair","body","outfit","species","rendering","layout","lighting","landmarks","materials","access","exact_text")}
        if kind=="character":
            performers[key] = fields.get("performer") or fields.get("same_person_as")
            if fields.get("resembles"):
                if performers[key]:
                    raise ValueError(f"Choose either Performer or Resembles for {name}.")
                spec["resembles"] = fields["resembles"].strip()
            # Keep optional Word fields editable in the existing Body field.
            details = [k+": "+fields[k] for k in ("age","height","stature","build","proportions") if fields.get(k)]
            if details:
                spec["body"] = "\n".join(details+[spec.get("body","")]).strip()
        views = []
        if kind=="character" and fields.get("views"):
            names = [v.strip().lower() for v in re.split("[,，]",fields["views"])]
            if (len(names)!=len(pictures) or len(set(names))!=len(names)
                    or any(v not in CHARACTER_VIEWS for v in names)):
                raise ValueError(f"Check Views for {name}. Supply one unique label per picture in order: "
                                 +", ".join(CHARACTER_VIEWS)+".")
            views = [CHARACTER_VIEWS[v] for v in names]
        notes = "\n".join(k.replace("_"," ")+": "+v for k,v in fields.items() if k not in ("description","views"))
        assets[key] = {"id":key,"kind":"character" if kind=="shadow" else kind,"name":name,
            "form":"shadow" if kind=="shadow" else "standard","identity_id":"",
            "description":fields.get("description") or name,"design_notes":notes,"design_spec":spec,
            "images":pictures,"view_roles":views,"suggestions":"","evidence":["Imported bible · "+name],
            "voice":None,"version":0,"versions":[],"approved":None}
    # Resolve after reading every section so a role can precede its performer.
    for key, performer in performers.items():
        role = assets[key]
        resemblance = role["design_spec"].get("resembles")
        if performer or resemblance:
            name = (performer or resemblance).strip().casefold()
            source = next((k for k,a in assets.items() if k != key and a["kind"]=="character"
                           and a["name"].casefold()==name), None)
            if not source:
                raise ValueError(f"Unknown performer for {role['name']}. Supply another character's exact name.")
            if performer:
                role["identity_id"] = source
    raw_script = "\n\n".join(script_parts).strip()
    story = film.get("story","").strip()
    if len(story) > 12000 and not raw_script and not explicit_chapters:
        raw_script = story
        story = story[:12000]
    script_pkg = _build_script_package(raw_script, explicit_chapters)
    if not story and script_pkg:
        story = script_pkg["chapters"][0]["text"][:12000]
    if not story or len(story)>12000:
        raise ValueError("Supply Title and Story under [Film], with up to 12,000 story characters.")
    if not assets:
        raise ValueError("Add at least one named character, location or other asset section.")
    for scene in scenes.values():
        fields = scene["fields"]
        for field,kind in (("cast","character"),("location","location"),("props","prop")):
            names = [s.strip() for s in re.split("[,，]",fields.get(field,"")) if s.strip()]
            if field=="location" and field in fields and not names:
                fields.pop(field)
            if field=="location" and len(names)>1:
                raise ValueError("Select one location per scene.")
            for name in names:
                if not any(a["kind"]==kind and a["name"]==name for a in assets.values()):
                    raise ValueError(f"Scene {scene['name']} refers to an unknown {kind} named {name}.")
    if timed(scenes):
        # Music can have a fractional duration. Check it against the actual audio when planning.
        scene_spans(scenes, None if film.get("mode","").lower()=="music" else seconds)
    style = "\n".join(k.replace("_"," ")+": "+v for k,v in film.items()
                      if k not in ("title","story","mode","seconds","lyrics","music_prompt"))
    result = {"title":film["title"],"story":story,"mode":film.get("mode","silent").lower(),
              "style":style,"seconds":seconds,"assets":assets,"scenes":scenes,"titles":titles,
              "lyrics":film.get("lyrics",""),"music_prompt":film.get("music_prompt","")}
    if script_pkg:
        result["script"] = script_pkg
    if continuity:
        result["continuity"] = continuity
    return result


def preview(parsed):
    if timed(parsed["scenes"]):
        for number,start,end in scene_spans(parsed["scenes"],None):
            parsed["scenes"][number]["timing"] = {"start":start/24,"end":end/24,"clips":math.ceil((end-start)/192)}
    for item in [*parsed["assets"].values(),*parsed["scenes"].values()]:
        thumbnails = []
        for raw in item["images"]:
            with Image.open(io.BytesIO(raw)) as im:
                im.thumbnail((220,180))
                buffer = io.BytesIO()
                im.save(buffer,format="PNG")
                thumbnails.append("data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode())
        item["images"] = thumbnails
    return parsed


def apply(project, root, parsed, publish):
    def save(raw, role):
        return {**media.save_bytes(root,raw,".png","bible.png"),"role":role,"source":"bible"}

    for asset in parsed["assets"].values():
        role = {"character":"identity_photo","location":"establishing_wide"}.get(asset["kind"],"main")
        if asset["form"]=="shadow":
            role = "silhouette_profile"
        views = asset.pop("view_roles", [])
        asset["images"] = [save(raw,views[i] if views else (role if i==0 else f"reference_{i}"))
                           for i,raw in enumerate(asset["images"])]
        if publish and (asset["images"] or asset["kind"]=="mechanism"):
            asset["version"] = 1
            approved = {k:copy.deepcopy(v) for k,v in asset.items() if k not in ("versions","approved","evidence","suggestions")}
            asset["approved"] = approved
            asset["versions"] = [copy.deepcopy(approved)]
    for scene in parsed["scenes"].values():
        pictures = scene.pop("images")
        scene["image"] = save(pictures[0],"scene") if pictures else None
    project.update(analyzed=True,style=parsed["style"],assets=parsed["assets"],
                   bible={"seconds":parsed["seconds"],"scenes":parsed["scenes"],"titles":parsed["titles"]})
    if parsed.get("script") and not project.get("script"):
        project["script"] = copy.deepcopy(parsed["script"])
    if parsed.get("continuity") and not project.get("chapter_handoff"):
        project["chapter_handoff"] = copy.deepcopy(parsed["continuity"])


def timed(scenes):
    return any({"start","end","duration"} & scene["fields"].keys() for scene in scenes.values())


def scene_seconds(value):
    parts = str(value).strip().split(":")
    if not 1<=len(parts)<=3:
        raise ValueError("Use seconds or mm:ss for scene times.")
    total = 0
    for i,part in enumerate(parts):
        number = float(part)
        if not math.isfinite(number) or number<0 or (i and number>=60):
            raise ValueError("Use finite, nonnegative scene times in seconds or mm:ss.")
        total = 60*total+number
    if total>960.05:
        raise ValueError("Scene times must fit within 960 seconds.")
    return total


def scene_spans(scenes, duration):
    fps = contracts.CAPABILITIES["fps"]
    cursor, spans = 0., []
    for number in sorted(scenes,key=int):
        fields = scenes[number]["fields"]
        start = scene_seconds(fields.get("start",cursor))
        if round(start*fps)!=round(cursor*fps):
            raise ValueError(f"Scene {number} must start where the previous scene ends ({cursor:g} s).")
        if "end" in fields:
            end = scene_seconds(fields["end"])
            if "duration" in fields and round((start+scene_seconds(fields["duration"]))*fps)!=round(end*fps):
                raise ValueError(f"Scene {number} has inconsistent duration and end time.")
        elif "duration" in fields:
            end = start+scene_seconds(fields["duration"])
        else:
            raise ValueError(f"Scene {number} needs Duration or End when using timed scenes.")
        if end>960.05:
            raise ValueError("Scene times exceed 960 seconds.")
        spans.append((number,round(cursor*fps),round(end*fps)))
        cursor=end
    if duration is not None:
        if abs(cursor-duration)>.05:
            raise ValueError(f"Timed scenes cover {cursor:g} s but the film runs {duration:g} s. Adjust the last scene or running time.")
        number,start,_ = spans[-1]
        spans[-1] = (number,start,round(duration*fps))
    if any(end-start<fps for _,start,end in spans):
        raise ValueError("Each timed scene needs at least one second.")
    return spans


def scene_for(project, index):
    scenes = project.get("bible",{}).get("scenes",{})
    rows = project.get("storyline") or []
    guide = rows[index].get("scene_bible",{}) if index<len(rows) else {}
    scene = scenes.get(guide.get("number",str(index+1)),{})
    if guide.get("direction_override"):
        # A revised beat applies only to this working cut. Keep the source Bible and its still intact.
        return {**scene,"image":None,"use":"reference","fields":guide["direction"],"scene_plan":guide["scene_plan"]}
    if guide.get("part",1)>1:
        # Never replay the first frame of a long scene in the middle of the action.
        return {**scene,"image":None}
    return scene


def scene_label(number, extension_index=0):
    """Format a canonical scene label: 'Scene 1', 'Scene 1 Extension 1', 'Scene 1 Extension 2'."""
    ext = max(0, int(extension_index or 0))
    return f"Scene {number}" if ext == 0 else f"Scene {number} Extension {ext}"


def assign_scenes(project, slots):
    scenes = project.get("bible",{}).get("scenes",{})
    ids = {a["name"]:k for k,a in project["assets"].items()}
    for index,slot in enumerate(slots):
        number = slot.pop("scene_number",str(index+1))
        scene = scenes.get(number)
        if not scene:
            continue
        part = slot.pop("part",1)
        parts = slot.pop("parts",1)
        ext = max(0, int(part) - 1)
        label = scene_label(number, ext)
        fields = scene["fields"]
        plan = scene.get("scene_plan") or scene_blueprint.from_bible_fields(fields)
        guide = {"name":scene["name"],"number":number,"part":part,"parts":parts,
                 "extension_index":ext,"label":label,
                 "direction":fields,"scene_plan":plan,"has_picture":bool(scene.get("image")) and part==1}
        if "location" in fields:
            guide["location_id"] = ids[fields["location"]]
        if "cast" in fields:
            guide["cast"] = [ids[n.strip()] for n in re.split("[,，]",fields["cast"]) if n.strip()]
        guide["props"] = [ids[n.strip()] for n in re.split("[,，]",fields.get("props","")) if n.strip()]
        slot["scene_bible"] = guide
        slot["scene_number"] = str(number)
        slot["extension_index"] = ext
        slot["scene_parts"] = int(parts)
        slot["scene_label"] = label
    assigned = {s["scene_bible"]["number"] for s in slots if "scene_bible" in s}
    for number in scenes:
        if number not in assigned:
            raise ValueError(f"Scene {number} is outside the {len(slots)}-shot timeline. Increase the running time.")
    return slots


def apply_scene(row, guide, assets):
    if "location_id" in guide:
        row["location_id"] = guide["location_id"]
    if "cast" in guide:
        row["cast"] = guide["cast"]
    extras = [key for key in row["asset_ids"] if key in assets and assets[key]["kind"] not in {"character","location"}]
    required = list(dict.fromkeys([row["location_id"],*row["cast"],*guide["props"]]))
    limit = contracts.CAPABILITIES["image_references"]-int(guide["has_picture"])
    if len(required)>limit:
        raise ValueError("A scene picture leaves room for three pictured assets. Split this scene into two shots.")
    row["asset_ids"] = list(dict.fromkeys(required+extras))[:limit]
    if guide["part"]>1:
        row["relation"] = "continue"
    elif guide["has_picture"] or guide["parts"]>1:
        row["relation"] = "new_scene"


def scene_direction(scene):
    return scene["name"]+". "+" ".join(f"{k}: {v}" for k,v in scene["fields"].items() if k not in ("shot","use"))
