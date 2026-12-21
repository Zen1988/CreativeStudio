"""Place an ordered, untimed music-video bible on a reviewed song map."""
import math
import os
import re
import unicodedata
from bisect import bisect_left
from collections import defaultdict

from . import contracts, music_map, physical_logic, take_flow

FPS = contracts.CAPABILITIES["fps"]
LIMIT = FPS * contracts.CAPABILITIES["max_duration"]


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    # A Word scene may use simplified Chinese while the lyrics use traditional.
    if re.search("[一-鿿]", text):
        if os.name == "nt":
            import ctypes
            out = ctypes.create_unicode_buffer(len(text)*2+1)
            if ctypes.windll.kernel32.LCMapStringEx("zh-CN", 0x02000000, text, -1, out, len(out), None, None, 0):
                text = out.value
        else:
            try:
                from opencc import OpenCC
                text = OpenCC("t2s").convert(text)
            except ImportError:
                pass
    return text


def terms(text):
    result = set()
    for token in re.findall(r"[一-鿿]+|[^\W_]+", normalize(text)):
        if re.match("[一-鿿]",token):
            result.update(token[i:i+2] for i in range(len(token)-1))
        elif len(token)>2 and token not in {"the","her","his","and","for","she","with","from","this","that","into","are","you","your","our","they","was","its","but"}:
            result.add(token)
    return result


def round_number(text):
    match = re.search(r"(?:第\s*([一二三四五六七八九\d]+)\s*(?:轮|段副歌)|(?:chorus|round|副歌)\s*#?\s*(\d+))",normalize(text))
    if not match:
        return None
    number = match[1] or match[2]
    if number.isdecimal():
        return int(number)
    if number in list("一二三四五六七八九"):
        return "一二三四五六七八九".index(number)+1
    return None


def candidates(scenes, mapping, titles):
    """Return optional scene boundaries, strongest evidence first by weight."""
    choices = defaultdict(dict)
    def add(i, seconds, weight, reason):
        if 0<i<len(scenes):
            frame = round(seconds*FPS)
            if weight>choices[i].get(frame,(0,""))[0]:
                choices[i][frame]=(weight,reason)
    sections = sorted(mapping.get("sections",[]),key=lambda r:r["start"])
    choruses = [r for r in sections if re.search(r"\bchorus\b|副歌",r["label"],re.I)
                and not re.search(r"pre[- ]?chorus|预副歌",r["label"],re.I)]
    rounds = [round_number(s["name"]) for s in scenes]
    lyrics = [(row,terms(row["text"]),normalize(row["text"])) for row in mapping.get("lines",[])]
    grouped = set()
    titles = sorted(titles,key=lambda t:t["start"])
    for i,scene in enumerate(scenes):
        f = scene["fields"]
        name = scene["name"]
        text = " ".join([name,f.get("image_prompt",""),f.get("motion","")])
        if titles and re.search(r"片名|标题|title card|film title",text,re.I):
            add(i,titles[0]["start"],120,"title")
        if titles and re.search(r"署名|演职员|credits?",text,re.I):
            add(i,titles[min(1,len(titles)-1)]["start"],120,"credits")
            add(i+1,max(t["end"] for t in titles),120,"end of credits")
        n = rounds[i]
        if n and 1<=n<=len(choruses) and n not in rounds[:i]:
            chorus = choruses[n-1]
            add(i,chorus["start"],160,chorus["label"])
            # A numbered sequence may finish with unnumbered shots in the same setting.
            end = i+1
            while end<len(scenes) and (rounds[end]==n or (
                    not rounds[end] and f.get("location") and scenes[end]["fields"].get("location")==f["location"])):
                end+=1
            grouped.update(range(i,end))
            add(end,chorus["end"],80,"end of "+chorus["label"])
        if i in grouped:
            continue
        heading = terms(name)
        words = terms(text+" "+f.get("props",""))
        props = terms(f.get("props",""))
        for line,tokens,raw in lyrics:
            hits = words & tokens
            # A short prop name may have a modifier in the sung line.
            prop = any(re.fullmatch("[一-鿿]{2}",term) and re.search(term[0]+".{0,2}"+term[1],raw)
                       for term in props)
            if hits or prop:
                weight = 4+min(8,len(hits)*2)+12*bool(heading & hits or prop)
                start = line["start"]
                for section in sections:
                    if (line["id"] in section.get("lyric_ids",[]) and weight<12
                            and 0<start-section["start"]<3 and section["end"]-section["start"]<=LIMIT/FPS):
                        start = section["start"]
                add(i,start,weight,line["id"])
    return choices


def anchors(count, total, choices):
    """Highest scoring chronological subset with at least one second per scene."""
    # Subtracting the mandatory second per scene turns the constraint into a
    # nondecreasing sequence. Keep only the best path at each amount of slack.
    slack = total-count*FPS
    if slack<0:
        raise ValueError("The song needs at least one second per bible scene.")
    frontier = [(0,0,[(0,0,"start")])]
    for i in sorted(choices):
        proposals = []
        cursor = 0
        for frame,(weight,reason) in sorted(choices[i].items()):
            free = frame-i*FPS
            if not 0<=free<=slack:
                continue
            while cursor+1<len(frontier) and frontier[cursor+1][0]<=free:
                cursor+=1
            _,score,path = frontier[cursor]
            proposals.append((free,score+weight,path+[(i,frame,reason)]))
        merged = sorted(frontier+proposals,key=lambda t:(t[0],-t[1]))
        frontier = []
        for option in merged:
            if not frontier or option[1]>frontier[-1][1]:
                frontier.append(option)
    return frontier[-1][2]+[(count,total,"end")]


def nearest(points, target, low, high):
    pos = bisect_left(points,target)
    valid = [f for f in points[max(0,pos-1):pos+1] if low<=f<=high]
    return min(valid,key=lambda f:abs(f-target)) if valid else None


def split(left, right, count, lyrics, beats, limit=None):
    """Prefer lyric onsets near the ideal cut, then a nearby beat."""
    cuts = [left]
    for i in range(1,count):
        target = round(left+(right-left)*i/count)
        low,high = cuts[-1]+FPS,right-(count-i)*FPS
        if limit:
            low,high = max(low,right-limit*(count-i)),min(high,cuts[-1]+limit)
        target = min(high,max(low,target))
        radius = min(FPS*2,round((right-left)/count*.3))
        point = nearest(lyrics,target,max(low,target-radius),min(high,target+radius))
        if point is None:
            point = nearest(beats,target,max(low,target-10),min(high,target+10))
        cuts.append(point if point is not None else target)
    return cuts+[right]


def schedule(project):
    """A scene owns one continuous span. Only its render clips may subdivide it."""
    music = project["music"]
    analysis = music["prepared"]["analysis"]
    mapping = music.get("alignment") or {}
    if not mapping.get("approved"):
        mapping = {}
    total = round(float(analysis["duration"])*FPS)
    if not FPS<=total<=960*FPS:
        raise ValueError("Music timelines must span 1–960 seconds.")
    bible = project["bible"]
    items = sorted(bible["scenes"].items(),key=lambda item:int(item[0]))
    scenes = [s for _,s in items]
    lyrics = sorted({round(line["start"]*FPS) for line in mapping.get("lines",[])} |
                    {round(s["start"]*FPS) for s in mapping.get("sections",[]) if s.get("lyric_ids")})
    beats = sorted(round(float(t)*FPS) for t in analysis.get("beat_times",[]))
    cues = candidates(scenes,mapping,bible.get("titles",[]))
    locks = anchors(len(items),total,cues)
    boundaries = []
    for (i,a,_),(j,b,_) in zip(locks,locks[1:]):
        boundaries.extend(split(a,b,j-i,lyrics,beats)[:-1])
    boundaries.append(total)
    if sum(math.ceil((b-a)/LIMIT) for a,b in zip(boundaries,boundaries[1:]))>160:
        raise ValueError("The music plan exceeds 160 render clips. Split the production into chapters.")
    cuts,labels = [0],[]
    for (number,scene),a,b in zip(items,boundaries,boundaries[1:]):
        count = math.ceil((b-a)/LIMIT)
        cuts.extend(split(a,b,count,lyrics,beats,LIMIT)[1:])
        for part in range(1,count+1):
            labels.append(dict(scene_number=number,part=part,parts=count,arranged=True))
    return [{**slot,**label} for slot,label in zip(music_map.annotate_slots(cuts,{"lines":[],**mapping}),labels)]


def fully_directed(rows):
    return bool(rows) and all(
        row.get("arranged") and "location_id" in row["scene_bible"] and "cast" in row["scene_bible"]
        and all(row["scene_bible"]["direction"].get(k,"").strip() for k in ("motion","image_prompt"))
        for row in rows)


def movement(guide):
    """Split action at sentence or clause boundaries, keeping the last cue for last."""
    motion = guide["direction"]["motion"].strip()
    part, count = guide["part"],guide["parts"]
    if count==1:
        return motion
    phrases = [v.strip() for v in re.split(r"(?<=[。！？!?；;])|(?<=\.)\s+",motion) if v.strip()]
    if len(phrases)<count or (len(phrases)==count and min(map(len,phrases))<9):
        phrases = [v.strip() for v in re.split(r"(?<=[。！？!?；;，,])|(?<=\.)\s+",motion) if v.strip()]
    if len(phrases)==1:
        if part==count:
            return motion
        return "Hold the composition and sustain the existing movement without starting the final action."
    # Keep a trailing camera instruction with the action that precedes it.
    if len(phrases)>=count:
        indices = [i*len(phrases)//count for i in range(count)]
    else:
        indices = [(i*(len(phrases)-1))//(count-1) for i in range(count)]
    start = indices[part-1]
    stop = indices[part] if part<count else len(phrases)
    if start==stop:
        return "Continue the current movement and preserve the composition. Do not restart the action."
    return " ".join(phrases[start:stop])


def outline(slots):
    from . import scene_blueprint
    rows = []
    for index,slot in enumerate(slots):
        guide = slot["scene_bible"]
        label = guide["name"]
        if guide["parts"]>1:
            label += f" ({guide['part']}/{guide['parts']})"
        action = movement(guide)
        plan = dict(guide.get("scene_plan") or scene_blueprint.from_bible_fields(guide["direction"]))
        if guide["parts"]>1:
            plan["story"] = action
        carry = guide["part"]>1 or (index and take_flow.link(slots[index-1],slot))
        rows.append({"id":slot["id"],"summary":label+" · "+action,
                     "location_id":guide["location_id"],"cast":guide["cast"],
                     "asset_ids":[],"relation":"continue" if carry else "new_scene",
                     "scene_plan":plan})
    return rows


def details(rows,assets):
    from . import scene_blueprint
    shots = []
    for row in rows:
        guide = row["scene_bible"]
        frame = guide["direction"]["image_prompt"]
        action = movement(guide)
        # Keep any subsequent story edit, without appending the whole scene again.
        if row["summary"]!=outline([row])[0]["summary"]:
            action = row["summary"]
        if row["relation"]=="continue":
            action = take_flow.CARRY+" "+action
        plan = row.get("scene_plan") or guide.get("scene_plan") or scene_blueprint.from_bible_fields(guide["direction"])
        img_prompt = frame
        mot_prompt = frame+" "+action
        if scene_blueprint.has_authored_cinematography(guide["direction"]):
            img_prompt = scene_blueprint.merge_prompt(img_prompt, plan, temporal=False)
            mot_prompt = scene_blueprint.merge_prompt(mot_prompt, plan, temporal=True)
        state = dict(location_id=row["location_id"],cast=row["cast"],positions={},
                     outfits={},held_props={},mechanisms={})
        shot = {"id":row["id"],"relation":row["relation"],"duration":row["duration"],
                "asset_ids":row["asset_ids"],"image_prompt":img_prompt,
                "motion_prompt":mot_prompt,"dialogue":[],
                "incoming":{**state,"held_props":{}},"outgoing":{**state,"held_props":{}}}
        if scene_blueprint.has_scene_plan(plan):
            shot["scene_plan"] = plan
        shots.append(shot)
        selected = {k:{**assets[k],**(assets[k].get("approved") or {})} for k in row["asset_ids"]}
        plan_phys = physical_logic.resolve(shots[-1],selected,{"fields":guide["direction"]})
        physical_logic.bind_holds(shots[-1],plan_phys)
    return contracts.plan({"shots":shots},assets)
