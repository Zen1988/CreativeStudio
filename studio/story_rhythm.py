"""Private planning context. The score can motivate an edit but never supplies its subject."""
import re


def light_reveals(state):
    """Give a motivated flash sequence one visible change per existing beat."""
    shots=state.get("shots") or []
    titles=sorted(state.get("titles") or [],key=lambda c:c.get("start",0))
    if len(shots)<4 or len(titles)<2:
        return []
    starts=[0]
    for shot in shots:
        starts.append(starts[-1]+round(24*shot["duration"]))
    for title,credit in zip(titles,titles[1:]):
        if title.get("look") not in ("ink","shadow") or credit.get("look")!="white":
            continue
        start=round(24*title["start"])
        last=round(24*credit["start"])
        if (start not in starts[2:-1] or not start+24<=last<starts[-1]
                or title["end"]>credit["start"]):
            continue
        k=starts.index(start)
        a,b=shots[k-2:k]
        if not a.get("outgoing",{}).get("location_id") or a["outgoing"]["location_id"]!=b.get("incoming",{}).get("location_id"):
            continue
        if any(s.get("chapter_start") or s.get("edit_reset") for s in shots[k-1:k+1]):
            continue
        wall=" ".join(a.get(f,"") for f in ("image_prompt","motion_prompt","original_motion_prompt"))
        shade=" ".join(b.get(f,"") for f in ("image_prompt","motion_prompt","original_motion_prompt"))
        if (not re.search(r"wall|plaster|masonry|墙|牆|灰泥",wall,re.I)
                or not re.search(r"shadow|silhouette|投影|影子|暗影",shade,re.I)
                or not re.search(r"lightning|thunderstorm|闪电|閃電|雷光",wall+" "+shade,re.I)):
            continue
        credit_index=max(n for n,t in enumerate(starts) if t<=last)
        if any(s.get("chapter_start") or s.get("edit_reset") for s in shots[k:credit_index+1]):
            continue
        moments=[
            (k-2,starts[k-2],"surface","Let local light fall away as the camera passes it. One cold flash reveals only the wet wall. Hold the surface and let the light decay."),
            (k-1,starts[k-1],"projection","A second flash on the same wall reveals one flat cast shadow connected to a body beyond the edge. Retain surface texture. The outline has no interior features. Let it recede into dark."),
            (k,start,"title","The next flash clears the shadow. Keep the center light and unoccupied for the title in post. Fade toward black."),
            (credit_index,last,"credit","One final glint introduces the credits in post. Fall back to dark and hold before the story resumes.")]
        if len({n for n,_,_,_ in moments})!=4:
            continue
        events=[dict(shot=shots[n]["id"],frame=frame,beat=beat,cause="lightning",direction=cue)
                for n,frame,beat,cue in moments]
        card=shots[k]
        text=" ".join(card.get(key,"") for key in ("image_prompt","motion_prompt","original_motion_prompt"))
        empty=all(not card.get(side,{}).get(key) for side in ("incoming","outgoing")
                  for key in ("cast","held_props","mechanisms"))
        if (title["look"]=="ink" and empty and not card.get("keyframe") and not card.get("candidate_image")
                and last==starts[k+1] and 0<=last-round(title["end"]*24)<=8
                and re.search(r"ember|spark|火星|火屑|火花",text,re.I)
                and re.search(r"black|黑场|黑場|全黑|黑底|熄灭|熄滅",text,re.I)
                and re.search(r"title|typography|lettering|片名|字幕|题字|題字",text,re.I)):
            events[2].update(background="embers",until=last,
                             direction="Flash once from black. Reveal exact white lettering on black with edge embers in post. Return to black before the credits.")
        return events
    return []


def chorus(row):
    for label in row.get("song_sections") or []:
        if re.search(r"candidate|pre[- ]?chorus|post[- ]?chorus|预副歌|預副歌|副歌前|候选|候選",label,re.I):
            continue
        if re.search(r"\bchorus(?:\b|\d)|副歌",label,re.I):
            return label
    return ""


def boundary(rows,index,mode):
    """Only a mapped entrance/return, never a candidate or an inferred change of scene."""
    if mode!="music" or index<0 or index+1>=len(rows):
        return {}
    a,b=map(chorus,rows[index:index+2])
    if bool(a)==bool(b):
        return {}
    lo=hi=index+int(bool(b))
    while lo and chorus(rows[lo-1]):
        lo-=1
    while hi+1<len(rows) and chorus(rows[hi+1]):
        hi+=1
    def beat(n):
        return str(rows[n].get("summary",""))[:140] if 0<=n<len(rows) else ""
    return dict(section=a or b,edge="enter" if b else "return",at=rows[index+1].get("start"),
                lead=beat(lo-1),first=beat(lo),last=beat(hi),resume=beat(hi+1))


def context(state,index,project):
    """Connect a reaction to its cause and a return to the last visit, even after an interlude."""
    shots=state["shots"]
    if len(shots)<2 or not project.get("story"):
        return {}
    rows=state.get("rows",[])
    def beat(n):
        s=shots[n]
        row=rows[n] if n<len(rows) else {}
        return dict(id=s["id"],seconds=round(s["duration"],2),
                    action=(s.get("original_motion_prompt") or s.get("motion_prompt") or row.get("summary",""))[:180])
    result=dict(story=project["story"][:1100],nearby=[beat(n) for n in range(max(0,index-2),min(index+3,len(shots)))])
    place=shots[index].get("incoming",{}).get("location_id")
    if place and index and shots[index-1].get("outgoing",{}).get("location_id")!=place:
        prior=next((i for i in range(index-2,-1,-1) if shots[i].get("outgoing",{}).get("location_id")==place),None)
        if prior is not None:
            visit=beat(prior)
            take=state.get("takes",{}).get(visit["id"],{})
            if take.get("video_pass"):
                review=next((r for r in reversed(state.get("reviews",[])) if r.get("id")==visit["id"]
                             and r.get("stage")=="video" and not r.get("withdrawn") and r.get("decision")=="pass"
                             and r.get("sha256")==take["video"]["sha256"]),{})
                visit["filmed_exit"]=str((review.get("observation") or {}).get("end_detail",""))[:200]
            result["last_visit"]=visit
    for key,i in (("incoming",index-1),("outgoing",index)):
        edge=boundary(rows,i,project.get("mode"))
        if edge:
            result[key]=edge
    return result


POST_REVEAL = ("Follow the walkers until they clear the view. Keep the gatepost crossing the foreground. "
               "Carry the filmed movement around that same post to reveal the listener before the reaction.")


def transition(state,i):
    """Tie changes of time, movement and light to the authored action on either side."""
    a,b=state["shots"][i:i+2]
    def description(shot):
        return " ".join(str(shot.get(k,"")) for k in ("image_prompt","motion_prompt","scene_plan"))
    left,right=description(a),description(b)
    if b.get("relation")!="new_scene":
        return None
    if b.get("chapter_start") or b.get("edit_reset"):
        if re.search(r"lantern|torch|flashlight|提灯|手电|船灯",right,re.I) and i+2<len(state["shots"]):
            c=state["shots"][i+2]
            if (b["duration"]>=4 and b.get("outgoing",{}).get("location_id")
                    and b["outgoing"]["location_id"]==c.get("incoming",{}).get("location_id")
                    and re.search(r"empty|missing|vacant|空荡|空空|不见|失踪",description(c),re.I)):
                return dict(mode="time_jump",why="Establish the new time before the discovery.",
                    bridge="Cut to dim light. Follow the bearer approaching. Let the light reach the edge of the search area. Save the discovery for the following view.")
        if re.search(r"black|fade|熄灭|黑场|消失",left,re.I) and re.search(r"daylight|morning|sunlight|晨光|白天",right,re.I):
            return dict(mode="time_jump",why="Darkness ends the preceding beat.",
                        bridge="Cut directly from the last dark frame to daylight. Start the new action in clear morning light.")
        return None
    post=r"gate ?post|pillar|门柱|牌楼|右柱|门框"
    if (re.search(post,left,re.I) and re.search(post,right,re.I)
            and re.search(r"passing|passes|walk|走|经过",left,re.I)
            and re.search(r"footsteps|hears?|prick|perk|听见|脚步",right,re.I)):
        return dict(mode="cause_effect",why="The passing subjects motivate a reaction beyond the same gatepost.",
                    bridge=POST_REVEAL)
