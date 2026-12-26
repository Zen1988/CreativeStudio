"""Private planning context. The score can motivate an edit but never supplies its subject."""
import re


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
