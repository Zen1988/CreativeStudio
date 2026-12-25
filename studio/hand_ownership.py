"""Disambiguate shared or conflicting wrist readings in ensemble shots."""
import copy
import io
import json
from PIL import Image

from . import frame_review, hand_continuity, media, wrist_pose


def suspect(plan,windows,report):
    if len(plan.get("actors",{}))<2:
        return False
    if "hand_continuity" in report["issues"]:
        return True
    for w in windows:
        for row in w["hands"]["frames"].values():
            if any("_" in label for pair in row.values() for label in pair.values()):
                return True
    return False


def overlap(a,b):
    width=max(0,min(a[2],b[2])-max(a[0],b[0]))
    height=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=width*height
    return area/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area)


def paths(detections,width,height):
    """Follow separated bodies only. A detector dropout in mid-frame is not an exit."""
    tracks={i:[body] for i,body in enumerate(sorted(detections[0],key=lambda b:b["box"][0]))}
    for bodies in detections[1:]:
        used=set()
        for history in tracks.values():
            if not history[-1]:
                history.append(None)
                continue
            box=history[-1]["box"]
            matches=[i for i,b in enumerate(bodies) if overlap(box,b["box"])>.25]
            if len(matches)==1 and matches[0] not in used:
                used.add(matches[0])
                history.append(bodies[matches[0]])
            elif not matches and len(history)>=3 and edge_exit(history,width,height):
                history.append(None)
            else:
                return {}
        # Re-entry, a new cast member or an ambiguous crossing requires a new visual identification.
        if len(used)!=len(bodies):
            return {}
    return tracks


def edge_exit(history,width,height):
    left,top,right,bottom=history[-1]["box"]
    x,y,r,b=history[max(0,len(history)-5)]["box"]
    return ((right>=width*.98 and left>x and right-left<(r-x)*.8)
            or (left<=width*.02 and right<r and right-left<(r-x)*.8)
            or (bottom>=height*.98 and top>y and bottom-top<(b-y)*.8)
            or (top<=height*.02 and bottom<b and bottom-top<(b-y)*.8))


def crop(folder,scan,raw,body):
    size=scan["width"],scan["height"]
    with Image.frombytes("RGB",size,raw) as image:
        if body:
            x,y,r,b=body["box"]
            pad=max(12,round((r-x)*.12))
            image=image.crop((max(0,int(x)-pad),max(0,int(y)-pad),
                              min(size[0],int(r)+pad),min(size[1],int(b)+pad)))
        data=io.BytesIO()
        image.save(data,format="PNG",compress_level=1)
        return media.save_bytes(folder,data.getvalue(),".png","actor.png")


def bind(engine,job,scan,actors,folder):
    try:
        detect=wrist_pose.load_people()
    except ImportError:
        return {}
    if not detect:
        return {}
    detections=[]
    for n,raw in frame_review.decode(scan,engine.ffmpeg):
        bodies=detect(scan,raw)
        if n==1:
            if len(bodies)!=len(actors):
                return {}
            first=raw
        detections.append(bodies)
    tracks=paths(detections,scan["width"],scan["height"])
    if not tracks:
        return {}
    images=[("Reference "+name,job["face_portraits"][key]) for key,name in actors.items()]
    images.extend((f"Body {i}",crop(folder,scan,first,history[0])) for i,history in tracks.items())
    labels=job["hand_appearance"]
    prompt=("Match each body crop to one actor by their visible appearance, hair and clothing. "
            "Use each body at most once. If uncertain choose unclear. Cite clothing and visible features. "
            "Cast data: "+json.dumps(labels,ensure_ascii=False))
    fields={key:{"type":"string","enum":[*(str(i) for i in tracks),"unclear"]} for key in actors}
    fields["evidence"]={"type":"string","minLength":1,"maxLength":320}
    mapping=engine.survey_hands(job,prompt,frame_review.obj(fields),images)
    if not mapping.get("evidence"):
        return {}
    if any(mapping.get(k)=="unclear" for k in actors):
        mapping=match_outfits(engine,job,actors,images[len(actors):],mapping)
    if {mapping.get(k) for k in actors}!={str(i) for i in tracks}:
        return {}
    return {key:tracks[int(mapping[key])] for key in actors}


def match_outfits(engine,job,actors,crops,prior):
    """Ask the reverse question without mixing portraits into the body lineup."""
    outfits=[(job["hand_appearance"][k].get("outfit") or "").strip() for k in actors]
    names=list(actors.values())
    if not all(outfits) or len(set(outfits))!=len(actors) or len(set(names))!=len(actors):
        return {}
    prompt=("Identify the wearer of each numbered body crop using the cast wardrobe descriptions. "
            "For each crop name the actor whose clothes and hair are visible. Use unclear when "
            "the distinguishing details are not visible. Cite visible details from each numbered crop. "
            "Wardrobe: "+json.dumps(list(job["hand_appearance"].values()),ensure_ascii=False))
    fields={label:{"type":"string","enum":[*names,"unclear"]} for label,_ in crops}
    fields["evidence"]={"type":"string","minLength":1,"maxLength":320}
    answer=engine.survey_hands(job,prompt,frame_review.obj(fields),crops)
    if not answer.get("evidence") or {answer.get(label) for label,_ in crops}!=set(names):
        return {}
    identified={answer[label]:str(i) for i,(label,_) in enumerate(crops)}
    if any(prior.get(k) not in ("unclear",identified[name]) for k,name in actors.items()):
        return {}
    return {k:identified[name] for k,name in actors.items()}


def survey(actor,numbers,isolated):
    labels={"type":"string","enum":list(hand_continuity.ROLES)}
    fields=frame_review.obj({"presence":{"type":"string","enum":["present","out","unclear"]},
                             "left":labels,"right":labels})
    schema=frame_review.obj({"frames":frame_review.obj({str(n):fields for n in numbers}),
                             "evidence":{"type":"string","minLength":1,"maxLength":300}})
    prompt=("Follow ONLY the referenced actor "+json.dumps(actor,ensure_ascii=False)+". "
            +("Each image is cropped around this person's body. " if isolated else "")+
            "For each source frame decide presence first. An actor facing away is present. Out means the "
            "whole actor has left, including their hands. For out use hidden twice. Never borrow another "
            "person's arm. Trace each wrist back through its own sleeve and elbow to this torso. "
            "Report each anatomical wrist separately. Left and right are the actor's own sides. "
            "If each supports a separate object, report holding for both hands. A hand adjusting "
            "glasses is face, carrying an object is holding. A pose alone cannot prove contact. "
            "Do not invent actions for unseen wrists. Cite the actor's sleeve and the observed contacts.")
    return prompt,schema


def hand_pair(sample,tracked):
    if sample["presence"]=="out" and not tracked:
        return {"active":"hidden","second":"hidden"}
    if sample["presence"]!="present":
        return {"active":"unclear","second":"hidden"}
    labels=[]
    for side in hand_continuity.SIDES:
        role=sample[side]
        labels.append(role if role in ("idle","hidden","unclear") else side+"_"+role)
    # Decode acts on the active role first. An idle wrist cannot clear the other wrist.
    labels.sort(key=lambda label:("_" not in label,label=="idle"))
    return dict(zip(("active","second"),labels))


def inspect_presence(engine,job,key,index,body,full,detail):
    """Reconcile an 'out' reading inside an identified body track, one frame at a time."""
    prompt=("Inspect only source frame "+str(index)+" and its detail of "+
            json.dumps(job["hand_appearance"][key],ensure_ascii=False)+
            ". These are two views of the same instant. Trace the actor's own arms from the "
            "clothing inside the detail. Report a role for each anatomical side. Hidden means "
            "the wrist is outside the picture or concealed, including when only a sliver of "
            "the actor remains. Use unclear for a visible action of uncertain ownership. "
            "Do not infer contact from pose alone. Describe visible evidence.")
    hints={side:[round(v) for v in body["points"][i]]
           for side,i in zip(hand_continuity.SIDES,(9,10)) if body["scores"][i]>=4}
    if hints:
        prompt+=" Possible wrist locations (full image pixels from top left): "+json.dumps(hints)
    role={"type":"string","enum":list(hand_continuity.ROLES)}
    fields=frame_review.obj({"left":role,"right":role,
                             "evidence":{"type":"string","minLength":1,"maxLength":260}})
    result=engine.survey_hands(job,prompt,fields,[("Full frame",full),("Actor detail",detail)])
    if not result.get("evidence","").strip():
        raise ValueError("Missing wrist evidence.")
    return hand_pair(dict(result,presence="present"),True),result["evidence"]


def resolve(engine,job,scan,reply,report):
    plan=scan["spec"].get("hands") or {}
    if not suspect(plan,reply["windows"],report):
        return reply,{}
    actors=plan["actors"]
    if not all(k in job.get("hand_appearance",{}) for k in actors):
        return reply,{}
    folder=engine.directory(job)
    tracks=bind(engine,job,scan,actors,folder) if all(k in job.get("face_portraits",{}) for k in actors) else {}
    updated=copy.deepcopy(reply)
    audit={key:{"exit_frame":None,"windows":[],
                "opening_box":tracks[key][0]["box"] if tracks else None} for key in actors}
    batch=[]
    for n,raw in frame_review.decode(scan,engine.ffmpeg):
        batch.append((n,raw))
        if len(batch)<frame_review.BATCH and n!=scan["count"]:
            continue
        w=updated["windows"][(n-1)//frame_review.BATCH]
        for key,name in actors.items():
            selected=[]
            for index,pixels in batch:
                body=tracks[key][index-1] if tracks else None
                if tracks and body is None:
                    audit[key]["exit_frame"]=audit[key]["exit_frame"] or index
                    w.setdefault("departed",{}).setdefault(str(index),[]).append(key)
                    w["hands"]["frames"][str(index)][key]={"active":"hidden","second":"hidden"}
                    frame=w["frames"][str(index)]
                    if frame.get("face_"+key) in ("visible","unclear"):
                        frame["face_"+key]="obscured"
                    continue
                selected.append((index,crop(folder,scan,pixels,body)))
            if not selected:
                continue
            prompt,fields=survey(job["hand_appearance"][key],[i for i,_ in selected],bool(tracks))
            ref=job.get("face_portraits",{}).get(key)
            images=[("Actor reference",ref)] if ref else []
            images.extend((f"Source frame {i}",x) for i,x in selected)
            result=engine.survey_hands(job,prompt,fields,images)
            evidence=result["evidence"]
            if not isinstance(evidence,str) or not evidence.strip():
                raise ValueError("Missing hand ownership evidence.")
            audit[key]["windows"].append({"start":selected[0][0],"end":selected[-1][0],
                                          "evidence":evidence,"frames":{}})
            w.setdefault("actor_evidence",{})[key]=evidence
            for index,detail in selected:
                sample=result["frames"][str(index)]
                pair=hand_pair(sample,bool(tracks))
                if tracks and sample["presence"]!="present":
                    full=crop(folder,scan,batch[index-batch[0][0]][1],None)
                    pair,proof=inspect_presence(engine,job,key,index,tracks[key][index-1],full,detail)
                    audit[key]["windows"][-1].setdefault("presence_checks",{})[str(index)]=proof
                    w.setdefault("wrist_evidence",{}).setdefault(key,{})[str(index)]=proof
                w["hands"]["frames"][str(index)][key]=pair
                audit[key]["windows"][-1]["frames"][str(index)]=pair
        batch=[]
    return updated,{"method":"body_tracks" if tracks else "individual_views","actors":audit}
