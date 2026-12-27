"""Compare a matched pair of portrait renders without exposing checkpoint labels."""
import io
from pathlib import Path

from . import frame_review, media, sdxl


def crops(directory, candidates, regions):
    from PIL import Image
    if set(candidates)!=set(sdxl.ASIAN_REALISM) or not regions:
        raise ValueError("Expected both Asian Realism renders and a region for each actor.")
    size=None
    result={}
    for tag,item in candidates.items():
        with Image.open(media.verify(item)) as image:
            if size and size!=image.size:
                raise ValueError("Comparison frames have different dimensions.")
            size=image.size
            result[tag]=[]
            for x,y,w,h in regions:
                if min(x,y)<0 or min(w,h)<64 or x+w>size[0] or y+h>size[1]:
                    raise ValueError("Invalid portrait comparison region.")
                buf=io.BytesIO()
                image.crop((x,y,x+w,y+h)).convert("RGB").save(buf,"PNG")
                result[tag].append(media.save_bytes(directory,buf.getvalue(),".png","face.png"))
    return result


def compare(engine,job,portrait,faces,reverse=False):
    """Ask for absolute likeness as well as relative preference. A win alone cannot pass a face."""
    order=sorted(sdxl.ASIAN_REALISM,reverse=reverse)
    images=[("Approved character portrait",portrait),("Candidate A",faces[order[0]]),
            ("Candidate B",faces[order[1]])]
    def options(*values):
        return {"type":"string","enum":list(values)}
    fields={}
    for letter in "AB":
        fields[letter+"_evidence"]={"type":"string","minLength":16,"maxLength":230}
        fields[letter+"_likeness"]=options("same","similar","different","unclear")
        fields[letter+"_quality"]=options("natural","distorted","unclear")
    fields["closer"]=options("A","B","tie","unreadable")
    question=("Compare two renderings of a fictional film character to the FIRST image, the approved "
              "portrait. Inspect each separately. Describe visible matches or differences in the eye "
              "sockets and spacing, bridge, nose tip, jaw, cheek contour and apparent age. Account for "
              "viewpoint, expression, downward gaze and light. Ignore hair styling, glasses and clothing "
              "as identity evidence. Same means convincing continuity, similar means some resemblance "
              "but a casting change is visible, different means incompatible features. Do not assume "
              "either is the right character. Unclear if insufficient detail. Quality concerns visible "
              "anatomical distortion or seams only. Pick the closer likeness even if both are imperfect, "
              "or tie if indistinguishable. Never favor the more attractive or more polished picture.")
    response=engine.survey_opening(job,question,frame_review.obj(fields),images)
    if any(response.get(k) not in v["enum"] if "enum" in v else
           len(str(response.get(k) or "").strip())<16 for k,v in fields.items()):
        raise ValueError("Incomplete Director portrait comparison.")
    ratings={tag:{k:response[letter+"_"+k] for k in ("evidence","likeness","quality")}
             for letter,tag in zip("AB",order)}
    pick=dict(zip("AB",order)).get(response["closer"])
    return dict(reviewer=Path(engine.config["image_quality"]["model"]).name,
                order=order,ratings=ratings,closer=pick)


def decide(portraits, votes):
    """Require independent support across a majority of actors, never average away a casting failure."""
    if not portraits or len(portraits)!=len(votes):
        raise ValueError("Every portrait needs a pair of reviews.")
    wins=dict.fromkeys(sdxl.ASIAN_REALISM,0)
    actors=[]
    for ref,pair in zip(portraits,votes):
        if (len(pair)!=2 or pair[0]["reviewer"]==pair[1]["reviewer"]
                or pair[0]["order"]!=pair[1]["order"][::-1]):
            raise ValueError("Use distinct reviewers and reverse the order.")
        eligible=[]
        for tag in wins:
            ratings=[v["ratings"][tag] for v in pair]
            if all(r["likeness"]=="same" and r["quality"]=="natural" for r in ratings):
                eligible.append(tag)
        pick=pair[0]["closer"] if pair[0]["closer"]==pair[1]["closer"] else None
        if pick:
            wins[pick]+=1
        actors.append(dict(name=ref["name"],portrait=ref["sha256"],preferred=pick,
                           convincing=eligible,reviews=pair))
    preferred=next((k for k,n in wins.items() if n>len(actors)/2),None)
    trusted=[tag for tag in wins if all(tag in actor["convincing"] for actor in actors)]
    choice=preferred if preferred in trusted else trusted[0] if len(trusted)==1 else None
    return dict(actors=actors,wins=wins,preferred=preferred,choice=choice)

def recommendation(trial,portrait):
    """A vote can select a repair worker for this shot, but cannot approve a frame."""
    if not trial or not portrait.get("sha256"):
        return None
    for actor in trial["actors"]:
        if actor["portrait"]==portrait["sha256"]:
            for tag in (actor["preferred"],trial["choice"]):
                if tag in actor["convincing"] and tag in sdxl.ASIAN_REALISM:
                    return tag
    return None


def graph(variant,source,plans,seed):
    """Isolate the text and IP adapter per actor. Only the compositing step sees earlier repairs."""
    from . import local_repair
    if not plans or any(p.get("kind")!="face" or len(p["regions"])!=1 for p in plans):
        raise ValueError("Each portrait needs exactly one face mask.")
    built={}
    covered=[]
    previous=None
    for i,plan in enumerate(plans):
        x,y,w,h,_=plan["regions"][0]
        if min(x,y)<0 or min(w,h)<64 or any(x<a+c and x+w>a and y<b+d and y+h>b for a,b,c,d in covered):
            raise ValueError("Face masks must be separate.")
        covered.append((x,y,w,h))
        part=local_repair.graph("studio_"+source["sha256"]+".png",
                                dict(plan,model=sdxl.ASIAN_REALISM[variant]),seed+i)
        def node(key):
            return key if key in ("source","model","adapter","vision") else f"actor_{i}_{key}"
        for key,spec in part.items():
            if key=="result":
                continue
            values={k:([node(v[0]),v[1]] if isinstance(v,list) else v) for k,v in spec["inputs"].items()}
            if key=="protect" and previous:
                values["destination"]=previous
            built[node(key)]=dict(class_type=spec["class_type"],inputs=values)
        previous=[node("protect"),0]
    built["result"]=dict(class_type="PreviewImage",inputs=dict(images=previous))
    return built
