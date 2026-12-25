"""Compare each visible performer to their own portrait across interruptions in visibility."""
from . import frame_review


CORRECTION = ("Anchor each actor to their own Bible portrait. Preserve eye spacing, eyelid shape, cheek "
              "volume, nose and jaw outline through turns. Stagger the walking lanes, ease the camera move "
              "and keep foreground objects clear of eyes where the script permits. After an obstruction "
              "resume the same face, angle, glasses and expression.")


def collect(actors,windows,total):
    tracks={}
    for key,name in actors.items():
        visible,distorted,unclear,returns=[],[],[],[]
        for n in range(1,total+1):
            status=windows[(n-1)//frame_review.BATCH]["frames"][str(n)]["face_"+key]
            if status=="obscured":
                continue
            if status=="distorted":
                distorted.append(n)
            if status=="unclear":
                unclear.append(n)
            if visible and visible[-1]!=n-1:
                returns.append([visible[-1],n])
            visible.append(n)
        # Keep the first reappearance AND a slightly later view. Even a brief
        # deformation can settle before the next evenly spaced sample.
        points=set(unclear)
        if visible:
            points.update([visible[0],visible[len(visible)//2],visible[-1]])
        for before,after in returns:
            points.update([before,after])
            points.add(next((n for n in visible if n>=after+3),visible[-1]))
        tracks[key]=dict(name=name,distorted=distorted,returns=returns,frames=sorted(points))
    return tracks


def survey(name,numbers):
    prompt=(f"Inspect only {name}. Compare the labelled Bible portrait with the chronological source frames "
            f"{numbers}. Other people are separate identities. Track eye spacing, eyelids, nose bridge, "
            "cheekbones, mouth and jaw shape. Examine the first readable view after each obstruction. "
            "A different face in the same clothes is a mismatch. A stretched eye or melting cheek in a single "
            "frame is distorted even if it recovers. Allow perspective, expression, blinking and lighting. "
            "Cite frame numbers and actual visible geometry separately for the eyes and lower face. "
            "Gaze, action, hair and costume cannot establish facial consistency. Use unclear when unverifiable.")
    detail={"type":"string","minLength":1,"maxLength":240}
    return prompt,frame_review.obj({"eyes":detail,"contour":detail,
           "identity":{"type":"string","enum":["same","different","unclear"]},
           "geometry":{"type":"string","enum":["stable","distorted","unclear"]}})


def compare(engine,job,video,report,assets):
    tracks=report["face_tracks"]
    numbers=sorted({n for t in tracks.values() for n in t["frames"]})
    if not numbers:
        return {}
    _,images=frame_review.comparison_images(engine,job,video,report,numbers)
    frames=dict(zip(numbers,images,strict=True))
    findings={}
    for key,t in tracks.items():
        points=t["frames"]
        if not points:
            continue
        pictures=assets[key].get("images") or []
        ref=next((r for role in ("identity_photo","face_closeup") for r in pictures
                  if r.get("role")==role),pictures[0] if pictures else None)
        if not ref:
            return {"decision":"uncertain","checks":{"face_continuity":"uncertain"},
                    "evidence":"Missing portrait for "+t["name"],"correction":CORRECTION}
        # Each bounded group keeps the same portrait and earliest visible sample.
        groups=[points[:7]]+[[points[0],*points[i-1:i+5]] for i in range(7,len(points),5)]
        for group in groups:
            result=engine.survey_face_track(job,key,t["name"],ref,[(n,frames[n]) for n in group])
            evidence=f"{t['name']} · frames {group}. "+str(result.get("eyes",""))+" "+str(result.get("contour",""))
            findings.setdefault(key,[]).append(evidence)
            failed=result.get("identity")=="different" or result.get("geometry")=="distorted"
            if (failed or result.get("identity")!="same" or result.get("geometry")!="stable"
                    or any(str(result.get(k) or "").strip().lower() in ("","unclear","none","n/a","pass")
                           for k in ("eyes","contour"))):
                return dict(decision="repair" if failed else "uncertain",
                            checks={"face_continuity":"fail" if failed else "uncertain"},
                            evidence=evidence,correction=CORRECTION,findings={"face_continuity":findings})
    return {"decision":"pass","checks":{"face_continuity":"pass"},"findings":{"face_continuity":findings}}
