import copy
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import contracts, director, frame_review as review, media, physical_logic


def candidate(plan,count=17):
    return dict(sha256="abc",version=review.VERSION,count=count,fps=24,width=2,height=2,
                spec={"physical":plan,"id":"shot_001"})


def packet(scan,modify=None):
    rows = {str(n):{k:choices[0] for k,choices in review.fields(scan["spec"]["physical"]).items()}
            for n in range(1,scan["count"]+1)}
    if modify:
        modify(rows)
    windows = [{"frames":dict(list(rows.items())[i:i+review.BATCH]),"evidence":"Clasp at frame 2.","correction":"Keep visible support."}
               for i in range(0,len(rows),review.BATCH)]
    return {"windows":windows,"fingerprint":contracts.digest([scan,"p"])}


class FrameTests(unittest.TestCase):
    def test_rear_recheck_requires_agreement_and_keeps_real_disconnections(self):
        from unittest.mock import Mock
        prop=dict(mode="hold",name="umbrella",first="left_hand",last="left_hand",holder="a",canopy=True)
        scan=candidate(dict(props={"p":prop},actors={"a":"Actor"}),3)
        scan["spec"].update(cast=["Actor"],rear_only=["a"],face_tracks={"a":"Actor"})
        def change(rows):
            for row in rows.values():
                row.update(face_a="visible",grip_p="unclear",canopy_p="unclear")
            rows["3"]["canopy_p"]="detached"
        reply=packet(scan,change)
        reply["windows"][0]["hands"]=dict(frames={str(n):{"a":dict(active="left_holding")} for n in range(1,4)})
        before=review.evaluate(scan,reply,"p")
        model=Mock()
        model.survey_opening.return_value=dict(evidence="Frame 1 shows the man's back and attached handle.",
            frames={"1":dict(view="back_of_head",support="left_hand"),
                    "2":dict(view="facial_features",support="right_hand"),
                    "3":dict(view="back_of_head",support="left_hand")})
        with patch.object(review,"comparison_images",return_value=([1,2,3],[{}, {}, {}])):
            updated,report=review.recheck_rear(model,{}, {},scan,reply,"p",before)
        self.assertEqual(report["flagged"],[2,3])
        self.assertEqual(report["issues"]["face_exposed"],2)
        self.assertFalse(report["opening_fault"])
        self.assertEqual(updated["windows"][0]["frames"]["3"]["canopy_p"],"detached")
        self.assertEqual(reply["windows"][0]["frames"]["1"]["grip_p"],"unclear")
        model.survey_opening.return_value=dict(evidence="Missing frames in the answer.",frames={})
        with patch.object(review,"comparison_images",return_value=([1,2,3],[{}, {}, {}])):
            _,report=review.recheck_rear(model,{}, {},scan,reply,"p",before)
        self.assertEqual(report["flagged"],[1,2,3])

    def test_rear_view_grip_failure_does_not_hide_identity_drift(self):
        prop=dict(mode="hold",name="umbrella",first="left_hand",last="left_hand",holder="a",canopy=True)
        scan=candidate(dict(props={"p":prop},actors={"a":"Actor"}),16)
        scan["spec"].update(rear_only=["a"],face_tracks={"a":"Actor"})
        def change(rows):
            for n,row in rows.items():
                row.update(face_a="obscured" if int(n)<13 else "visible",grip_p="left_hand",canopy_p="attached")
            rows["1"]["grip_p"]="unclear"
            rows["10"]["canopy_p"]="detached"
        report=review.evaluate(scan,packet(scan,change),"p")
        self.assertFalse(report["opening_fault"])
        self.assertEqual(report["flagged"],[1,10,13,14,15,16])
        self.assertIn("Frame 10",report["evidence"])
        self.assertIn(13,report["face_tracks"]["a"]["frames"])
        checks=review.failure(report)["checks"]
        self.assertEqual(checks["face_visibility"],"fail")
        self.assertEqual(checks["physical_contact"],"fail")

    def test_saved_generic_hand_still_requires_continuous_grip(self):
        edge={"cast":["actor"],"held_props":{"lamp":"Lin's hand"}}
        shot=dict(incoming=edge,outgoing=edge,image_prompt="Lin at the gate.",motion_prompt="Bends low.")
        assets={"actor":{"kind":"character","name":"Lin"},"lamp":{"kind":"prop","name":"lamp"}}
        plan=physical_logic.resolve(shot,assets,{})
        self.assertIn("grip_lamp",review.fields(plan))

    def test_chain_fails_on_single_frame_despite_general_pass(self):
        scan = candidate({"tether":{"side":"right","name":"chain","taut":True}})
        def change(rows):
            for row in rows.values():
                row["anchor"]="right_post"
            rows["9"]["span"]="gap"
        answer = packet(scan,change)
        result = review.evaluate(scan,answer,"p")
        self.assertEqual(result["checked"],17)
        self.assertEqual(result["flagged"],[9])
        self.assertIn("0.333s",result["evidence"])
        self.assertIn("right post",director.repair_direction({},review.failure(result)))
        answer["windows"][1]["frames"]["9"]["span"]="continuous"
        self.assertFalse(review.evaluate(scan,answer,"p")["flagged"])

    def test_gatepost_only_conceals_tether_before_first_reveal(self):
        scan=candidate({"tether":{"side":"right","name":"chain","taut":False,"reveal_by":6}})
        hidden=dict(tether_view="before_reveal",clasp="absent",span="missing",anchor="offscreen")
        def change(rows):
            for n,row in rows.items():
                if int(n)<6:
                    row.update(hidden)
                else:
                    row.update(tether_view="in_view",anchor="right_post")
        answer=packet(scan,change)
        result=review.evaluate(scan,answer,"p")
        self.assertEqual(result["tether_first"],6)
        self.assertFalse(result["flagged"])
        rows=answer["windows"][0]["frames"]
        rows["3"]["span"]="floating"
        rows["6"].update(hidden)
        rows["8"].update(hidden)
        self.assertEqual(review.evaluate(scan,answer,"p")["flagged"],[3,6,8])

    def test_unclear_tether_blocks_clip_without_discarding_approved_still(self):
        scan=candidate({"tether":{"side":"right","name":"chain","taut":True}})
        def change(rows):
            for row in rows.values():
                row["anchor"]="right_post"
            rows["1"].update(clasp="unclear",span="unclear",anchor="unclear")
        answer=packet(scan,change)
        result=review.evaluate(scan,answer,"p")
        self.assertEqual(result["flagged"],[1])
        checks=review.failure(result)["checks"]
        self.assertEqual(checks["physical_contact"],"uncertain")
        self.assertNotIn("opening_contact",checks)
        answer["windows"][1]["frames"]["9"]["span"]="gap"
        result=review.evaluate(scan,answer,"p")
        self.assertIn("Frame 9/",result["evidence"])
        self.assertFalse(result["opening_fault"])
        for key,value in (("clasp","absent"),("anchor","left_post"),("span","gap"),("issue","disconnected")):
            answer=packet(scan,change)
            answer["windows"][0]["frames"]["1"][key]=value
            self.assertTrue(review.evaluate(scan,answer,"p")["opening_fault"])

    def test_umbrella_appears_halfway_or_changes_hand(self):
        prop=dict(mode="hold",name="umbrella",first="left_hand",last="left_hand",holder="a",canopy=True)
        scan=candidate(dict(props={"p":prop},actors={"a":"Actor"}),16)
        def change(rows):
            for n in range(1,9):
                rows[str(n)].update(grip_p="absent",canopy_p="absent")
            rows["15"]["grip_p"]="right_hand"
        report=review.evaluate(scan,packet(scan,change),"p")
        self.assertEqual(report["flagged"],list(range(1,9))+[15])
        self.assertEqual(review.failure(report)["checks"]["opening_contact"],"fail")
        self.assertIn("left hand",report["correction"])

    def test_global_grip_continuity_even_when_hand_unspecified(self):
        prop=dict(mode="hold",name="lantern",first="hand",last="hand",holder="a")
        scan=candidate(dict(props={"lamp":prop},actors={"a":"Actor"}))
        report=review.evaluate(scan,packet(scan,lambda rows:rows["9"].update(grip_lamp="right_hand")),"p")
        self.assertEqual(report["flagged"],[9])

    def test_partial_stale_and_uncertain_reports_cannot_pass(self):
        scan=candidate({})
        answer=packet(scan)
        result=review.evaluate(scan,answer,"p")
        self.assertTrue(review.passed({"sha256":"abc","frame_review":result}))
        self.assertFalse(review.passed({"sha256":"another","frame_review":result}))
        answer["windows"][-1]["frames"]["17"]["issue"]="unclear"
        self.assertEqual(review.evaluate(scan,answer,"p")["flagged"],[17])
        for change in (lambda p:p["windows"].pop(),lambda p:p["windows"][0]["frames"].pop("5"),
                       lambda p:p.update(fingerprint="stale"),lambda p:p["windows"][1].update(evidence="pass")):
            bad=copy.deepcopy(answer)
            change(bad)
            with self.assertRaises(ValueError):
                review.evaluate(scan,bad,"p")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),"needs ffmpeg")
    def test_decode_overlap_resume_and_real_single_frame_flash(self):
        import base64,io
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"single.mp4"
            media.run(["ffmpeg","-v","error","-f","lavfi","-i","color=black:s=64x48:r=24",
                       "-vf","drawbox=c=white:t=fill:enable='eq(n,8)'","-frames:v","17",str(path)])
            video=dict(media.import_file(root,path,"video"),duration=17/24)
            scan=review.describe("ffprobe",video,{"id":"shot_001","physical":{}})
            batches=[]
            def ask(content,schema):
                labels=[part["text"] for part in content[1::2]]
                batches.append(labels)
                if len(batches)==2:
                    raise InterruptedError("forced restart")
                frames={}
                for label,part in zip(labels,content[2::2]):
                    if label.startswith("Context"):
                        continue
                    payload=part["image_url"]["url"].split(",")[1]
                    with Image.open(io.BytesIO(base64.b64decode(payload))) as im:
                        flash=im.getpixel((10,10))[0]>180
                    frames[label.split()[-1]]={"issue":"lighting" if flash else "ok"}
                self.assertEqual(list(frames),schema["properties"]["frames"]["required"])
                return dict(frames=frames,evidence="Visible frame levels",correction="Keep light stable")
            with self.assertRaises(InterruptedError):
                review.run(scan,"ffmpeg",root,"p",ask,lambda _:None)
            progress=[]
            result=review.run(scan,"ffmpeg",root,"p",ask,progress.append)
            self.assertEqual(review.evaluate(scan,result,"p")["flagged"],[9])
            self.assertEqual(progress,[0,8,16,17])
            self.assertEqual(batches[1],batches[2])
            self.assertEqual(batches[-1],["Context only: frame 16","Frame 17"])
            self.assertEqual(len(batches),4)

    def test_existing_approvals_are_repaired_without_removing_unrelated_shots(self):
        state={"shots":[dict(id=k,relation="continue" if k=="b" else "new_scene") for k in "abc"],
               "takes":{k:dict(video_pass=True,video={"sha256":k},audio=k) for k in "abc"},
               "reviews":[dict(id=k,stage="video",attempt=1,sha256=k) for k in "abc"]}
        report=review.evaluate(candidate({}),packet(candidate({}),lambda rows:rows["12"].update(issue="appeared")),"p")
        director.withdraw_frame_failure(state,0,report)
        for k in "ab":
            self.assertFalse(state["takes"][k].get("video_pass"))
            self.assertEqual(state["takes"][k]["audio"],k)
        self.assertTrue(state["takes"]["c"]["video_pass"])
        self.assertEqual(state["reviews"][0]["frame_review"]["flagged"],[12])
