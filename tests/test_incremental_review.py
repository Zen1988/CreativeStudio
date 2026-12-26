import unittest
from unittest.mock import Mock
from types import SimpleNamespace
from pathlib import Path
import tempfile
import shutil
from studio import evidence_review as er, tail_repair as tr, local_repair as lr, media, overlap


class Reviewer:
    def __init__(self,reply):
        self.reply=reply
        self.calls=[]

    def survey_opening(self,*args):
        self.calls.append(args)
        return self.reply


class EvidenceTests(unittest.TestCase):
    def test_gaze_target_and_pupil_alignment_are_independent(self):
        first=dict(identity="same",contour="Oval chin.",alignment="misaligned",gaze="motivated",
                   target_evidence="Both pupils look left toward the path.")
        def check(second):
            return er.face(Reviewer(second),{},{},"a","Ana","pass",first,dict.fromkeys(first,{}),[],
                           dict(image_prompt="Look left."))
        self.assertEqual(check(first)["alignment"],"unclear")
        self.assertEqual(check(dict(first,alignment="coherent"))["alignment"],"coherent")
        divergent=dict(first,target_evidence="The pupils diverge sharply despite facing the path.")
        self.assertEqual(check(divergent)["alignment"],"misaligned")
        hidden=dict(first,target_evidence="Only one visible eye. The other eye is hidden.")
        self.assertEqual(check(hidden)["alignment"],"unclear")
        coherent=dict(first,target_evidence="The left eye and right eye point in the same direction, no divergence.")
        self.assertEqual(check(coherent)["alignment"],"unclear")

    def test_perspective_alone_cannot_request_a_face_replacement(self):
        first=dict(identity="different",geometry="distorted",contour="Broad jaw.",gaze="motivated",
                   target_evidence="Looks down to cup.",eyes="Spacing looks compressed due to the perspective shift.")
        result=er.face(Reviewer(first),{},{},"a","Ana","pass",first,dict.fromkeys(first,{}),[],
                       dict(image_prompt="Ana"))
        self.assertEqual((result["identity"],result["geometry"]),("unclear","unclear"))

    def test_recheck_is_blind_and_preserves_evidence(self):
        first=dict(contour="No conflicting landmarks found.",identity="different",gaze="wrong_target",
                   target_evidence="Directed at the cup, matching the script.",position="2")
        second=dict(first,identity="same",gaze="motivated")
        engine=Reviewer(second)
        result={}
        def ask():
            return er.face(engine,{},result,"a","Ana","pass",first,dict.fromkeys(first,{}),[],
                           dict(image_prompt="Ana looks at the cup."))
        self.assertEqual(ask(),second)
        self.assertNotIn(first["contour"],engine.calls[0][1])
        self.assertEqual(result["evidence_rechecks"][0]["first"],first)
        engine.reply=first
        obs=ask()
        self.assertEqual(obs["identity"],"unclear")
        self.assertEqual(obs["gaze"],"unclear")
        engine.reply=dict(second,position="3")
        self.assertEqual(ask()["position"],"unclear")

    def test_recheck_does_not_hide_real_mismatch(self):
        first=dict(contour="No conflicting landmarks.",identity="different",gaze="motivated",target_evidence="Looks down.")
        second=dict(first,contour="Narrow jaw and wider eye spacing even after allowing for rotation.")
        obs=er.face(Reviewer(second),{},{},"a","Ana","pass",first,dict.fromkeys(first,{}),[],dict(image_prompt="Ana"))
        self.assertEqual(obs["identity"],"different")

    def test_group_changes_only_disputed_findings(self):
        engine=Reviewer(dict(face_match=dict(detail="The nose and jaw match.",decision="pass")))
        values=dict(face_match="fail",framing="fail")
        details=dict(face_match="No conflicting landmarks found.",framing="Floor cropped.")
        log=er.group(engine,{},[],{},values,details,"",list(values))
        self.assertEqual(len(log),1)
        self.assertEqual(values,dict(face_match="pass",framing="fail"))
        self.assertTrue(er.conflict("pass","The fingers are fused fingers."))
        self.assertFalse(er.conflict("pass","No extra fingers."))

    def test_handoff_is_resurveyed(self):
        first=dict(possession="shared",receiver_fingers="visible_gap")
        second=dict(first,receiver_fingers="touching")
        self.assertEqual(er.hands(Reviewer(second),{},{},first,first,{}),second)

    def test_multi_region_order_and_structural_stop(self):
        outcome=dict(face_slots=dict(a=1,b=2),checks=dict(identity="pass",cast="pass",framing="pass",
            face_match="pass",opening_eyes_1="fail",opening_gaze_b="fail",opening_grip="fail",wardrobe="fail"))
        self.assertEqual([i[:2] for i in lr.scope(outcome)],[("eyes","a"),("eyes","b"),("hand",None),("clothing",None)])
        outcome["checks"].update(opening_face_b="fail",face_match="fail")
        self.assertEqual([i[:2] for i in lr.scope(outcome)],[("face","b")])
        outcome["checks"]["framing"]="fail"
        self.assertFalse(list(lr.scope(outcome)))

    def test_regression_restores_previous_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            old=media.save_bytes(root,b"earlier",".png","image.png")
            plan=dict(before=dict(framing="pass",opening_eyes_1="fail"),source=old["sha256"],failed={"opening_eyes_1":"fail"})
            image=dict(sha256="new",local_repair=plan,repair_history=[plan])
            self.assertTrue(lr.reconcile(root,image,dict(checks=dict(framing="pass",opening_eyes_1="pass")))["patch_checked"])
            bad=lr.reconcile(root,image,dict(checks=dict(framing="fail",opening_eyes_1="pass")))
            self.assertEqual(bad["sha256"],old["sha256"])
            self.assertTrue(bad["repair_attempted"])


class TailTests(unittest.TestCase):
    def setUp(self):
        self.scan=dict(sha256="abc",frames=48,checked=48,flagged=[21,22,27],issues={"anatomy":21})
        self.video=dict(sha256="abc",frame_review=self.scan,video_model="LTX 2.5",audio_snapshot={"sha256":"wav"},graph_path="graph")
        self.verdict=dict(decision="repair",checks={"frame_continuity":"fail"})

    def test_suffix_requires_reviewed_prefix(self):
        self.assertEqual(tr.propose(self.video,self.verdict)["start"],21)
        for fields in [dict(flagged=[1]),dict(checked=20),dict(sha256="wrong"),dict(issues={"unclear":21}),
                       dict(opening_fault=True),dict(confirm={"anatomy":21}),dict(issues={"anatomy":8},flagged=[8])]:
            self.assertIsNone(tr.propose(dict(self.video,frame_review=dict(self.scan,**fields)),self.verdict))
        self.assertEqual(tr.propose(dict(self.video,tail_repairs=[dict(start=21)]),self.verdict)["start"],21)
        self.assertIsNone(tr.propose(dict(self.video,tail_repairs=[dict(start=21)]*3),self.verdict))
        self.assertIsNone(tr.propose(dict(self.video,tail_repairs=[dict(start=25)]),self.verdict))
        self.assertIsNone(tr.propose(dict(self.video,video_model="other"),self.verdict))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),"ffmpeg required")
    def test_twenty_frame_prefix_survives_new_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            engine=SimpleNamespace(ffmpeg="ffmpeg",ffprobe="ffprobe")
            root=Path(folder)
            original,tail,joined=[root/(n+".mp4") for n in ("old","tail","joined")]
            for path,src in [(original,"testsrc2=size=160x90:rate=24"),(tail,"color=blue:size=160x90:rate=24")]:
                media.run(["ffmpeg","-v","error","-f","lavfi","-i",src,"-f","lavfi","-i","anullsrc=r=24000:cl=mono",
                           "-t","2","-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac",str(path)])
            tr.join(engine,original,tail,joined,20,48)
            a,b=tr.checksums(engine,original,48),tr.checksums(engine,joined,48)
            self.assertEqual(a[:20],b[:20])
            self.assertNotEqual(a[20],b[20])
            self.assertEqual(b[20:],tr.checksums(engine,tail,28))
            self.assertIn("audio",[s["codec_type"] for s in media.probe(str(joined),"ffprobe")["streams"]])
