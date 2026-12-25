"""Tests for self-aware Director prompt diagnosis, prompt enrichment, and frame-exact shot splitting."""
import copy
import json
import tempfile
import unittest
from unittest.mock import Mock

from pathlib import Path
from PIL import Image

from studio import director, media, plan_doctor
from studio.service import Studio
from studio.store import Store
from tests.test_studio_director import FilmEngine
from tests.test_studio_production import STORY, extracted


def make_project(studio):
    pid = studio.store.create("Test", STORY, "silent")["id"]
    path = studio.store.root / "view.png"
    Image.new("RGB", (32, 24), "blue").save(path)
    ref = media.import_file(studio.project_root(pid), str(path), "image")
    assets = {}
    for item in extracted()["assets"]:
        asset = {**item, "images": [ref], "version": 1}
        assets[item["id"]] = {**asset, "approved": asset}
    studio.store.update(pid, 1, lambda p: p.update(assets=assets))
    return pid


class RefiningDirectorEngine(FilmEngine):
    refines_failed_plans = True
    auto_recovery = True

    def __init__(self, root, fail_mode="none"):
        super().__init__(root)
        self.fail_mode = fail_mode
        self.refine_calls = []
        self.split_calls = []
        self.image_prompts = []

    def image(self, job, instruction, references, seed=42):
        self.image_prompts.append(instruction)
        return super().image(job, instruction, references, seed)

    def text(self, job, instruction):
        if instruction.startswith("TASK: refine_bad_shot_plan"):
            data = json.JSONDecoder().raw_decode(instruction.split("SOURCE DATA:\n", 1)[1])[0]
            self.refine_calls.append(data)
            return {"text": json.dumps({
                "diagnosis": "Original prompt lacked camera angle, exact hand contact and uncluttered lighting.",
                "image_prompt": (
                    "Medium 50mm eye-level shot in the dim lighthouse room. Lin stands on screen left facing right, "
                    "red coat dry and crisp, right hand resting cleanly on the brass lantern handle with five natural fingers, "
                    "warm amber key light from the lantern separating her silhouette from the cool slate stone wall."
                ),
                "motion_prompt": (
                    "Lin steadily lifts the brass lantern with her right hand and turns her gaze toward the doorway, "
                    "camera locked on a tripod, holding the lit doorway steady through the final frames."
                ),
                "scene_plan": {
                    "story": "1. Lin grips the brass lantern handle cleanly. 2. She raises the lamp and looks toward the doorway.",
                    "beat": "Focused alertness",
                    "camera": "Locked 50mm medium eye-level shot; Lin screen-left facing right.",
                    "look": "Warm amber lantern key light balancing cool slate ambient shadows.",
                    "atmosphere": "Damp stone lighthouse walls with faint mist outside the doorway.",
                    "continuity": "Right hand holds brass lantern handle; gaze settles on doorway for the next cut.",
                },
            })}
        if instruction.startswith("TASK: split_overloaded_shot"):
            data = json.JSONDecoder().raw_decode(instruction.split("SOURCE DATA:\n", 1)[1])[0]
            self.split_calls.append(data)
            return {"text": json.dumps({
                "diagnosis": "Single shot packed walking, pickup, turn and gaze shift; splitting into two focused beats.",
                "ratio": 0.5,
                "second_relation": "cut",
                "part_a": {
                    "image_prompt": "Wide 35mm eye-level shot of Lin entering the stone lighthouse room from screen left toward the table.",
                    "motion_prompt": "Lin takes two calm steps toward the wooden table beside the brass lantern, camera tracking smoothly.",
                    "scene_plan": {
                        "story": "1. Lin steps into the lighthouse room. 2. She approaches the wooden table smoothly.",
                        "beat": "Quiet arrival",
                        "camera": "Wide 35mm eye-level shot tracking smoothly left to right.",
                        "look": "Soft cool rainlight through window with warm brass table accent.",
                        "atmosphere": "Wet stone floor reflecting dim overcast daylight.",
                        "continuity": "Stands beside wooden table facing screen right.",
                    },
                },
                "part_b": {
                    "image_prompt": "Medium close-up 50mm shot on Lin at the table, right hand reaching for the brass lantern.",
                    "motion_prompt": "Lin lifts the brass lantern cleanly with her right hand and turns her gaze toward the misty doorway, camera locked.",
                    "scene_plan": {
                        "story": "1. Lin grips and lifts the brass lantern cleanly. 2. She turns her gaze toward the misty doorway.",
                        "beat": "Sudden discovery",
                        "camera": "Locked 50mm medium close-up favoring her right hand and face.",
                        "look": "Warm golden lantern light illuminating face and stone wall.",
                        "atmosphere": "Fine dust motes in warm lamp glow against dark stone.",
                        "continuity": "Holds lantern in right hand; eyes remain fixed on doorway.",
                    },
                },
            })}
        return super().text(job, instruction)

    def director_review(self, job, prompt, images):
        checks = dict.fromkeys(job["checks"], "pass")
        findings = dict.fromkeys(job["findings"], "Visible landmarks confirmed.")
        obs = {"events": "Clean action completed.", "last_gaze": "elsewhere", "last_focus": "person",
               "end_detail": "Lin holding lantern cleanly.", "face_evidence": "Natural eyes", "face_motion": "natural"}
        is_video = "action_completion" in checks
        spec = json.loads(prompt.split("\nDirection: ", 1)[1].split("\nWrite brief", 1)[0])
        img_prompt = spec.get("image_prompt", "")
        if self.fail_mode == "enrich_image" and not is_video and "five natural fingers" not in img_prompt:
            checks["framing"] = "fail"
            checks["hand_and_limb_integrity"] = "fail"
            return {"checks": checks, "findings": findings, "evidence": "Vague prompt caused bad framing and 6 fingers.",
                    "correction": "Clarify framing and five-finger grip."}
        if self.fail_mode == "split_video" and is_video and "two calm steps" not in spec.get("motion_prompt", "") and "lifts the brass lantern cleanly" not in spec.get("motion_prompt", ""):
            checks["action_completion"] = "fail"
            checks["physical_logic"] = "fail"
            return {"checks": checks, "findings": findings, "evidence": "Too many sequential gestures did not finish in time.",
                    "correction": "Complete all gestures earlier.", "observation": obs}
        return super().director_review(job, prompt, images)


class PlanDoctorTests(unittest.TestCase):
    def test_plan_repairs_ground_door_contact_in_script_and_reference(self):
        shot = dict(image_prompt="右手、黑袖、铜环", motion_prompt="右掌向内压，门只开一掌宽。")
        cues = " ".join(plan_doctor._contact_rules(shot, "A circular bronze ring knocker"))
        self.assertIn("mounted on the wood", cues)
        self.assertIn("away from the person", cues)
        self.assertEqual(plan_doctor._contact_rules(dict(image_prompt="gold ring",motion_prompt="hand opens"),""),[])
        part = dict(image_prompt="Hand with a black sleeve and a copper ring grips the wooden door.",
                    motion_prompt="Hand presses inward.", scene_plan=dict(camera="POV close-up, fixed angle"))
        second = copy.deepcopy(part)
        self.assertEqual(plan_doctor._ground_split(shot, "bronze ring knocker", part, second, "cut"), "continue")
        self.assertNotIn("sleeve and a copper ring", second["image_prompt"])
        self.assertIn("knocker", second["image_prompt"])
        self.assertEqual(plan_doctor._ground_split(dict(shot,motion_prompt="cut to close-up"), "", part, second, "cut"), "cut")

    def test_nested_prompts_keep_limits_out_of_native_sampler(self):
        engine = Mock()
        field = {"type":"string", "minLength":20, "maxLength":1600}
        part = {"type":"object", "required":["motion_prompt"], "properties":{"motion_prompt":field}}
        schema = {"type":"object", "properties":{"part_a":part, "part_b":part}}
        result = {k:{"motion_prompt":"a"*1600} for k in schema["properties"]}
        engine.text.return_value = {"text":json.dumps(result)}
        self.assertEqual(plan_doctor._planning_reply(engine, {}, "SOURCE DATA:\n{}", schema), result)
        native = engine.text.call_args.args[0]["json_schema"]
        self.assertNotIn("maxLength", json.dumps(native))
        self.assertEqual(native["properties"]["part_a"]["required"], ["motion_prompt"])
        self.assertEqual(field["maxLength"], 1600)
        result["part_b"]["motion_prompt"] += "a"
        engine.text.return_value = {"text":json.dumps(result)}
        with self.assertRaisesRegex(ValueError, "part_b.motion_prompt"):
            plan_doctor._planning_reply(engine, {}, "SOURCE DATA:\n{}", schema)

    def test_diagnose_shot_flags_vague_overloaded_and_contradictory_prompts(self):
        vague = {"id": "s1", "duration": 4.0, "image_prompt": "Lin in room", "motion_prompt": "She moves"}
        res = plan_doctor.diagnose_shot(vague)
        self.assertTrue(res["underspecified"])
        self.assertFalse(res["overloaded"])

        overloaded = {
            "id": "s2",
            "duration": 6.0,
            "image_prompt": "Wide 35mm eye-level shot of Lin standing left in cool blue light inside the stone lighthouse room.",
            "motion_prompt": "Lin runs to the door, then opens the heavy latch, then picks up the brass lantern, then turns around and lowers her gaze to the wet footprints.",
            "scene_plan": {"camera": "Wide 35mm", "look": "Cool blue light", "atmosphere": "Mist"},
        }
        res2 = plan_doctor.diagnose_shot(overloaded)
        self.assertTrue(res2["overloaded"])

        contradictory = {
            "id": "s3",
            "duration": 4.0,
            "image_prompt": "Static locked camera medium 50mm view of Lin in warm amber key light on screen left.",
            "motion_prompt": "Camera locked-off while smoothly dollying forward around Lin as she raises the brass key.",
            "scene_plan": {"camera": "50mm", "look": "Warm light", "atmosphere": "Mist"},
        }
        res3 = plan_doctor.diagnose_shot(contradictory)
        self.assertTrue(res3["contradictory"])

    def test_proactive_preflight_enriches_vague_shot_before_first_render(self):
        with tempfile.TemporaryDirectory() as root:
            engine = RefiningDirectorEngine(root, fail_mode="none")
            studio = Studio(Store(root), engine)
            pid = make_project(studio)
            # Inject a deliberately vague 1-shot plan.
            p = studio.store.get(pid)
            state_map = {"location_id": "tower", "cast": ["lin"], "outfits": {"lin": "red coat"},
                         "positions": {"lin": "inside"}, "held_props": {}, "mechanisms": {}}
            vague_shot = {
                "id": "shot_001", "relation": "new_scene", "duration": 4.0, "asset_ids": ["tower", "lin"],
                "image_prompt": "Lin stands.", "motion_prompt": "Lin moves.", "dialogue": [],
                "incoming": copy.deepcopy(state_map), "outgoing": copy.deepcopy(state_map),
            }
            studio.store.update(pid, p["revision"], lambda doc: doc.update(
                shots=studio.initialize_shots([vague_shot]),
                storyline=[{"id": "shot_001", "summary": "Lin moves.", "location_id": "tower", "cast": ["lin"],
                            "asset_ids": ["tower", "lin"], "relation": "new_scene", "start": 0.0, "duration": 4.0, "approved": True}],
                storyline_approved=True, plan_approved=True,
            ))
            job = studio.command(pid, {"revision": studio.store.get(pid)["revision"], "action": "direct"})["job"]
            for _ in range(40):
                studio.tick()
                status = studio.store.job(job["id"])["status"]
                if status != "running":
                    break
            res = studio.store.job(job["id"])
            self.assertEqual(res["status"], "completed", res["error"])
            self.assertEqual(len(engine.refine_calls), 1)
            adaptations = res["result"]["plan_adaptations"]
            self.assertEqual(len(adaptations), 1)
            self.assertEqual(adaptations[0]["kind"], "enrich")
            # The very first image render received the enriched prompt!
            self.assertIn("five natural fingers", engine.image_prompts[0])

    def test_reactive_enrichment_rewrites_prompt_after_two_image_rejections_and_passes(self):
        with tempfile.TemporaryDirectory() as root:
            engine = RefiningDirectorEngine(root, fail_mode="enrich_image")
            studio = Studio(Store(root), engine)
            pid = make_project(studio)
            p = studio.store.get(pid)
            state_map = {"location_id": "tower", "cast": ["lin"], "outfits": {"lin": "red coat"},
                         "positions": {"lin": "inside"}, "held_props": {}, "mechanisms": {}}
            # Rich enough to skip pre-render audit, but our mock reviewer rejects it until enriched.
            shot = {
                "id": "shot_001", "relation": "new_scene", "duration": 4.0, "asset_ids": ["tower", "lin"],
                "image_prompt": "Medium 50mm eye-level shot of Lin standing left in the dim stone lighthouse under warm key light.",
                "motion_prompt": "Lin gently raises her lantern toward the open doorway while holding steady posture.",
                "scene_plan": {"story": "Lin lifts lantern.", "beat": "Alert", "camera": "50mm medium", "look": "Warm key", "atmosphere": "Mist", "continuity": "Holds lantern"},
                "dialogue": [], "incoming": copy.deepcopy(state_map), "outgoing": copy.deepcopy(state_map),
            }
            studio.store.update(pid, p["revision"], lambda doc: doc.update(
                shots=studio.initialize_shots([shot]),
                storyline=[{"id": "shot_001", "summary": "Lin lifts lantern.", "location_id": "tower", "cast": ["lin"],
                            "asset_ids": ["tower", "lin"], "relation": "new_scene", "start": 0.0, "duration": 4.0, "approved": True,
                            "scene_plan": copy.deepcopy(shot["scene_plan"])}],
                storyline_approved=True, plan_approved=True,
            ))
            job = studio.command(pid, {"revision": studio.store.get(pid)["revision"], "action": "direct"})["job"]
            for _ in range(50):
                studio.tick()
                if studio.store.job(job["id"])["status"] != "running":
                    break
            res = studio.store.job(job["id"])
            self.assertEqual(res["status"], "completed", res["error"])
            self.assertIn("film", res["result"])
            self.assertEqual(len(engine.refine_calls), 1)
            self.assertEqual(res["result"]["plan_adaptations"][0]["kind"], "enrich")
            self.assertIn("hand_and_limb_integrity", res["result"]["plan_adaptations"][0]["failed_checks"])

    def test_reactive_split_divides_overloaded_video_shot_with_exact_duration_and_passes(self):
        with tempfile.TemporaryDirectory() as root:
            engine = RefiningDirectorEngine(root, fail_mode="split_video")
            studio = Studio(Store(root), engine)
            pid = make_project(studio)
            p = studio.store.get(pid)
            state_map = {"location_id": "tower", "cast": ["lin"], "outfits": {"lin": "red coat"},
                         "positions": {"lin": "inside"}, "held_props": {}, "mechanisms": {}}
            shot = {
                "id": "shot_001", "relation": "new_scene", "duration": 6.0, "asset_ids": ["tower", "lin"],
                "image_prompt": "Wide 35mm eye-level view of Lin standing on screen left in cool rainlight inside the stone lighthouse room.",
                "motion_prompt": "Lin walks across the stone floor toward the wooden table and picks up the brass lantern.",
                "scene_plan": {"story": "Lin walks and picks up lantern.", "beat": "Tension", "camera": "35mm wide", "look": "Cool rainlight", "atmosphere": "Wet stone", "continuity": "Holds lantern"},
                "dialogue": [], "incoming": copy.deepcopy(state_map), "outgoing": copy.deepcopy(state_map),
            }
            studio.store.update(pid, p["revision"], lambda doc: doc.update(
                shots=studio.initialize_shots([shot]),
                storyline=[{"id": "shot_001", "summary": "Lin walks and picks up lantern.", "location_id": "tower", "cast": ["lin"],
                            "asset_ids": ["tower", "lin"], "relation": "new_scene", "start": 0.0, "duration": 6.0, "approved": True,
                            "scene_plan": copy.deepcopy(shot["scene_plan"])}],
                storyline_approved=True, plan_approved=True,
            ))
            job = studio.command(pid, {"revision": studio.store.get(pid)["revision"], "action": "direct"})["job"]
            for _ in range(80):
                studio.tick()
                if studio.store.job(job["id"])["status"] != "running":
                    break
            res = studio.store.job(job["id"])
            self.assertEqual(res["status"], "completed", res["error"])
            self.assertIn("film", res["result"])
            # Director diagnosed repeated video rejections and split Scene 1 -> Scene 1 + Scene 1 Extension 1!
            self.assertEqual(len(engine.split_calls), 1)
            adaptations = res["result"]["plan_adaptations"]
            self.assertEqual(adaptations[0]["kind"], "split")
            self.assertEqual(adaptations[0]["new_ids"], ["shot_001", "shot_001_ext1"])
            self.assertEqual(adaptations[0]["new_labels"], ["Scene 1", "Scene 1 Extension 1"])
            # Total film duration stays frame-exact at 6.0 seconds!
            timeline = res["result"]["timeline"]
            self.assertEqual([t["id"] for t in timeline], ["shot_001", "shot_001_ext1"])
            self.assertEqual([t["scene_label"] for t in timeline], ["Scene 1", "Scene 1 Extension 1"])
            self.assertAlmostEqual(sum(t["duration"] for t in timeline), 6.0, places=6)
            # Screening also exposes plan_adaptations and scene labels for the UI.
            screening = director.screening(engine.directory(job), studio.store.job(job["id"]))
            self.assertEqual(len(screening["plan_adaptations"]), 1)
            self.assertEqual(screening["plans"]["shot_001"]["scene_label"], "Scene 1")
            self.assertEqual(screening["plans"]["shot_001_ext1"]["scene_label"], "Scene 1 Extension 1")

    def test_multi_extension_split_keeps_original_scene_number_without_shifting_scene_2(self):
        with tempfile.TemporaryDirectory() as root:
            engine = RefiningDirectorEngine(root, fail_mode="none")
            studio = Studio(Store(root), engine)
            pid = make_project(studio)
            project = studio.store.get(pid)
            state_map = {"location_id": "tower", "cast": ["lin"], "outfits": {"lin": "red coat"},
                         "positions": {"lin": "inside"}, "held_props": {}, "mechanisms": {}}
            shot1 = {
                "id": "shot_001", "relation": "new_scene", "duration": 8.0, "asset_ids": ["tower", "lin"],
                "image_prompt": "Wide 35mm view of Lin entering the lighthouse under storm light.",
                "motion_prompt": "Lin enters, crosses the stone floor, climbs the stair, and lifts the lantern.",
                "dialogue": [], "incoming": copy.deepcopy(state_map), "outgoing": copy.deepcopy(state_map),
                "scene_number": "1", "extension_index": 0, "scene_label": "Scene 1",
            }
            shot2 = {
                "id": "shot_002", "relation": "cut", "duration": 4.0, "asset_ids": ["tower", "lin"],
                "image_prompt": "Close-up 85mm view of the lighthouse beacon.",
                "motion_prompt": "The brass beacon rotates slowly through rain.",
                "dialogue": [], "incoming": copy.deepcopy(state_map), "outgoing": copy.deepcopy(state_map),
                "scene_number": "2", "extension_index": 0, "scene_label": "Scene 2",
            }
            state = {
                "shots": [shot1, shot2],
                "rows": [
                    {"id": "shot_001", "start": 0.0, "duration": 8.0, "relation": "new_scene", "summary": "Scene 1",
                     "scene_number": "1", "extension_index": 0, "scene_label": "Scene 1",
                     "scene_bible": {"number": "1", "name": "Tower Entry", "part": 1, "parts": 1, "has_picture": True}},
                    {"id": "shot_002", "start": 8.0, "duration": 4.0, "relation": "cut", "summary": "Scene 2",
                     "scene_number": "2", "extension_index": 0, "scene_label": "Scene 2",
                     "scene_bible": {"number": "2", "name": "Beacon", "part": 1, "parts": 1, "has_picture": True}},
                ],
                "takes": {}, "reviews": [], "plan_adaptations": [], "batch": [],
            }
            diag = {"action": "split", "reason": "Overloaded scene", "bad_checks": ["action_completion"], "evidences": []}
            job = {"id": "00000000-0000-0000-0000-000000000001", "project_id": pid}

            # 1st split: Scene 1 -> Scene 1 + Scene 1 Extension 1
            state["observations"] = {"scene_1":"A fixed brass handle"}
            state["production_bible"] = {"sets":{"tower":{}}, "discoveries":{},
                "routes":{"shot_001":{"location":"tower"}, "shot_002":{"location":"tower"}}}
            rec1 = plan_doctor.split_shot(engine, job, project, state, 0, diag)
            self.assertEqual(engine.split_calls[0]["scene_reference"], "A fixed brass handle")
            self.assertEqual(list(state["production_bible"]["routes"]), ["shot_002"])
            self.assertEqual(rec1["new_ids"], ["shot_001", "shot_001_ext1"])
            self.assertEqual(rec1["new_labels"], ["Scene 1", "Scene 1 Extension 1"])
            self.assertEqual([s["scene_label"] for s in state["shots"]], ["Scene 1", "Scene 1 Extension 1", "Scene 2"])

            # 2nd split on Scene 1 Extension 1 -> Scene 1 + Scene 1 Extension 1 + Scene 1 Extension 2, Scene 2 untouched!
            rec2 = plan_doctor.split_shot(engine, {**job, "id": "00000000-0000-0000-0000-000000000002"}, project, state, 1, diag)
            self.assertEqual(rec2["new_ids"], ["shot_001_ext1", "shot_001_ext2"])
            self.assertEqual(rec2["new_labels"], ["Scene 1 Extension 1", "Scene 1 Extension 2"])
            self.assertEqual([s["scene_label"] for s in state["shots"]], ["Scene 1", "Scene 1 Extension 1", "Scene 1 Extension 2", "Scene 2"])
            # Scene 1 parts stay frame-exact at 8.0s and Bible picture stays only on base Scene 1.
            self.assertAlmostEqual(sum(s["duration"] for s in state["shots"][:3]), 8.0, places=6)
            self.assertEqual([r["scene_bible"]["part"] for r in state["rows"][:3]], [1, 2, 3])
            self.assertEqual([r["scene_bible"]["parts"] for r in state["rows"][:3]], [3, 3, 3])
            self.assertEqual([r["scene_bible"]["has_picture"] for r in state["rows"][:3]], [True, False, False])
            # Scene 2 never shifted!
            self.assertEqual(state["rows"][3]["scene_bible"]["number"], "2")
            self.assertEqual(state["rows"][3]["scene_bible"]["parts"], 1)

    def test_can_split_guards_short_dialogue_and_extension_cap(self):
        base = {
            "id": "shot_001", "duration": 5.0, "relation": "new_scene", "dialogue": [],
            "image_prompt": "Medium 50mm shot of Lin standing by the doorway.",
            "motion_prompt": "Lin walks forward and lifts the brass lantern.",
        }
        self.assertTrue(plan_doctor.can_split({"shots": [base]}, 0, {}))
        self.assertFalse(plan_doctor.can_split({"shots": [{**base, "duration": 2.5}]}, 0, {}))
        # Up to MAX_SCENE_EXTENSIONS (3) extensions allowed (4 total clips per original scene); 5th clip is blocked.
        maxed_group = [
            {**base, "id": "shot_001", "scene_number": "1", "extension_index": 0},
            {**base, "id": "shot_001_ext1", "scene_number": "1", "extension_index": 1},
            {**base, "id": "shot_001_ext2", "scene_number": "1", "extension_index": 2},
            {**base, "id": "shot_001_ext3", "scene_number": "1", "extension_index": 3},
        ]
        self.assertFalse(plan_doctor.can_split({"shots": maxed_group}, 0, {}))
        self.assertTrue(plan_doctor.can_split({"shots": maxed_group[:3]}, 1, {}))
        self.assertFalse(plan_doctor.can_split({"shots": [{**base, "dialogue": [{"speaker": "lin", "line": "Wait."}]}]}, 0, {}))
        self.assertFalse(plan_doctor.can_split(
            {"shots": [{**base, "image_prompt": "pure black screen", "motion_prompt": "hold on pure black screen"}]},
            0, {},
        ))


if __name__ == "__main__":
    unittest.main()
