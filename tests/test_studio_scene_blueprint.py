"""Tests for expanded Bible format, AI Bible Expander, Freebeat-style Scene Blueprints, atomic splitting, and multi-chapter continuity."""
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from studio import bible, bible_expander, director, planning_context, scene_blueprint, shot_conditioning, storyline
from studio.planning_context import PlanningOverflow
from studio.service import Studio
from studio.store import Store
from tests.test_studio_director import FilmEngine


def _png(color=(40, 80, 120)):
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color).save(buf, "PNG")
    return buf.getvalue()


def _make_docx(paragraphs):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        parts, links = [], []
        img_idx = 0
        for value in paragraphs:
            if isinstance(value, bytes):
                img_idx += 1
                links.append(f'<Relationship Id="r{img_idx}" Type="type/image" Target="media/{img_idx}.png"/>')
                archive.writestr(f"word/media/{img_idx}.png", value)
                item = f'<a:blip r:embed="r{img_idx}"/>'
            else:
                escaped = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                item = f"<w:t>{escaped}</w:t>"
            parts.append("<w:p><w:r>" + item + "</w:r></w:p>")
        archive.writestr("word/_rels/document.xml.rels", "<Relationships>" + "".join(links) + "</Relationships>")
        archive.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:a="drawing">' + "".join(parts) + "</w:document>",
        )
    return stream.getvalue()


JOURNEY_SCRIPT = """
[Chapter 1: Nine Heavens Terrace]
INT. NINE HEAVENS MARBLE TERRACE - DAWN
High above the churning cloud sea on the Nine Heavens marble terrace, Sun Wukong stands in stone silence, resting his weight against the dark iron Ruyi Jingu Bang staff.
He cradles a single ripe mountain peach in his tarnished gold gauntlet, gazing across the distant mountain peaks.
A cold wind sweeps creeping mist over the polished white jade flagstones.

[Chapter 2: Mountain Road]
EXT. WESTERN MOUNTAIN PASS - MORNING
Sun Wukong leaps down onto the mossy stone road, staff over his shoulder.
Tang Sanzang waits beside the White Dragon Horse beneath gnarled pine trees, holding his khakkhara monk staff.
Sun Wukong bows and hands the ripe peach to Tang Sanzang before scanning the misty canyon ahead.
""".strip()


class BlueprintEngine(FilmEngine):
    supports_storyline = True

    def __init__(self, root):
        super().__init__(root)
        self.review_specs = []
        self.expand_calls = []

    def text(self, job, instruction):
        self.text_calls.append((job["id"], instruction))
        if instruction.startswith("TASK: expand_bible"):
            data = json.JSONDecoder().raw_decode(instruction.split("SOURCE DATA:\n", 1)[1])[0]
            self.expand_calls.append(data)
            text = data["source_text"]
            assets = []
            if "Sun Wukong" in text:
                assets.append({
                    "name": "Sun Wukong",
                    "kind": "character",
                    "description": "Armored monkey warrior standing on the terrace with his iron staff.",
                    "design_spec": {
                        "species": "monkey warrior",
                        "body": "agile athletic build",
                        "hair": "amber-brown fur, golden headband",
                        "outfit": "tarnished gold armor over crimson silk tunic",
                    },
                    "suggestions": "Weathered phoenix-feather trim on shoulder guards.",
                    "evidence": ["Sun Wukong"],
                })
            if "Tang Sanzang" in text:
                assets.append({
                    "name": "Tang Sanzang",
                    "kind": "character",
                    "description": "Calm Buddhist monk in travelling robes holding a khakkhara staff.",
                    "design_spec": {
                        "species": "human",
                        "body": "slender adult build",
                        "hair": "shaved head",
                        "outfit": "crimson-and-gold kasaya over ivory monk robe",
                    },
                    "suggestions": "Worn travel sandals.",
                    "evidence": ["Tang Sanzang"],
                })
            if "Nine Heavens marble terrace" in text:
                assets.append({
                    "name": "Nine Heavens Terrace",
                    "kind": "location",
                    "description": "High marble terrace above a churning cloud sea.",
                    "design_spec": {
                        "layout": "wide jade-paved terrace bordered by carved balustrades",
                        "materials": "polished white jade flagstones and weathered marble",
                        "lighting": "pale directional dawn sunlight",
                    },
                    "suggestions": "Bronze incense braziers at terrace corners.",
                    "evidence": ["Nine Heavens marble terrace"],
                })
            if "WESTERN MOUNTAIN PASS" in text:
                assets.append({
                    "name": "Western Mountain Pass",
                    "kind": "location",
                    "description": "Mossy stone mountain road lined with gnarled pines.",
                    "design_spec": {
                        "layout": "winding stone road entering a misty canyon",
                        "materials": "wet granite pavers and ancient pine bark",
                        "lighting": "cool diffused morning light",
                    },
                    "suggestions": "Low stone milestone near the bend.",
                    "evidence": ["WESTERN MOUNTAIN PASS"],
                })
            return {"text": json.dumps({
                "assets": assets,
                "style": "35mm anamorphic wuxia realism with subtle golden dawn highlights and slate shadows",
                "continuity_rules": [
                    "Sun Wukong always wears tarnished gold armor over crimson silk and carries the dark iron Ruyi Jingu Bang staff.",
                    "Never substitute named characters with generic travelers.",
                ],
                "questions": [],
            })}
        if instruction.startswith("TASK: storyline"):
            data = json.JSONDecoder().raw_decode(instruction.split("SOURCE DATA:\n", 1)[1])[0]
            loc_id = next(k for k, a in data["assets"].items() if a["kind"] == "location")
            cast_ids = [k for k, a in data["assets"].items() if a["kind"] == "character"][:1]
            rows = []
            for idx, slot in enumerate(data["timeline"]):
                excerpt = slot.get("script_excerpt") or f"Beat {slot['id']}"
                rows.append({
                    "id": slot["id"],
                    "summary": f"{slot['id']}: {excerpt[:90]}",
                    "location_id": loc_id,
                    "cast": cast_ids,
                    "asset_ids": [loc_id, *cast_ids],
                    "relation": "new_scene" if idx == 0 else "cut",
                    "scene_plan": {
                        "story": f"1. {excerpt[:110]} 2. Subject settles gaze before the cut.",
                        "beat": "Wistful isolation",
                        "camera": "Wide 35mm anamorphic eye-level frame; slow right-to-left dolly with subject screen-left.",
                        "look": "35mm film grain, warm directional golden dawn key light balancing deep slate ambient shadows.",
                        "atmosphere": "Polished white jade flagstones reflecting slate dawn sky beneath creeping mist.",
                        "continuity": "Holds dark iron staff in right hand; exits gazing right toward distant peaks.",
                    },
                })
            return {"text": json.dumps({"shots": rows})}
        if "DETAILED BATCH:" in instruction:
            data = json.JSONDecoder().raw_decode(instruction.split("SOURCE DATA:\n", 1)[1])[0]
            rows = []
            for item in data["approved_storyline_batch"]:
                state = {
                    "location_id": item["location_id"],
                    "cast": item["cast"],
                    "outfits": {c: "tarnished gold armor" for c in item["cast"]},
                    "positions": {c: "screen left beside balustrade" for c in item["cast"]},
                    "held_props": {},
                    "mechanisms": {},
                }
                rows.append({
                    "id": item["id"],
                    "relation": item["relation"],
                    "duration": item["duration"],
                    "asset_ids": item["asset_ids"],
                    "image_prompt": f"Opening frame for {item['id']}",
                    "motion_prompt": f"Motion for {item['id']}",
                    "dialogue": [],
                    "incoming": copy.deepcopy(state),
                    "outgoing": copy.deepcopy(state),
                })
            return {"text": json.dumps({"shots": rows})}
        return super().text(job, instruction)

    def director_review(self, job, prompt, images):
        spec = json.loads(prompt.split("\nDirection: ", 1)[1].split("\nWrite brief", 1)[0])
        self.review_specs.append(spec)
        return super().director_review(job, prompt, images)


class SceneBlueprintTests(unittest.TestCase):
    def test_expanded_bible_parses_scene_plan_script_chapters_and_continuity(self):
        doc_bytes = _make_docx([
            "[Film]",
            "Title: Journey Dawn",
            "Mode: silent",
            "Seconds: 12",
            "Story: Sun Wukong pauses on the Nine Heavens terrace.",
            "Visual style: 35mm anamorphic wuxia",
            "[Character: Sun Wukong]",
            "Description: Armored traveler with dark iron staff.",
            "Body: Agile adult warrior.",
            _png((200, 140, 40)),
            "[Location: Nine Heavens Terrace]",
            "Description: White jade marble terrace above a cloud sea.",
            _png((80, 110, 160)),
            "[Scene: Terrace Silence]",
            "Shot: 1",
            "Location: Nine Heavens Terrace",
            "Cast: Sun Wukong",
            "Story: 1. Sun Wukong stands on the marble terrace leaning on his dark iron staff. 2. He cradles a ripe peach in his gold gauntlet.",
            "Beat: Wistful isolation",
            "Angle: Wide 35mm anamorphic eye-level shot, slow gentle push-in; subject screen left.",
            "Look: Fine photochemical grain, golden directional key light against deep slate ambient shadows.",
            "Atmosphere: Polished white jade flagstones reflect slate blue dawn sky under creeping mist.",
            "Continuity: Holds staff in right hand; ends gazing out over the churning clouds.",
            "Motion: Slow push-in as mist drifts across the terrace.",
            _png((180, 120, 60)),
            "[Chapter: Chapter 1 - Terrace]",
            "High above the churning cloud sea, Sun Wukong waits in silence.",
            "[Chapter: Chapter 2 - Pass]",
            "Sun Wukong descends to the mossy mountain pass.",
            "[Continuity: Prologue]",
            "Location: Nine Heavens Terrace",
            "Cast: Sun Wukong",
            "Look: Golden dawn light",
            "Summary: Arrives after leaving the orchard.",
        ])
        parsed = bible.parse(doc_bytes)
        plan = parsed["scenes"]["1"]["scene_plan"]
        self.assertEqual(plan["beat"], "Wistful isolation")
        self.assertIn("35mm anamorphic", plan["camera"])
        self.assertIn("golden directional key light", plan["look"])
        self.assertIn("jade flagstones", plan["atmosphere"])
        self.assertIn("staff in right hand", plan["continuity"])
        self.assertEqual(len(parsed["script"]["chapters"]), 2)
        self.assertEqual(parsed["script"]["chapters"][0]["title"], "Chapter 1 - Terrace")
        self.assertEqual(parsed["continuity"]["location_name"], "Nine Heavens Terrace")

        preview = bible.preview(copy.deepcopy(parsed))
        self.assertEqual(preview["scenes"]["1"]["scene_plan"]["beat"], "Wistful isolation")

    def test_expand_bible_extracts_missing_cast_without_overwriting_published_refs(self):
        with tempfile.TemporaryDirectory() as root:
            engine = BlueprintEngine(root)
            studio = Studio(Store(root), engine)
            # Start with a starter Bible containing ONLY Sun Wukong's published portrait + a 2-chapter script.
            starter = _make_docx([
                "[Film]",
                "Title: Journey to the West",
                "Mode: silent",
                "Story: Sun Wukong meets Tang Sanzang on the journey west.",
                "[Character: Sun Wukong]",
                "Description: User-locked Sun Wukong portrait reference.",
                _png((210, 150, 30)),
            ])
            parsed = bible.parse(starter)
            project = studio.create({
                "title": parsed["title"],
                "story": parsed["story"],
                "mode": "silent",
                "script_text": JOURNEY_SCRIPT,
                "publish_references": True,
            }, parsed)
            pid = project["id"]
            self.assertEqual(len(project["script"]["chapters"]), 2)
            original_wukong = copy.deepcopy(project["assets"]["asset_001"])
            self.assertIsNotNone(original_wukong["approved"])

            job = studio.command(pid, {"revision": project["revision"], "action": "expand_bible"})["job"]
            for _ in range(10):
                studio.tick()
                if studio.store.job(job["id"])["status"] not in {"queued", "running"}:
                    break
            result_job = studio.store.job(job["id"])
            self.assertEqual(result_job["status"], "completed", result_job["error"])

            updated = studio.store.get(pid)
            # Published Sun Wukong reference must remain 100% untouched!
            self.assertEqual(updated["assets"]["asset_001"]["approved"]["description"], original_wukong["approved"]["description"])
            self.assertEqual(updated["assets"]["asset_001"]["approved"]["images"], original_wukong["approved"]["images"])
            # Missing characters & locations from both chapters were extracted into draft bible entries with locked design_spec!
            names = {a["name"]: a for a in updated["assets"].values()}
            self.assertIn("Tang Sanzang", names)
            self.assertIn("Nine Heavens Terrace", names)
            self.assertIn("Western Mountain Pass", names)
            self.assertIn("kasaya", names["Tang Sanzang"]["design_spec"]["outfit"])
            self.assertTrue(updated.get("world_continuity"))
            # Second chunk saw the cumulative roster including entities discovered in chunk 1.
            self.assertEqual(len(engine.expand_calls), 2)
            roster_names = {entry["name"] for entry in engine.expand_calls[1]["existing_bible_assets"]}
            self.assertIn("Sun Wukong", roster_names)
            self.assertIn("Nine Heavens Terrace", roster_names)

    def test_atomic_script_splitting_scene_plan_editing_conditioning_and_chapter_handoff(self):
        with tempfile.TemporaryDirectory() as root:
            engine = BlueprintEngine(root)
            studio = Studio(Store(root), engine)
            starter = _make_docx([
                "[Film]",
                "Title: Journey to the West",
                "Mode: silent",
                "Story: Dawn on the terrace and meeting at the mountain pass.",
                "[Character: Sun Wukong]",
                "Description: Armored monkey warrior.",
                _png((210, 150, 30)),
                "[Location: Nine Heavens Terrace]",
                "Description: Polished white jade terrace above clouds.",
                _png((70, 110, 150)),
            ])
            parsed = bible.parse(starter)
            project = studio.create({
                "title": parsed["title"],
                "story": parsed["story"],
                "mode": "silent",
                "script_text": JOURNEY_SCRIPT,
                "publish_references": True,
            }, parsed)
            pid = project["id"]

            # Atomic slots anchor each shot to a script_excerpt from Chapter 1.
            slots = storyline.timeline(project)
            self.assertGreaterEqual(len(slots), 2)
            self.assertTrue(all("script_excerpt" in s for s in slots))
            self.assertTrue(all(1 <= s["duration"] <= 8 for s in slots))

            # Plan complete scene blueprint sequence.
            plan_job = studio.command(pid, {"revision": studio.store.get(pid)["revision"], "action": "plan"})["job"]
            for _ in range(20):
                studio.tick()
                if studio.store.job(plan_job["id"])["status"] not in {"queued", "running"}:
                    break
            self.assertEqual(studio.store.job(plan_job["id"])["status"], "completed", studio.store.job(plan_job["id"])["error"])
            p = studio.store.get(pid)
            self.assertEqual(p["storyline"][0]["scene_plan"]["beat"], "Wistful isolation")
            self.assertIn("35mm anamorphic", p["storyline"][0]["scene_plan"]["camera"])

            # Edit scene_plan fields directly from Scene Planning UI.
            edited_plan = {
                **p["storyline"][0]["scene_plan"],
                "beat": "Quiet resolve",
                "camera": "Low-angle 50mm close-up tilting up to the iron staff.",
            }
            studio.command(pid, {
                "revision": p["revision"],
                "action": "edit_storyline_shot",
                "target": p["storyline"][0]["id"],
                "scene_plan": edited_plan,
            })
            p = studio.store.get(pid)
            self.assertEqual(p["storyline"][0]["scene_plan"]["beat"], "Quiet resolve")
            self.assertIn("Low-angle 50mm", p["storyline"][0]["scene_plan"]["camera"])

            # Approve storyline and build detailed production shots.
            studio.command(pid, {"revision": p["revision"], "action": "approve_storyline"})
            for _ in range(20):
                active = [j for j in studio.store.jobs(pid) if j["kind"] == "detail_plan" and j["status"] in {"queued", "running"}]
                if not active:
                    break
                studio.tick()
            p = studio.store.get(pid)
            self.assertEqual(len(p["shots"]), len(p["storyline"]))
            shot0 = p["shots"][0]
            self.assertEqual(shot0["scene_plan"]["beat"], "Quiet resolve")
            # Conditioning merges camera/look/atmosphere/continuity cleanly for both image & video!
            approved_assets = {k: p["assets"][k]["approved"] for k in shot0["asset_ids"]}
            img_prompt, _ = shot_conditioning.image_inputs(shot0, approved_assets, p["style"])
            vid_prompt = shot_conditioning.video_prompt(shot0, approved_assets)
            self.assertIn("Low-angle 50mm", img_prompt)
            self.assertIn("jade flagstones", img_prompt)
            self.assertIn("Quiet resolve", vid_prompt)
            self.assertIn("staff in right hand", vid_prompt)

            # Visual review receives the matching structured scene_plan contract!
            contract_still = scene_blueprint.review_contract(shot0["scene_plan"], temporal=False)
            contract_video = scene_blueprint.review_contract(shot0["scene_plan"], temporal=True)
            self.assertEqual(contract_still["beat"], "Quiet resolve")
            self.assertNotIn("2. Subject settles", contract_still["story"])
            self.assertIn("2. Subject settles", contract_video["story"])

            # Continue to Chapter 2: carries all published references AND Chapter 1 outgoing continuity!
            ch2_res = studio.command(pid, {
                "revision": p["revision"],
                "action": "create_next_chapter",
                "chapter_index": 2,
            })
            ch2 = ch2_res["project"]
            self.assertEqual(ch2["script"]["active_chapter"], 2)
            self.assertEqual(ch2["parent_project_id"], pid)
            self.assertTrue(ch2["assets"]["asset_001"]["approved"])
            # Media files were safely re-imported into Chapter 2's own project root.
            ch2_root = studio.project_root(ch2["id"]).resolve()
            ch2_img_path = Path(ch2["assets"]["asset_001"]["approved"]["images"][0]["path"]).resolve()
            self.assertTrue(ch2_img_path.is_relative_to(ch2_root))
            self.assertTrue(ch2_img_path.is_file())
            # Chapter 2 inherits Chapter 1's outgoing continuity into its planning context!
            self.assertIn("tarnished gold armor", ch2["chapter_handoff"]["continuity_note"])
            ctx2 = planning_context.plan_context(ch2, {})
            self.assertEqual(ctx2["active_chapter"]["index"], 2)
            self.assertIn("previous_chapter_continuity", ctx2)
            self.assertEqual(ctx2["previous_chapter_continuity"]["outgoing_state"]["outfits"]["asset_001"], "tarnished gold armor")

    def test_expand_bible_handles_planning_overflow_by_splitting(self):
        with tempfile.TemporaryDirectory() as root:
            engine = BlueprintEngine(root)
            original_text = engine.text
            triggered = {"once": False}

            def overflowing_text(job, instruction):
                if instruction.startswith("TASK: expand_bible") and not triggered["once"]:
                    triggered["once"] = True
                    raise PlanningOverflow({"required": 22000, "context_max": 16384})
                return original_text(job, instruction)

            engine.text = overflowing_text
            studio = Studio(Store(root), engine)
            project = studio.create({
                "title": "Overflow Novel",
                "story": "Sun Wukong stands on the Nine Heavens marble terrace. " * 60,
                "mode": "silent",
            })
            pid = project["id"]
            job = studio.command(pid, {"revision": project["revision"], "action": "expand_bible"})["job"]
            for _ in range(10):
                studio.tick()
                if studio.store.job(job["id"])["status"] not in {"queued", "running"}:
                    break
            self.assertEqual(studio.store.job(job["id"])["status"], "completed", studio.store.job(job["id"])["error"])
            updated = studio.store.get(pid)
            self.assertIn("Sun Wukong", {a["name"] for a in updated["assets"].values()})

    def test_http_script_intake_and_expanded_bible_preview(self):
        from http.server import ThreadingHTTPServer
        from threading import Thread
        from urllib.request import Request, urlopen
        from studio.server import make_handler

        with tempfile.TemporaryDirectory() as root:
            studio = Studio(Store(root), BlueprintEngine(root))
            with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(studio, "tok")) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    req = Request(
                        f"http://127.0.0.1:{server.server_port}/api/create",
                        data=json.dumps({
                            "title": "Journey West Film",
                            "story": "",
                            "script_text": JOURNEY_SCRIPT,
                            "mode": "silent",
                        }).encode("utf-8"),
                        headers={"X-Studio-Token": "tok", "Content-Type": "application/json"},
                    )
                    with urlopen(req, timeout=5) as resp:
                        created = json.load(resp)["project"]
                    self.assertEqual(len(created["script"]["chapters"]), 2)
                    self.assertTrue(created["story"].strip())
                finally:
                    server.shutdown()
                    thread.join()


if __name__ == "__main__":
    unittest.main()
