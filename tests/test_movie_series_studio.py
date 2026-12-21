"""End-to-end tests for Location/Prop LoRAs, Voice Casting, Movie OST Auto-Ducking, and Series Vault."""
import json
import math
import shutil
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from PIL import Image

from studio import (
    bible_expander,
    location_design,
    lora_training,
    media,
    ost_score,
    series_vault,
    voice_casting,
)
from studio.service import Studio
from studio.store import Store


def _write_wav(path, dur=1.5, f0=230.0, bright=True, sr=16000):
    frames = bytearray()
    weights = (1.0, 0.72, 0.55, 0.45, 0.36, 0.28) if bright else (1.0, 0.65, 0.32, 0.16, 0.08)
    for i in range(int(round(dur * sr))):
        t = i / sr
        val = sum(w * math.sin(2.0 * math.pi * f0 * h * t) for h, w in enumerate(weights, 1) if f0 * h < sr * 0.45)
        val = max(-0.95, min(0.95, val / sum(weights) * 0.7))
        frames.extend(struct.pack("<h", int(val * 32767)))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(bytes(frames))


def _write_fake_lora(path):
    header = json.dumps({
        "lora_A.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        "lora_B.weight": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
    }).encode()
    Path(path).write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<ff", 0.1, 0.2))


class MovieSeriesStudioTests(unittest.TestCase):
    def test_location_5_views_and_location_lora_dataset_publish_and_binding(self):
        self.assertEqual(len(location_design.VIEWS), 4)
        self.assertEqual(len(location_design.LORA_VIEWS), 5)
        self.assertIn("detail_angle", location_design.LORA_VIEWS)
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            images = []
            for idx, role in enumerate(location_design.LORA_VIEWS):
                p = root_path / f"{role}.png"
                Image.new("RGB", (320, 256), (30 + idx * 35, 60, 120)).save(p)
                images.append({**media.import_file(root_path, str(p), "image"), "role": role})
            loc_asset = {
                "id": "harbor", "kind": "location", "name": "Old Harbor",
                "description": "Stone seawall with red beacon tower.",
                "approved": {"version": 1, "description": "Stone seawall with red beacon tower.", "images": images},
                "images": images, "lora_training": None,
            }
            draft = lora_training.auto_draft_dataset(loc_asset, family="flux3")
            self.assertEqual(draft["ready_count"], 5)
            self.assertEqual(draft["trigger"], "studio_harbor")

            spec = lora_training.settings({
                "trigger": "studio_harbor", "family": "flux3", "steps": 600, "rank": 16, "resolution": 512,
                "reviewed_dataset": True,
                "images": [{**r, "reviewed": True} for r in draft["images"]],
            }, loc_asset)
            self.assertEqual(spec["kind"], "location")
            cfg = lora_training.config_for(spec, root_path / "ds", root_path / "out", "loc_test")
            self.assertIn("establishing", cfg["config"]["process"][0]["sample"]["prompts"][0])

            weights_file = root_path / "loc.safetensors"
            _write_fake_lora(weights_file)
            weights = lora_training.validate_weights(weights_file, "flux3")
            config = {"image": {"unet_name": "flux3-image-klein-int8-convrot.safetensors"}, "lora_training": {"comfy_lora_dir": str(root_path)}}
            run = {
                "steps": 600, "weights": weights, "family": "flux3", "trigger": "studio_harbor", "job_id": "loc_run_1",
                "evaluation": {"images": images[:4], "model": config["image"]["unet_name"], "weights_sha256": weights["sha256"], "adapter_graph_verified": True},
            }
            binding = lora_training.publish(config, loc_asset, run)
            self.assertEqual(binding["kind"], "location")
            self.assertTrue(Path(binding["path"]).is_file())

            # Verify shot_image binds BOTH character and location LoRAs simultaneously.
            store = Store(str(root_path / "store"))
            proj = store.create("Series Ep 1", "Harbor scene.", "silent")
            captured = {}

            class DummyEngine:
                def __init__(self, cfg, r):
                    self.config = cfg
                    self._r = r
                def directory(self, job):
                    d = self._r / "jobs" / job["id"]
                    d.mkdir(parents=True, exist_ok=True)
                    return d
                def image(self, job, prompt, refs, seed=42):
                    captured["prompt"] = prompt
                    captured["overrides"] = job.get("image_overrides")
                    out = self._r / "rendered.png"
                    Image.new("RGB", (320, 256), (90, 90, 90)).save(out)
                    return {"path": str(out)}

            studio = Studio(store, DummyEngine(config, root_path))
            char_w = root_path / "char.safetensors"
            _write_fake_lora(char_w)
            char_binding = {**lora_training.validate_weights(char_w, "flux3"), "kind": "character", "name": "char.safetensors", "trigger": "studio_lin", "job_id": "c1", "strength": 0.8}
            char_img = root_path / "lin.png"
            Image.new("RGB", (320, 256), (180, 70, 70)).save(char_img)
            char_ref = {**media.import_file(root_path, str(char_img), "image"), "role": "full_body_front"}
            loc_asset["active_lora"] = binding
            lin_asset = {
                "id": "lin", "kind": "character", "name": "Lin", "description": "Young woman in red coat.",
                "images": [char_ref], "active_lora": char_binding,
                "approved": {"id": "lin", "kind": "character", "name": "Lin", "description": "Young woman in red coat.", "images": [char_ref], "version": 1},
            }
            loc_asset["approved"].update(id="harbor", kind="location", name="Old Harbor")
            state_map = {"location_id": "harbor", "cast": ["lin"], "outfits": {"lin": "red coat"}, "positions": {"lin": "pier"}, "held_props": {}, "mechanisms": {}}
            shot = {
                "id": "shot_001", "relation": "new_scene", "duration": 4.0, "asset_ids": ["harbor", "lin"],
                "image_prompt": "Wide shot of Lin on the harbor.", "motion_prompt": "Lin walks forward.",
                "dialogue": [], "incoming": state_map, "outgoing": state_map, "planning_approved": True,
            }
            store.update(proj["id"], proj["revision"], lambda doc: doc.update(
                assets={"harbor": loc_asset, "lin": lin_asset},
                shots=studio.initialize_shots([shot]),
                plan_approved=True, storyline_approved=True,
            ))
            studio.render_shot({"id": "job1", "kind": "shot_image", "payload": {"options": {}}}, store.get(proj["id"]), "shot_001")
            self.assertEqual(captured["overrides"]["lora_count"], 2)
            self.assertIn("Location trigger: studio_harbor", captured["prompt"])
            self.assertIn("Identity trigger: studio_lin", captured["prompt"])

    def test_bible_expander_voice_casting_and_audition_verification(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            female_wav = root_path / "female.wav"
            male_wav = root_path / "male.wav"
            _write_wav(female_wav, dur=1.5, f0=235.0, bright=True)
            _write_wav(male_wav, dur=1.5, f0=112.0, bright=False)

            project = {"assets": {}, "mode": "dialogue", "questions": []}
            extracted = {
                "style": "35mm cinematic drama",
                "continuity_rules": ["Lin wears a red raincoat across Episode 1."],
                "ost_themes": [
                    {"id": "main_theme", "name": "Harbor Elegy", "mood": "melancholic, rain, quiet", "instruments": "solo cello, soft piano", "prompt": "Slow solo cello and soft rain piano, instrumental", "usage": "emotional beats"},
                    {"id": "chase_theme", "name": "Storm Pursuit", "mood": "tense, action, chase", "instruments": "taiko drums, low brass", "prompt": "Urgent cinematic percussion and low brass, instrumental", "usage": "action scenes"},
                ],
                "assets": [
                    {"name": "Lin", "kind": "character", "description": "Young woman in red coat.", "design_spec": {"species": "human", "gender": "female", "voice_style": "clear warm young female voice"}, "suggestions": "", "evidence": ["Lin"]},
                    {"name": "Uncle Bao", "kind": "character", "description": "Burly mustache male baker.", "design_spec": {"species": "human", "gender": "male", "voice_style": "mustache male with a super soft voice"}, "suggestions": "", "evidence": ["Uncle Bao"]},
                ],
                "questions": [],
            }
            bible_expander.merge_into_project(project, extracted)
            self.assertEqual(len(project["ost_palette"]), 2)
            self.assertEqual(project["assets"]["lin"]["voice_profile"]["gender"], "female")
            self.assertTrue(project["assets"]["uncle_bao"]["voice_profile"]["exception"])

            # Female character auditioned with deep male voice -> flagged!
            bad = voice_casting.verify_audition(project["assets"]["lin"], male_wav)
            self.assertFalse(bad["ok"])
            self.assertEqual(bad["detected_gender"], "male")
            # Female character auditioned with female voice -> passes!
            good = voice_casting.verify_audition(project["assets"]["lin"], female_wav)
            self.assertTrue(good["ok"])
            # Mustache male with scripted "super soft voice" auditioned with female-pitched voice -> passes!
            exc = voice_casting.verify_audition(project["assets"]["uncle_bao"], female_wav)
            self.assertTrue(exc["ok"])

    def test_ost_mapping_auto_ducked_mixing_and_series_vault_roundtrip(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            calm_wav = root_path / "calm.wav"
            tense_wav = root_path / "tense.wav"
            _write_wav(calm_wav, dur=2.0, f0=220.0, bright=True)
            _write_wav(tense_wav, dur=2.0, f0=110.0, bright=False)

            palette = ost_score.normalize_palette([
                {"id": "calm", "name": "Quiet Dawn", "mood": "calm, dawn, peaceful", "prompt": "Calm strings", "audio": {"path": str(calm_wav)}},
                {"id": "tense", "name": "Storm Chase", "mood": "tense, storm, chase", "prompt": "Tense drums", "audio": {"path": str(tense_wav)}},
            ])
            shots = [
                {"id": "shot_001", "duration": 2.0, "motion_prompt": "Peaceful dawn over calm sea.", "dialogue": [{"speaker_id": "lin", "text": "Morning."}], "scene_plan": {"beat": "Calm dawn"}},
                {"id": "shot_002", "duration": 2.0, "motion_prompt": "Still peaceful dawn.", "dialogue": [], "scene_plan": {"beat": "Peaceful morning"}},
                {"id": "shot_003", "duration": 2.0, "motion_prompt": "Sudden storm chase through alleys.", "dialogue": [{"speaker_id": "lin", "text": "Run!"}], "scene_plan": {"beat": "Tense storm chase"}},
            ]
            cues = ost_score.map_shots_to_cues(shots, [], palette)
            # First two shots merge into one continuous 4.0s calm cue, third is 2.0s tense cue!
            self.assertEqual(len(cues), 2)
            self.assertEqual(cues[0]["theme_id"], "calm")
            self.assertAlmostEqual(cues[0]["duration"], 4.0, places=3)
            self.assertEqual(cues[1]["theme_id"], "tense")
            self.assertAlmostEqual(cues[1]["duration"], 2.0, places=3)

            if shutil.which("ffmpeg"):
                score_bed = root_path / "bed.wav"
                ost_score.render_score_bed(cues, 6.0, score_bed)
                self.assertAlmostEqual(media.wav_info(str(score_bed))["duration"], 6.0, delta=0.15)
                # Build a tiny 6s dialogue MP4 and mix auto-ducked OST into it!
                base_mp4 = root_path / "base.mp4"
                scored_mp4 = root_path / "scored.mp4"
                subprocess.run([
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=160x90:d=6:r=24",
                    "-i", str(calm_wav),
                    "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(base_mp4),
                ], check=True)
                ost_score.mix_score_into_film(base_mp4, score_bed, scored_mp4, duck=True)
                self.assertTrue(scored_mp4.is_file() and scored_mp4.stat().st_size > 1000)

            # Series Vault save & import into Episode 2!
            store = Store(str(root_path / "store"))
            ep1 = store.create("Journey Ep 1", "Chapter 1", "dialogue")
            ep2 = store.create("Journey Ep 2", "Chapter 2", "dialogue")
            img_p = root_path / "ref.png"
            Image.new("RGB", (256, 256), (120, 40, 40)).save(img_p)
            ref = media.import_file(store.root / "projects" / ep1["id"], str(img_p), "image")
            vref = media.import_file(store.root / "projects" / ep1["id"], str(calm_wav), "audio")
            ost_ref = media.import_file(store.root / "projects" / ep1["id"], str(tense_wav), "audio")
            store.update(ep1["id"], ep1["revision"], lambda doc: doc.update(
                style="35mm epic fantasy",
                world_continuity=["Sun Wukong always carries the golden staff."],
                ost_palette=[{"id": "main", "name": "Main Theme", "mood": "epic", "prompt": "Epic strings", "audio": ost_ref}],
                assets={
                    "wukong": {
                        "id": "wukong", "kind": "character", "name": "Sun Wukong", "description": "Monkey King",
                        "images": [ref], "active_lora": {"trigger": "studio_wukong", "family": "flux3", "name": "wk.safetensors"},
                        "voice": {"engine": "local_voxcpm", "reference": vref, "approved": True},
                        "voice_sample": vref,
                        "approved": {"id": "wukong", "kind": "character", "name": "Sun Wukong", "description": "Monkey King",
                                     "images": [ref], "voice": {"engine": "local_voxcpm", "reference": vref, "approved": True}, "version": 1},
                    },
                },
            ))
            saved = series_vault.save_to_vault(store.root, store.get(ep1["id"]), series_name="Journey to the West")
            self.assertEqual(saved["saved_assets"], ["Sun Wukong"])
            vaults = series_vault.list_vaults(store.root)
            self.assertEqual(len(vaults), 1)
            self.assertEqual(vaults[0]["loras"], 1)
            self.assertEqual(vaults[0]["voices"], 1)
            self.assertEqual(vaults[0]["ost_themes"], 1)

            ep2_doc = store.get(ep2["id"])
            imported = series_vault.import_from_vault(store.root, ep2_doc, store.root / "projects" / ep2["id"], saved["series_id"])
            self.assertEqual(imported["imported_assets"], ["Sun Wukong"])
            self.assertEqual(imported["imported_themes"], ["Main Theme"])
            self.assertEqual(ep2_doc["assets"]["wukong"]["active_lora"]["trigger"], "studio_wukong")
            self.assertTrue(Path(ep2_doc["assets"]["wukong"]["voice_sample"]["path"]).is_file())
            self.assertTrue(Path(ep2_doc["ost_palette"][0]["audio"]["path"]).is_file())
            readiness = series_vault.novel_readiness(ep2_doc)
            self.assertEqual(readiness["characters"]["loras"], 1)
            self.assertEqual(readiness["characters"]["voices_locked"], 1)
            self.assertEqual(readiness["ost"]["with_audio"], 1)


if __name__ == "__main__":
    unittest.main()
