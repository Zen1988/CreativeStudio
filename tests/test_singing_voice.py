"""Tests for Character Singing Voice Conversion (SVC), pitch shift, duet casting, studio remixing, and Vault persistence."""
import math
import shutil
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from studio import media, series_vault, singing_voice
from studio.service import Studio
from studio.store import Store


def _write_wav(path, segments, sr=16000):
    frames = bytearray()
    for dur, f0, bright in segments:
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


class SingingVoiceTests(unittest.TestCase):
    def test_recommended_semitones_and_model_validation(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            male_guide = root_path / "male_guide.wav"
            male_char = root_path / "male_char.wav"
            female_char = root_path / "female_char.wav"
            _write_wav(male_guide, [(1.4, 115.0, False)])
            _write_wav(male_char, [(1.4, 118.0, False)])
            _write_wav(female_char, [(1.4, 232.0, True)])

            # Same-gender close pitch keeps natural melody (0 st); cross-gender shifts cleanly by +/-12 st.
            self.assertEqual(singing_voice.recommended_semitones(male_guide, male_char), 0)
            self.assertEqual(singing_voice.recommended_semitones(male_guide, female_char), 12)
            self.assertEqual(singing_voice.recommended_semitones(female_char, male_guide), -12)

            # RVC checkpoint + index binding.
            rvc_pth = root_path / "hero.pth"
            rvc_idx = root_path / "hero.index"
            rvc_pth.write_bytes(b"fake-rvc-weights")
            rvc_idx.write_bytes(b"fake-faiss-index")
            asset = {"id": "guo", "name": "Guo", "kind": "character", "voice_sample": {"path": str(male_char)}}
            rvc_spec = singing_voice.build_singing_model(asset, {
                "backend": "rvc", "model_path": str(rvc_pth), "index_path": str(rvc_idx), "pitch_shift": 0,
            })
            self.assertEqual(rvc_spec["backend"], "rvc")
            self.assertTrue(rvc_spec["model_sha256"])
            self.assertTrue(rvc_spec["index_sha256"])

            # Zero-shot Seed-VC binds directly to character's voice_sample WAV.
            seed_spec = singing_voice.build_singing_model(asset, {"backend": "seed_vc", "pitch_shift": "auto"})
            self.assertEqual(seed_spec["backend"], "seed_vc")
            self.assertEqual(seed_spec["reference_path"], str(male_char.resolve()))

            with self.assertRaises(ValueError):
                singing_voice.build_singing_model(asset, {"backend": "rvc", "model_path": str(root_path / "missing.pth")})

    def test_duet_vocal_cast_end_to_end_conversion_remix_restore_and_vault(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            vocals_wav = root_path / "vocals.wav"
            inst_wav = root_path / "instrumental.wav"
            orig_song = root_path / "orig_song.wav"
            lin_ref = root_path / "lin_voice.wav"
            guo_ref = root_path / "guo_voice.wav"
            _write_wav(vocals_wav, [(2.0, 232.0, True), (2.0, 115.0, False)])
            _write_wav(inst_wav, [(4.0, 180.0, False)])
            _write_wav(orig_song, [(4.0, 190.0, False)])
            _write_wav(lin_ref, [(1.4, 238.0, True)])
            _write_wav(guo_ref, [(1.4, 114.0, False)])

            svc_calls = []

            class MockSVCEngine:
                ffmpeg = "ffmpeg"
                config = {}
                def directory(self, job):
                    d = root_path / "jobs" / job["id"]
                    d.mkdir(parents=True, exist_ok=True)
                    return d
                def convert_singing_voice(self, job, spec):
                    svc_calls.append(spec)
                    out = self.directory(job) / "converted.wav"
                    shutil.copy2(spec["source_audio"], out)
                    return {"path": str(out), "backend": spec["backend"], "pitch_shift": spec["pitch_shift"]}

            store = Store(str(root_path / "store"))
            proj = store.create("Duet MV", "A duet by the sea.", "music", {
                "source": "external", "input_path": str(orig_song), "lyrics_applicable": True, "lyrics": "Line 1\nLine 2",
            })
            studio = Studio(store, MockSVCEngine())
            orig_managed = media.import_file(store.root / "projects" / proj["id"], str(orig_song), "audio")
            orig_managed["analysis"] = media.music_analysis(orig_managed["path"])
            store.update(proj["id"], proj["revision"], lambda doc: doc.update(
                music={
                    **doc["music"],
                    "prepared": orig_managed,
                    "alignment": {
                        "approved": True, "duration": 4.0, "language": "en",
                        "vocal_audio": {"path": str(vocals_wav)},
                        "vocals_hq_audio": {"path": str(vocals_wav)},
                        "instrumental_audio": {"path": str(inst_wav)},
                        "lines": [
                            {"id": "lyric_001", "text": "She sings by the sea", "start": 0.0, "end": 1.9, "vocal_gender": "female"},
                            {"id": "lyric_002", "text": "He answers in the dark", "start": 2.0, "end": 3.9, "vocal_gender": "male"},
                        ],
                        "sections": [], "vocal_segments": [],
                    },
                },
                assets={
                    "lin": {"id": "lin", "kind": "character", "name": "Lin", "description": "Young woman",
                            "voice_sample": {"path": str(lin_ref)}, "images": [],
                            "approved": {"id": "lin", "kind": "character", "name": "Lin", "description": "Young woman", "images": [], "version": 1}},
                    "guo": {"id": "guo", "kind": "character", "name": "Guo", "description": "Male sailor",
                            "voice_sample": {"path": str(guo_ref)}, "images": [],
                            "approved": {"id": "guo", "kind": "character", "name": "Guo", "description": "Male sailor", "images": [], "version": 1}},
                },
            ))

            # Bind singing models onto both characters.
            for cid in ("lin", "guo"):
                p = store.get(proj["id"])
                studio.command(proj["id"], {"revision": p["revision"], "action": "set_singing_model", "target": cid, "backend": "seed_vc", "pitch_shift": "auto"})

            # Convert duet vocals: female lines -> Lin, male lines -> Guo!
            p = store.get(proj["id"])
            job = studio.command(proj["id"], {
                "revision": p["revision"], "action": "convert_song_vocals",
                "female_character": "lin", "male_character": "guo", "pitch_shift": "auto",
            })["job"]
            studio.tick()
            res = store.job(job["id"])
            self.assertEqual(res["status"], "completed", res["error"])
            self.assertEqual(len(svc_calls), 2)
            self.assertEqual(svc_calls[0]["reference_audio"], str(lin_ref.resolve()))
            self.assertEqual(svc_calls[1]["reference_audio"], str(guo_ref.resolve()))

            updated = store.get(proj["id"])
            self.assertTrue(updated["music"]["character_vocals_active"])
            self.assertEqual(updated["music"]["original_prepared"]["sha256"], orig_managed["sha256"])
            self.assertAlmostEqual(updated["music"]["prepared"]["analysis"]["duration"], 4.0, delta=0.15)
            self.assertEqual([s["character_id"] for s in updated["music"]["character_vocals"]["spans"]], ["lin", "guo"])

            # Restore original track works cleanly!
            studio.command(proj["id"], {"revision": updated["revision"], "action": "restore_original_music"})
            restored = store.get(proj["id"])
            self.assertFalse(restored["music"]["character_vocals_active"])
            self.assertEqual(restored["music"]["prepared"]["sha256"], orig_managed["sha256"])

            # Series Vault carries singing_model cleanly to Episode 2!
            saved = series_vault.save_to_vault(store.root, restored, series_name="Harbor Musical")
            vaults = series_vault.list_vaults(store.root)
            self.assertEqual(vaults[0]["singing_models"], 2)
            ep2 = store.create("Harbor Musical Ep 2", "Episode 2", "dialogue")
            ep2_doc = store.get(ep2["id"])
            series_vault.import_from_vault(store.root, ep2_doc, store.root / "projects" / ep2["id"], saved["series_id"])
            self.assertEqual(ep2_doc["assets"]["lin"]["singing_model"]["backend"], "seed_vc")
            self.assertTrue(Path(ep2_doc["assets"]["lin"]["singing_model"]["reference_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
