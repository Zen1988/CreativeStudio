"""Tests for voice-gender detection, vocal-casting locks, scripted voice exceptions, and Director checks."""
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from studio import music_map, plan_doctor, shot_conditioning, visual_review, voice_gender


def _write_vocal_wav(path, segments, sample_rate=16000):
    """Write a synthetic harmonic vocal waveform: list of (duration_s, f0_hz, bright)."""
    frames = bytearray()
    for dur, f0, bright in segments:
        count = int(round(dur * sample_rate))
        for i in range(count):
            t = i / sample_rate
            if f0 <= 0:
                val = 0.0
            else:
                # Realistic harmonic vocal series (fundamental + upper formants).
                weights = (1.0, 0.72, 0.55, 0.45, 0.36, 0.28, 0.20) if bright else (1.0, 0.65, 0.32, 0.16, 0.08)
                val = 0.0
                for h, w in enumerate(weights, 1):
                    if f0 * h < sample_rate * 0.45:
                        val += w * math.sin(2.0 * math.pi * f0 * h * t)
                val = max(-0.95, min(0.95, val / sum(weights) * 0.75))
            frames.extend(struct.pack("<h", int(val * 32767)))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(frames))


def _write_pure_sine(path, duration=1.5, freq=440.0, sample_rate=16000):
    frames = bytearray()
    for i in range(int(duration * sample_rate)):
        val = 0.5 * math.sin(2.0 * math.pi * freq * (i / sample_rate))
        frames.extend(struct.pack("<h", int(val * 32767)))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(frames))


class VoiceGenderTests(unittest.TestCase):
    def test_acoustic_classifier_detects_female_male_duet_and_ignores_pure_beeps(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            female_wav = root_path / "female.wav"
            male_wav = root_path / "male.wav"
            duet_wav = root_path / "duet.wav"
            beep_wav = root_path / "beep.wav"
            silent_wav = root_path / "silent.wav"

            _write_vocal_wav(female_wav, [(1.6, 235.0, True)])
            _write_vocal_wav(male_wav, [(1.6, 115.0, False)])
            _write_vocal_wav(duet_wav, [(1.4, 112.0, False), (1.4, 240.0, True)])
            _write_pure_sine(beep_wav, duration=1.5, freq=440.0)
            _write_vocal_wav(silent_wav, [(1.2, 0.0, False)])

            f_res = voice_gender.classify_wav(female_wav)
            self.assertEqual(f_res["gender"], "female", f_res)
            self.assertGreaterEqual(f_res["confidence"], 0.72)

            m_res = voice_gender.classify_wav(male_wav)
            self.assertEqual(m_res["gender"], "male", m_res)
            self.assertGreaterEqual(m_res["confidence"], 0.72)

            d_res = voice_gender.classify_wav(duet_wav)
            self.assertEqual(d_res["gender"], "duet", d_res)

            b_res = voice_gender.classify_wav(beep_wav)
            self.assertEqual(b_res["gender"], "uncertain", b_res)

            s_res = voice_gender.classify_wav(silent_wav)
            self.assertEqual(s_res["gender"], "instrumental", s_res)

    def test_annotate_lyric_genders_and_music_map_slot_propagation(self):
        with tempfile.TemporaryDirectory() as root:
            vocal = Path(root) / "vocals.wav"
            _write_vocal_wav(vocal, [(2.0, 238.0, True), (2.0, 114.0, False)])
            lines = [
                {"id": "lyric_001", "text": "She sings by the harbour", "start": 0.0, "end": 2.0, "review_flags": []},
                {"id": "lyric_002", "text": "He answers in the rain", "start": 2.0, "end": 4.0, "review_flags": []},
            ]
            voice_gender.annotate_lyric_genders(vocal, lines)
            self.assertEqual(lines[0]["vocal_gender"], "female")
            self.assertEqual(lines[1]["vocal_gender"], "male")

            slots = music_map.annotate_slots([0, 48, 96], {"lines": lines, "sections": [], "vocal_segments": []})
            self.assertEqual(slots[0]["vocal_gender"], "female")
            self.assertEqual(slots[1]["vocal_gender"], "male")

    def test_character_gender_and_scripted_voice_exception_rules(self):
        assets = {
            "lin": {
                "id": "lin", "kind": "character", "name": "Lin",
                "description": "Young woman in a red raincoat.",
                "design_spec": {"species": "human", "age_gender": "woman in her twenties"},
                "images": [],
            },
            "guo": {
                "id": "guo", "kind": "character", "name": "Old Guo",
                "description": "Burly mustache male sailor in a wool coat.",
                "design_spec": {"species": "human", "age_gender": "middle-aged man with thick mustache"},
                "images": [],
            },
            "dog": {
                "id": "dog", "kind": "character", "name": "Hei",
                "description": "Jet-black hound dog.",
                "design_spec": {"species": "dog"},
                "images": [],
            },
        }
        self.assertEqual(voice_gender.character_gender(assets["lin"]), "female")
        self.assertEqual(voice_gender.character_gender(assets["guo"]), "male")
        self.assertEqual(voice_gender.character_gender(assets["dog"]), "")

        # 1. Female vocal + both Lin and Old Guo -> only Lin sings; Old Guo keeps lips closed.
        shot_both = {
            "id": "s1", "duration": 4.0, "vocal_gender": "female",
            "image_prompt": "Medium 50mm shot of Lin and Old Guo standing under warm harbor lamps.",
            "motion_prompt": "Lin sings into the brass microphone while Old Guo watches quietly.",
            "incoming": {"cast": ["lin", "guo"]}, "outgoing": {"cast": ["lin", "guo"]},
            "scene_plan": {"camera": "50mm medium", "look": "Warm lamps", "atmosphere": "Mist"},
        }
        c_both = voice_gender.shot_voice_contract(shot_both, assets)
        self.assertEqual(c_both["mode"], "match_singer")
        self.assertEqual(c_both["eligible_singers"], ["Lin"])
        self.assertEqual(c_both["non_singing_cast"], ["Old Guo"])
        rules_text = shot_conditioning.constraints(shot_both, assets, temporal=True)
        self.assertIn("VOCAL GENDER LOCK (FEMALE VOICE)", rules_text)
        vr_rules = visual_review.instructions({"voice_contract": c_both}, temporal=True)
        self.assertIn("voice_gender_match", vr_rules)
        self.assertIn("Old Guo", vr_rules["voice_gender_match"])

        # 2. Female vocal + ONLY Old Guo singing with NO exception -> offscreen_vocal & Plan Doctor flags vocal_conflict!
        shot_conflict = {
            "id": "s2", "duration": 4.0, "vocal_gender": "female",
            "image_prompt": "Medium 50mm shot of Old Guo standing by the harbor rail under warm lamp light.",
            "motion_prompt": "Old Guo sings passionately into the rain.",
            "incoming": {"cast": ["guo"]}, "outgoing": {"cast": ["guo"]},
            "scene_plan": {"camera": "50mm medium", "look": "Warm lamp", "atmosphere": "Rain"},
        }
        c_conf = voice_gender.shot_voice_contract(shot_conflict, assets)
        self.assertEqual(c_conf["mode"], "offscreen_vocal")
        diag = plan_doctor.diagnose_shot(shot_conflict, assets=assets)
        self.assertTrue(diag["vocal_conflict"])
        vr_conf = visual_review.instructions({"voice_contract": c_conf}, temporal=True)
        self.assertIn("keep their lips closed", vr_conf["voice_gender_match"])

        # 3. Special scene exception: mustache male with a super soft voice -> allowed, NO vocal_conflict!
        shot_exc = {
            "id": "s3", "duration": 4.0, "vocal_gender": "female",
            "image_prompt": "Close-up 50mm view of Old Guo, a mustache male with a super soft voice, smiling gently.",
            "motion_prompt": "Old Guo sings softly with his super soft voice into the microphone.",
            "incoming": {"cast": ["guo"]}, "outgoing": {"cast": ["guo"]},
            "scene_plan": {"camera": "50mm close-up", "look": "Warm lamp", "atmosphere": "Harbor"},
        }
        c_exc = voice_gender.shot_voice_contract(shot_exc, assets)
        self.assertEqual(c_exc["mode"], "scripted_exception")
        self.assertTrue(c_exc["voice_exception"])
        diag_exc = plan_doctor.diagnose_shot(shot_exc, assets=assets)
        self.assertFalse(diag_exc["vocal_conflict"])
        vr_exc = visual_review.instructions({"voice_contract": c_exc}, temporal=True)
        self.assertIn("do NOT fail the intentional voice/gender contrast", vr_exc["voice_gender_match"])

        # 4. Chinese exception phrasing also honored.
        shot_zh_exc = {
            "id": "s4", "duration": 4.0, "vocal_gender": "female",
            "image_prompt": "中景50mm镜头，留胡子的大叔拿着麦克风，大叔有着超柔女声。",
            "motion_prompt": "大叔开口唱出反差音。",
            "incoming": {"cast": ["guo"]}, "outgoing": {"cast": ["guo"]},
        }
        self.assertEqual(voice_gender.shot_voice_contract(shot_zh_exc, assets)["mode"], "scripted_exception")

    def test_verify_audio_gender_catches_wrong_gender_dialogue_unless_exception_scripted(self):
        with tempfile.TemporaryDirectory() as root:
            male_wav = Path(root) / "male_voice.wav"
            female_wav = Path(root) / "female_voice.wav"
            _write_vocal_wav(male_wav, [(1.6, 112.0, False)])
            _write_vocal_wav(female_wav, [(1.6, 238.0, True)])

            assets = {
                "lin": {"id": "lin", "kind": "character", "name": "Lin", "description": "Young woman.", "design_spec": {"gender": "female"}},
                "guo": {"id": "guo", "kind": "character", "name": "Old Guo", "description": "Mustache male.", "design_spec": {"gender": "male"}},
            }
            shot_lin = {
                "id": "s1", "image_prompt": "Lin speaks softly.", "motion_prompt": "Lin speaks.",
                "dialogue": [{"speaker_id": "lin", "text": "Hello"}],
                "incoming": {"cast": ["lin"]}, "outgoing": {"cast": ["lin"]},
            }
            # Female character gets deep male voice -> caught!
            mismatch = voice_gender.verify_audio_gender(shot_lin, assets, male_wav)
            self.assertIsNotNone(mismatch)
            self.assertEqual(mismatch["decision"], "fail")
            self.assertEqual(mismatch["expected_gender"], "female")
            self.assertEqual(mismatch["detected_gender"], "male")

            # Female character gets female voice -> passes!
            self.assertIsNone(voice_gender.verify_audio_gender(shot_lin, assets, female_wav))

            # Mustache male with scripted "super soft voice" gets female-pitched voice -> passes!
            shot_guo_exc = {
                "id": "s2", "image_prompt": "Mustache male with a super soft voice speaks.",
                "motion_prompt": "Old Guo speaks with a super soft voice.",
                "dialogue": [{"speaker_id": "guo", "text": "Hello"}],
                "incoming": {"cast": ["guo"]}, "outgoing": {"cast": ["guo"]},
            }
            self.assertIsNone(voice_gender.verify_audio_gender(shot_guo_exc, assets, female_wav))


if __name__ == "__main__":
    unittest.main()
