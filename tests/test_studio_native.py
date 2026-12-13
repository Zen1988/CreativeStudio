"""Native CPU audio checks; no LLM, image or video model is loaded."""

import json
import os
from pathlib import Path
import tempfile
import unittest
import uuid

from studio.engine import LiveEngine
from studio.instance import InstanceLock
from studio import media


class NativeChecks(unittest.TestCase):
    def test_single_worker_lock_is_released_on_close(self):
        with tempfile.TemporaryDirectory() as root:
            with InstanceLock(root):
                with self.assertRaisesRegex(ValueError, "already owns"):
                    with InstanceLock(root):
                        pass
            with InstanceLock(root):
                pass

    @unittest.skipUnless(os.name == "nt", "Windows speech adapter")
    def test_real_installed_voice_generates_24khz_audio_and_refuses_substitution(self):
        with tempfile.TemporaryDirectory() as root:
            engine = LiveEngine(Path(root), {})
            script = Path(__file__).resolve().parents[1] / "studio/speech.ps1"
            voices = media.run(["powershell.exe", "-NoProfile", "-File", str(script), "-Voice", "__list__"]).splitlines()
            self.assertTrue(voices, "An installed Windows voice is required for the native smoke test")
            selected = next((name for name in voices if "Huihui" in name), voices[0])
            voice = {"engine": "windows_sapi", "voice_id": selected.strip(), "rate": 0}
            voice["adapter_fingerprint"] = engine.voice_fingerprint(voice)
            job = {"id": str(uuid.uuid4()), "project_id": "native"}
            text = "这是一段角色声音测试。" if "Huihui" in selected else "This character keeps the same voice."
            result = engine.speech(job, [{"speaker_id": "lin", "text": text}], {"lin": voice})
            info = media.wav_info(result["path"])
            self.assertEqual(info["rate"], 24000)
            self.assertGreater(info["duration"], 0.3)
            altered = {**voice, "adapter_fingerprint": "different-model"}
            with self.assertRaisesRegex(ValueError, "voice engine/workflow changed"):
                engine.voice_line({"id": str(uuid.uuid4()), "project_id": "native"}, text, altered, 0)


if __name__ == "__main__":
    unittest.main()
