import json
import os
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from studio import lora_training, platform_utils
from studio.engine import LiveEngine


REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeCuda:
    def __init__(self, available=False):
        self._available = available
        self.cleared = False

    def is_available(self):
        return self._available

    def empty_cache(self):
        self.cleared = True


class FakeMpsBackend:
    def __init__(self, available=False):
        self._available = available

    def is_available(self):
        return self._available


class FakeMpsMod:
    def __init__(self):
        self.cleared = False

    def empty_cache(self):
        self.cleared = True


def make_fake_torch(cuda=False, mps=False):
    mod = types.SimpleNamespace()
    mod.cuda = FakeCuda(cuda)
    mod.backends = types.SimpleNamespace(mps=FakeMpsBackend(mps))
    mod.mps = FakeMpsMod()
    return mod


class MacOSSupportTests(unittest.TestCase):
    def test_torch_device_prefers_cuda_then_mps_then_cpu(self):
        self.assertEqual(platform_utils.torch_device(make_fake_torch(cuda=True, mps=True)), "cuda")
        self.assertEqual(platform_utils.torch_device(make_fake_torch(cuda=False, mps=True)), "mps")
        self.assertEqual(platform_utils.torch_device(make_fake_torch(cuda=False, mps=True), prefer_mps=False), "cpu")
        self.assertEqual(platform_utils.torch_device(make_fake_torch(cuda=False, mps=False)), "cpu")

    def test_empty_torch_cache_clears_active_backend(self):
        t_cuda = make_fake_torch(cuda=True, mps=False)
        platform_utils.empty_torch_cache(t_cuda)
        self.assertTrue(t_cuda.cuda.cleared)
        self.assertFalse(t_cuda.mps.cleared)

        t_mps = make_fake_torch(cuda=False, mps=True)
        platform_utils.empty_torch_cache(t_mps)
        self.assertFalse(t_mps.cuda.cleared)
        self.assertTrue(t_mps.mps.cleared)

    def test_lora_runtime_defaults_macos_vs_cuda(self):
        mac_arm = platform_utils.lora_runtime_defaults("darwin", "arm64")
        self.assertEqual(mac_arm, {"device": "mps", "optimizer": "adamw", "dtype": "fp16", "quantize": False})

        mac_intel = platform_utils.lora_runtime_defaults("darwin", "x86_64")
        self.assertEqual(mac_intel["device"], "cpu")
        self.assertFalse(mac_intel["quantize"])

        win = platform_utils.lora_runtime_defaults("win32", "AMD64")
        self.assertEqual(win, {"device": "cuda:0", "optimizer": "adamw8bit", "dtype": "bf16", "quantize": True})

    def test_lora_training_config_uses_mps_without_cuda_quantization_on_apple_silicon(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = {
                "kind": "character",
                "family": "flux2_klein_4b",
                "base_model": "/models/flux2",
                "trigger": "lin_hero",
                "steps": 200,
                "rank": 16,
                "resolution": 768,
            }
            with mock.patch.object(
                platform_utils,
                "lora_runtime_defaults",
                return_value={"device": "mps", "optimizer": "adamw", "dtype": "fp16", "quantize": False},
            ):
                built = lora_training.config_for(spec, root / "dataset", root / "out", "lin_v1")
            proc = built["config"]["process"][0]
            self.assertEqual(proc["device"], "mps")
            self.assertEqual(proc["train"]["optimizer"], "adamw")
            self.assertEqual(proc["train"]["dtype"], "fp16")
            self.assertNotIn("quantize", proc["model"])

    def test_resolve_font_honors_config_override_and_fallback(self):
        self.assertEqual(
            platform_utils.resolve_font("sans", {"label_font": "/custom/font.ttc"}),
            "/custom/font.ttc",
        )
        self.assertEqual(
            platform_utils.resolve_font("kaishu", {"calligraphy_font": "/custom/kai.ttc"}),
            "/custom/kai.ttc",
        )
        resolved = platform_utils.resolve_font("sans", {}, fallback="/fallback/font.ttf")
        self.assertTrue(bool(resolved))

    def test_default_comfy_desktop_on_macos(self):
        self.assertEqual(
            platform_utils.default_comfy_desktop({"comfy_desktop": "/Users/me/ComfyUI.app"}),
            Path("/Users/me/ComfyUI.app"),
        )
        with mock.patch.object(platform_utils, "is_macos", return_value=True):
            path = platform_utils.default_comfy_desktop({})
            self.assertTrue(str(path).endswith(".app"))

    def test_engine_voice_fingerprint_distinguishes_macos_say_from_windows_sapi(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng = LiveEngine(Path(tmp), {})
            mac_fp = eng.voice_fingerprint({"engine": "macos_say"})
            win_fp = eng.voice_fingerprint({"engine": "windows_sapi"})
            self.assertEqual(len(mac_fp), 64)
            self.assertNotEqual(mac_fp, win_fp)

    def test_macos_config_template_and_launchers_valid(self):
        cfg_path = REPO_ROOT / "studio" / "config.macos.example.json"
        self.assertTrue(cfg_path.is_file())
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["comfy_desktop"], "/Applications/ComfyUI.app")
        self.assertEqual(cfg["llm_gpu_layers"], -1)
        self.assertEqual(cfg["image_quality"]["gpu_layers"], -1)
        self.assertIn("PingFang", cfg["label_font"])

        for script in (REPO_ROOT / "studio" / "launch.sh", REPO_ROOT / "Start Creative Studio.command"):
            self.assertTrue(script.is_file(), f"Missing launcher: {script}")
            self.assertTrue(os.access(script, os.X_OK), f"Launcher not executable: {script}")
            check = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(check.returncode, 0, f"bash -n failed for {script}: {check.stderr}")

        app_js = (REPO_ROOT / "studio" / "web" / "app.js").read_text(encoding="utf-8")
        self.assertIn('value="macos_say"', app_js)


if __name__ == "__main__":
    unittest.main()
