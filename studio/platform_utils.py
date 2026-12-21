"""Cross-platform helpers for macOS Apple Silicon (MPS), Windows (CUDA), and Linux."""
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def is_macos():
    return sys.platform == "darwin"


def is_windows():
    return os.name == "nt"


def is_apple_silicon():
    return is_macos() and platform.machine().lower() in {"arm64", "aarch64"}


def torch_device(torch_mod, prefer_mps=True):
    """Select the best available PyTorch accelerator: CUDA -> Apple Silicon MPS -> CPU."""
    if getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available():
        return "cuda"
    mps = getattr(getattr(torch_mod, "backends", None), "mps", None)
    if prefer_mps and mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def empty_torch_cache(torch_mod):
    """Release cached GPU memory on CUDA or Apple Silicon MPS without raising."""
    try:
        if getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
        elif hasattr(torch_mod, "mps") and hasattr(torch_mod.mps, "empty_cache"):
            mps = getattr(getattr(torch_mod, "backends", None), "mps", None)
            if mps is not None and mps.is_available():
                torch_mod.mps.empty_cache()
    except Exception:
        pass


def lora_runtime_defaults(platform_name=None, machine=None):
    """Choose safe LoRA training device/optimizer/dtype defaults for CUDA vs Apple Silicon MPS."""
    plat = (platform_name or sys.platform).lower()
    arch = (machine or platform.machine()).lower()
    if plat == "darwin":
        device = "mps" if arch in {"arm64", "aarch64"} else "cpu"
        # bitsandbytes adamw8bit and qfloat8 are CUDA-only; use standard adamw + fp16 on Apple Silicon.
        return {"device": device, "optimizer": "adamw", "dtype": "fp16", "quantize": False}
    return {"device": "cuda:0", "optimizer": "adamw8bit", "dtype": "bf16", "quantize": True}


_MACOS_FONTS = {
    "kaishu": [
        "/System/Library/Fonts/Supplemental/Kaiti.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
    ],
    "heiti": [
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
    ],
    "sans": [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ],
}

_WINDOWS_FONTS = {
    "kaishu": [r"C:\Windows\Fonts\simkai.ttf", r"C:\Windows\Fonts\msyh.ttc"],
    "heiti": [r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\msyh.ttc"],
    "sans": [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\arial.ttf"],
}

_LINUX_FONTS = {
    "kaishu": [
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ],
    "heiti": [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "sans": [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ],
}


def resolve_font(style="sans", config=None, fallback=None):
    """Return an existing font path for labels/titles across macOS, Windows, and Linux."""
    cfg = config or {}
    key_map = {"kaishu": "calligraphy_font", "heiti": "heiti_font", "sans": "label_font"}
    configured = cfg.get(key_map.get(style, "label_font"))
    if configured:
        return str(configured)
    candidates = (
        _WINDOWS_FONTS if is_windows() else _MACOS_FONTS if is_macos() else _LINUX_FONTS
    ).get(style, [])
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    if fallback:
        return str(fallback)
    return candidates[0] if candidates else ""


def default_comfy_desktop(config=None):
    """Return the ComfyUI Desktop app path for the current OS."""
    cfg = config or {}
    if cfg.get("comfy_desktop"):
        return Path(cfg["comfy_desktop"])
    if is_macos():
        for candidate in (
            Path("/Applications/ComfyUI.app"),
            Path.home() / "Applications" / "ComfyUI.app",
            Path("/Applications/Comfy Desktop.app"),
        ):
            if candidate.exists():
                return candidate
        return Path("/Applications/ComfyUI.app")
    if is_windows():
        return Path(r"C:\Program Files\Comfy Desktop\Comfy Desktop.exe")
    return Path("")


def launch_comfy_desktop(executable):
    """Start ComfyUI Desktop cleanly on macOS (.app via open -a) or Windows/Linux."""
    path = Path(executable)
    if is_macos() and path.suffix == ".app" and path.exists():
        subprocess.Popen(["open", "-a", str(path)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    if path.is_file():
        subprocess.Popen(
            [str(path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if is_windows() else 0,
        )
        return True
    return False


def list_macos_voices():
    """Return installed macOS `say` voice names (e.g. 'Tingting', 'Samantha', 'Daniel')."""
    if not is_macos() or not shutil.which("say"):
        return []
    out = subprocess.check_output(["say", "-v", "?"], text=True, errors="replace")
    voices = []
    for line in out.splitlines():
        name = line.split("  ", 1)[0].strip()
        if name:
            voices.append(name)
    return voices


def macos_say_to_wav(text, output_wav, voice_id="", rate=None, ffmpeg="ffmpeg"):
    """Synthesize speech using macOS native `say` and convert to 24 kHz 16-bit mono WAV."""
    if not is_macos() or not shutil.which("say"):
        raise ValueError("macos_say is only available on macOS with the built-in `say` utility.")
    out = Path(output_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    aiff = out.with_suffix(".aiff")
    cmd = ["say", "-o", str(aiff)]
    if voice_id:
        cmd.extend(["-v", str(voice_id)])
    if rate is not None and str(rate).strip() != "":
        # Convert Studio's relative rate (-10..10) into words-per-minute (120..240) if small.
        r = int(rate)
        wpm = max(90, min(320, 175 + r * 8)) if -15 <= r <= 15 else max(90, min(320, r))
        cmd.extend(["-r", str(wpm)])
    cmd.append(str(text))
    subprocess.run(cmd, check=True)
    try:
        if shutil.which("afconvert"):
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@24000", "-c", "1", str(aiff), str(out)], check=True)
        else:
            subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(aiff), "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(out)], check=True)
    finally:
        aiff.unlink(missing_ok=True)
    return str(out)
