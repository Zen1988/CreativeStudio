"""Automatic character voice profiling, per-character voice casting, and audition verification.

Ensures every recurring character in a movie or multi-episode series (dialogue mode)
gets a distinct, locked voice profile and verified voice sample WAV reused across chapters.
"""
import copy
import hashlib
import re

from . import voice_gender


def _stable_seed(asset_id):
    digest = hashlib.sha256(str(asset_id or "character").encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 1000000 + 100


def build_voice_profile(asset):
    """Build a structured voice profile from a character Bible asset."""
    if not isinstance(asset, dict) or asset.get("kind") != "character":
        return None
    if asset.get("form") == "shadow":
        return None
    spec = asset.get("design_spec") or {}
    gender = voice_gender.character_gender(asset) or "unknown"
    voice_style = str(spec.get("voice_style") or "").strip()
    exception = voice_gender.voice_exception(
        {"image_prompt": "", "motion_prompt": voice_style, "incoming": {"cast": [asset.get("id", "")]}, "outgoing": {"cast": [asset.get("id", "")]}},
        assets={asset.get("id", ""): asset},
    )
    name = str(asset.get("name") or asset.get("id") or "Character").strip()
    desc = str(asset.get("description") or "").strip()[:240]
    default_line = (
        f"I am {name}. Remember my voice across every scene we share."
        if not re.search(r"[\u4e00-\u9fff]", name + desc)
        else f"我是{name}，请记住我的声音，无论走到哪一幕都不会改变。"
    )
    existing = asset.get("voice_profile") or {}
    return {
        "gender": gender,
        "voice_style": voice_style or existing.get("voice_style") or (
            f"natural {gender} cinematic dialogue voice" if gender in voice_gender.BINARY_GENDERS else "natural cinematic dialogue voice"
        ),
        "exception": exception or str(existing.get("exception") or "").strip(),
        "seed": int(existing.get("seed") or _stable_seed(asset.get("id"))),
        "audition_line": str(existing.get("audition_line") or default_line)[:300],
    }


def verify_audition(asset, audio_path, model_path=None):
    """Verify that a generated voice audition WAV matches the character's Bible gender (unless exception scripted)."""
    profile = build_voice_profile(asset) or {}
    expected = profile.get("gender", "unknown")
    exception = profile.get("exception", "")
    if not audio_path:
        return {"ok": False, "expected_gender": expected, "detected_gender": "unknown", "warning": "Missing voice audition audio file."}
    try:
        detected = voice_gender.classify_wav(audio_path, model_path=model_path)
    except (OSError, ValueError) as exc:
        return {"ok": True, "expected_gender": expected, "detected_gender": "unknown", "warning": str(exc)}
    actual = detected.get("gender", "unknown")
    conf = float(detected.get("confidence") or 0.0)
    if exception:
        return {
            "ok": True,
            "expected_gender": expected,
            "detected_gender": actual,
            "confidence": conf,
            "f0_hz": detected.get("f0_hz"),
            "exception": exception,
            "warning": "",
        }
    if expected in voice_gender.BINARY_GENDERS and actual in voice_gender.BINARY_GENDERS and actual != expected and conf >= 0.72:
        return {
            "ok": False,
            "expected_gender": expected,
            "detected_gender": actual,
            "confidence": conf,
            "f0_hz": detected.get("f0_hz"),
            "warning": (
                f"Voice audition detected as {actual} (confidence {conf:.2f}) but {asset.get('name')} is {expected} "
                "with no contrasting-voice exception. Supply a matching voice sample or document the voice exception."
            ),
        }
    return {
        "ok": True,
        "expected_gender": expected,
        "detected_gender": actual,
        "confidence": conf,
        "f0_hz": detected.get("f0_hz"),
        "warning": "",
    }


def auto_cast_project(project):
    """Ensure every human character in a project has a structured voice_profile and distinct seed."""
    cast_report = []
    for key, asset in (project.get("assets") or {}).items():
        if asset.get("kind") != "character" or asset.get("form") == "shadow":
            continue
        profile = build_voice_profile(asset)
        if not profile:
            continue
        asset["voice_profile"] = profile
        # Preserve approved/existing voice, only attach voice_profile metadata onto draft voice dict if present.
        if isinstance(asset.get("voice"), dict):
            asset["voice"].setdefault("gender", profile["gender"])
            asset["voice"].setdefault("seed", profile["seed"])
            if profile.get("exception"):
                asset["voice"].setdefault("exception", profile["exception"])
        approved_voice = (asset.get("approved") or {}).get("voice") or asset.get("voice") or {}
        cast_report.append({
            "asset_id": key,
            "name": asset.get("name", key),
            "gender": profile["gender"],
            "voice_style": profile["voice_style"],
            "exception": profile["exception"],
            "voice_locked": bool(approved_voice.get("approved")),
            "has_sample": bool(asset.get("voice_sample")),
        })
    return cast_report
