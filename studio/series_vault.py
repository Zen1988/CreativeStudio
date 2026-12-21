"""Shared Series / Universe Vault and Novel-to-Movie pre-production readiness tracker.

Allows an entire movie or multi-episode series to share permanent:
- Published Characters (multi-angle turnarounds + published LoRAs + locked Voice WAVs)
- Published Locations (5-angle views + published Location LoRAs)
- Published Props (images + Prop LoRAs)
- Shared Visual Style, World Continuity Rules, and Series OST Theme Palette
"""
import copy
import json
import re
import time
from pathlib import Path

from studio.atomic_write import atomic_write_json
from . import lora_training, media, ost_score, voice_casting


def _slug(text, fallback="series"):
    clean = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")[:48]
    return clean or fallback


def _vault_root(store_root):
    root = Path(store_root) / "series_vaults"
    root.mkdir(parents=True, exist_ok=True)
    return root


def list_vaults(store_root):
    """Return metadata summaries of all saved Series / Universe Vaults."""
    root = _vault_root(store_root)
    items = []
    for path in sorted(root.glob("*/vault.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        assets = doc.get("assets") or {}
        items.append({
            "id": doc["id"],
            "name": doc.get("name") or doc["id"],
            "updated_at": doc.get("updated_at", 0),
            "characters": sum(1 for a in assets.values() if a.get("kind") == "character"),
            "locations": sum(1 for a in assets.values() if a.get("kind") == "location"),
            "props": sum(1 for a in assets.values() if a.get("kind") == "prop"),
            "loras": sum(1 for a in assets.values() if a.get("active_lora")),
            "voices": sum(1 for a in assets.values() if ((a.get("approved") or {}).get("voice") or {}).get("approved")),
            "singing_models": sum(1 for a in assets.values() if a.get("singing_model")),
            "ost_themes": len(doc.get("ost_palette") or []),
        })
    return items


def _reimport_media_list(items, dest_root, kind):
    out = []
    for item in items or []:
        path = item.get("path")
        if path and Path(path).is_file():
            copied = media.import_file(dest_root, path, kind)
            out.append({**item, **copied})
        else:
            out.append(copy.deepcopy(item))
    return out


def _clone_asset_media(asset, dest_root):
    cloned = copy.deepcopy(asset)
    cloned["images"] = _reimport_media_list(cloned.get("images"), dest_root, "image")
    cloned["training_images"] = _reimport_media_list(cloned.get("training_images"), dest_root, "image")
    if cloned.get("approved"):
        cloned["approved"]["images"] = _reimport_media_list(cloned["approved"].get("images"), dest_root, "image")
        voice = cloned["approved"].get("voice")
        if voice and (voice.get("reference") or {}).get("path") and Path(voice["reference"]["path"]).is_file():
            voice["reference"] = {**voice["reference"], **media.import_file(dest_root, voice["reference"]["path"], "audio")}
    voice_top = cloned.get("voice")
    if isinstance(voice_top, dict) and (voice_top.get("reference") or {}).get("path") and Path(voice_top["reference"]["path"]).is_file():
        voice_top["reference"] = {**voice_top["reference"], **media.import_file(dest_root, voice_top["reference"]["path"], "audio")}
    if (cloned.get("voice_sample") or {}).get("path") and Path(cloned["voice_sample"]["path"]).is_file():
        cloned["voice_sample"] = {**cloned["voice_sample"], **media.import_file(dest_root, cloned["voice_sample"]["path"], "audio")}
    for holder in (cloned, cloned.get("approved") or {}):
        sm = holder.get("singing_model")
        if isinstance(sm, dict) and sm.get("reference_path") and Path(sm["reference_path"]).is_file():
            copied_ref = media.import_file(dest_root, sm["reference_path"], "audio")
            sm["reference_path"] = copied_ref["path"]
    cloned.pop("candidate", None)
    return cloned


def save_to_vault(store_root, project, series_id="", series_name=""):
    """Publish a project's locked characters, locations, props, LoRAs, voices, and OST into a shared Series Vault."""
    name = str(series_name or project.get("series_name") or project.get("title") or "Series").strip()[:120]
    sid = _slug(series_id or project.get("series_id") or name)
    vault_dir = _vault_root(store_root) / sid
    vault_dir.mkdir(parents=True, exist_ok=True)
    vault_file = vault_dir / "vault.json"
    vault = json.loads(vault_file.read_text(encoding="utf-8")) if vault_file.exists() else {
        "id": sid,
        "name": name,
        "style": "",
        "world_continuity": [],
        "assets": {},
        "ost_palette": [],
    }
    vault["name"] = name
    if project.get("style"):
        vault["style"] = project["style"]
    rules = list(vault.get("world_continuity") or [])
    seen_rules = {r.casefold() for r in rules}
    for rule in project.get("world_continuity") or []:
        if rule.casefold() not in seen_rules:
            rules.append(rule)
            seen_rules.add(rule.casefold())
    vault["world_continuity"] = rules[:40]

    saved_assets = []
    for key, asset in (project.get("assets") or {}).items():
        if not asset.get("approved"):
            continue
        vault["assets"][key] = _clone_asset_media(asset, vault_dir)
        saved_assets.append(asset["name"])

    # Copy OST theme audio files into the vault too.
    palette = ost_score.normalize_palette(vault.get("ost_palette") or [])
    by_id = {t["id"]: t for t in palette}
    for raw_t in ost_score.normalize_palette(project.get("ost_palette") or []):
        theme = copy.deepcopy(raw_t)
        if (theme.get("audio") or {}).get("path") and Path(theme["audio"]["path"]).is_file():
            theme["audio"] = {**theme["audio"], **media.import_file(vault_dir, theme["audio"]["path"], "audio")}
        by_id[theme["id"]] = theme
    vault["ost_palette"] = list(by_id.values())[:16]
    vault["updated_at"] = time.time()
    atomic_write_json(str(vault_file), vault)
    return {"series_id": sid, "name": name, "saved_assets": saved_assets, "ost_themes": len(vault["ost_palette"])}


def import_from_vault(store_root, project, project_root, series_id):
    """Import locked characters, locations, props, LoRAs, voices, and OST themes from a Series Vault into a project."""
    sid = _slug(series_id)
    vault_file = _vault_root(store_root) / sid / "vault.json"
    if not vault_file.is_file():
        raise ValueError(f"Series vault '{series_id}' was not found.")
    vault = json.loads(vault_file.read_text(encoding="utf-8"))
    imported_assets, imported_themes = [], []
    assets = project.setdefault("assets", {})
    for key, asset in (vault.get("assets") or {}).items():
        existing = assets.get(key)
        if existing and existing.get("approved"):
            continue  # Never overwrite an already-published asset in this episode.
        assets[key] = _clone_asset_media(asset, Path(project_root))
        imported_assets.append(asset["name"])

    if vault.get("style") and not str(project.get("style") or "").strip():
        project["style"] = vault["style"]
    rules = list(project.get("world_continuity") or [])
    seen_rules = {r.casefold() for r in rules}
    for rule in vault.get("world_continuity") or []:
        if rule.casefold() not in seen_rules:
            rules.append(rule)
            seen_rules.add(rule.casefold())
    if rules:
        project["world_continuity"] = rules[:40]

    palette = ost_score.normalize_palette(project.get("ost_palette") or [])
    by_id = {t["id"]: t for t in palette}
    for raw_t in ost_score.normalize_palette(vault.get("ost_palette") or []):
        if raw_t["id"] in by_id and (by_id[raw_t["id"]].get("audio") or {}).get("path"):
            continue
        theme = copy.deepcopy(raw_t)
        if (theme.get("audio") or {}).get("path") and Path(theme["audio"]["path"]).is_file():
            theme["audio"] = {**theme["audio"], **media.import_file(Path(project_root), theme["audio"]["path"], "audio")}
        by_id[theme["id"]] = theme
        imported_themes.append(theme["name"])
    project["ost_palette"] = list(by_id.values())[:16]
    project["series_id"] = vault["id"]
    project["series_name"] = vault.get("name") or vault["id"]
    if imported_assets:
        project["analyzed"] = True
    voice_casting.auto_cast_project(project)
    return {
        "series_id": vault["id"],
        "name": project["series_name"],
        "imported_assets": imported_assets,
        "imported_themes": imported_themes,
    }


def novel_readiness(project):
    """Compute a complete pre-production checklist for Novel -> Movie/Series readiness."""
    assets = project.get("assets") or {}
    chars = [a for a in assets.values() if a.get("kind") == "character" and a.get("form") != "shadow"]
    locs = [a for a in assets.values() if a.get("kind") == "location"]
    props = [a for a in assets.values() if a.get("kind") == "prop"]
    palette = project.get("ost_palette") or []
    chapters = (project.get("script") or {}).get("chapters") or []

    def lora_ready_count(items):
        return sum(1 for a in items if a.get("active_lora"))

    def lora_draftable_count(items):
        count = 0
        for a in items:
            if not a.get("approved"):
                continue
            draft = lora_training.auto_draft_dataset(a)
            if draft["ready_count"] >= draft["minimum_required"]:
                count += 1
        return count

    voices_locked = sum(1 for a in chars if ((a.get("approved") or {}).get("voice") or {}).get("approved"))
    ost_ready = sum(1 for t in palette if (t.get("audio") or {}).get("path"))
    return {
        "mode": project.get("mode", "dialogue"),
        "series_id": project.get("series_id", ""),
        "series_name": project.get("series_name", ""),
        "chapters": len(chapters),
        "active_chapter": (project.get("script") or {}).get("active_chapter", 1) if chapters else 1,
        "bible_expanded": bool(project.get("analyzed") and assets),
        "characters": {"total": len(chars), "published": sum(1 for a in chars if a.get("approved")),
                       "loras": lora_ready_count(chars), "lora_dataset_ready": lora_draftable_count(chars),
                       "voices_locked": voices_locked},
        "locations": {"total": len(locs), "published": sum(1 for a in locs if a.get("approved")),
                      "loras": lora_ready_count(locs), "lora_dataset_ready": lora_draftable_count(locs)},
        "props": {"total": len(props), "published": sum(1 for a in props if a.get("approved")),
                  "loras": lora_ready_count(props)},
        "ost": {"themes": len(palette), "with_audio": ost_ready},
        "scenes_planned": len(project.get("storyline") or project.get("shots") or []),
    }
