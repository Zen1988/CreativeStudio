"""Resumable location coverage anchored to one establishing view."""
import json
import uuid
from PIL import Image, ImageOps
from studio.atomic_write import atomic_write_json
from . import media

VIEWS = ("establishing_wide", "reverse_view", "left_side", "right_side")
LORA_VIEWS = VIEWS + ("detail_angle",)


def generate(engine, job, asset, project, managed):
    directory = engine.directory(job)
    checkpoint = directory / "location_views.json"
    views = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else []
    for item in views:
        media.verify(item)
    spec = asset.get("design_spec", {})
    options = job["payload"]["options"]
    target_views = LORA_VIEWS if options.get("lora_pack") else VIEWS
    for role in target_views[len(views):]:
        child = {**job, "id": str(uuid.uuid5(uuid.UUID(job["id"]), role)), "image_size": [1152, 768]}
        refs = ([views[0]] if views else []) + asset["images"][:3]
        detail_hint = (
            "Medium close-up architectural detail of the key landmark, surfaces, doors/windows and textures from the same space. "
            if role == "detail_angle" else ""
        )
        prompt = (f"Location design reference: {role.replace('_', ' ')}. One uninterrupted view of the same location. {detail_hint}"
                  f"Place: {asset['name']}. Fixed facts: {asset['description']}. Design direction: {asset.get('design_notes', '')}. "
                  f"Layout: {spec.get('layout', '')}. Fixed landmarks: {spec.get('landmarks', '')}. "
                  f"Materials and colors: {spec.get('materials', '')}. Lighting/time/weather: {spec.get('lighting', '')}. "
                  f"Entrances and paths: {spec.get('access', '')}. Visual treatment: {project['style']}. "
                  "Use the establishing reference as the spatial anchor. Keep identical architecture, building dimensions, "
                  "door and window placement, furniture, terrain, paths, landmark positions, materials, colors, weather "
                  "and lighting. Move only the camera to the requested view; do not redesign or mirror the place. "
                  "Reverse means the camera looks back from the opposite side of the same space. "
                  "No people, characters, silhouettes, text, labels, collage or inset panels. "
                  "Show the actual environment, not a white studio backdrop.")
        prompt += " Requested changes: " + str(options.get("correction", ""))
        seed = (options.get("seed", 42) + target_views.index(role)) % (2**48)
        item = managed(project["id"], engine.image(child, prompt, refs, seed=seed), "image")
        views.append({**item, "role": role})
        atomic_write_json(str(checkpoint), views)
    cols = 3 if len(views) > 4 else 2
    tile_w, tile_h = (512, 384) if cols == 3 else (768, 512)
    canvas = Image.new("RGB", (cols * tile_w, 2 * tile_h), "white")
    for index, item in enumerate(views):
        with Image.open(media.verify(item)) as source:
            tile = ImageOps.contain(source.convert("RGB"), (tile_w, tile_h))
            canvas.paste(tile, ((index % cols) * tile_w + (tile_w - tile.width) // 2, (index // cols) * tile_h + (tile_h - tile.height) // 2))
    sheet = directory / "location_design_sheet.png"
    canvas.save(sheet)
    return {**managed(project["id"], {"path": str(sheet)}, "image"), "role": "design_sheet", "views": views}
