"""Shadow forms use full silhouettes, never the animal portrait template."""
import json
import uuid
from PIL import Image, ImageOps
from studio.atomic_write import atomic_write_json
from . import media
from .character_design import species_of

VIEWS = ("silhouette_front", "silhouette_three_quarter", "silhouette_profile", "silhouette_back")


def generate(engine, job, asset, project, managed):
    directory = engine.directory(job)
    checkpoint = directory / "shadow_views.json"
    views = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else []
    for item in views:
        media.verify(item)
    spec = asset.get("design_spec") or {}
    species = species_of(asset)
    for role in VIEWS[len(views):]:
        child = {**job, "id": str(uuid.uuid5(uuid.UUID(job["id"]), role)), "image_size": [1152, 768]}
        refs = ([views[0]] if views else []) + asset["images"][:3]
        prompt = (f"Full-body {species}-shaped SHADOW SILHOUETTE design, {role.replace('_', ' ')} view. "
                  "A single continuous solid black shape on pure white (#FFFFFF). "
                  f"Design: {asset['name']}. Shape description: {asset['description']}. "
                  f"Body outline and proportions: {spec.get('body', '')}. Shape direction: {asset.get('design_notes', '')}. "
                  "Frame the ENTIRE silhouette from ear tips through body and legs to feet and tail tip, with white margin. "
                  "The head is only a small part of the complete body outline. Flat filled black interior, crisp readable outer contour. "
                  "This is the shadow entity itself, isolated as its own design, not a real animal casting a shadow. "
                  "Preserve the same outline proportions, ear shape, limbs and tail across views; change only viewpoint. "
                  "No visible eyes, eye glow, nose detail, mouth, teeth, facial markings, fur texture, realistic face, "
                  "head portrait, wolf-head logo, mask, grey shading, internal highlights, 3D surface lighting, "
                  "human, handler, normal animal alongside it, scenery, floor, wall, cast shadow, text, labels or collage.")
        if species.lower() in {"wolf", "dog", "cat", "horse", "狼", "狗", "犬", "猫", "貓"}:
            prompt += " Complete quadruped silhouette: long torso, four legs reaching the ground, paws, pointed ears and a visible tail; not a floating head."
        prompt += " Requested silhouette changes: " + str(job["payload"]["options"].get("correction", ""))
        seed = (job["payload"]["options"].get("seed", 42) + VIEWS.index(role)) % (2**48)
        item = managed(project["id"], engine.image(child, prompt, refs, seed=seed), "image")
        views.append({**item, "role": role})
        atomic_write_json(str(checkpoint), views)
    canvas = Image.new("RGB", (1536, 1024), "white")
    for index, item in enumerate(views):
        with Image.open(media.verify(item)) as source:
            tile = ImageOps.contain(source.convert("RGB"), (768, 512))
            canvas.paste(tile, ((index % 2)*768+(768-tile.width)//2, (index//2)*512+(512-tile.height)//2))
    sheet = directory / "shadow_design_sheet.png"
    canvas.save(sheet)
    return {**managed(project["id"], {"path": str(sheet)}, "image"), "role": "design_sheet", "views": views}
