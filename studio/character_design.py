"""Resumable, reference-conditioned character turnarounds and their shared sheet."""
import json
import copy
import uuid
import re
from PIL import Image, ImageOps
from studio.atomic_write import atomic_write_json
from . import media

VIEWS = ("full_body_front", "full_body_three_quarter", "full_body_profile", "full_body_back", "face_closeup")


def species_of(asset):
    explicit = asset.get("design_spec", {}).get("species", "").strip()
    if explicit:
        return explicit
    text = asset.get("description", "").lower()
    for species, pattern in (("dog", r"\bdog\b|\bcanine\b|狗|犬"), ("cat", r"\bcat\b|\bfeline\b|猫|貓"),
                             ("horse", r"\bhorse\b|马|馬"), ("bird", r"\bbird\b|鸟|鳥")):
        if re.search(pattern, text):
            return species
    return "human"


def generate(engine, job, asset, project, managed):
    if asset.get("form") == "shadow":
        from .shadow_design import generate as generate_shadow
        return generate_shadow(engine, job, asset, project, managed)
    directory = engine.directory(job)
    checkpoint = directory / "design_views.json"
    options = job["payload"]["options"]
    repair = options.get("assisted") is True
    previous = asset.get("candidate") or {}
    views = previous.get("views", [])[:] if repair and previous.get("handoff") else []
    if checkpoint.exists():
        views = json.loads(checkpoint.read_text(encoding="utf-8"))
    for item in views:
        media.verify(item)
    for role in VIEWS[len(views):]:
        child = {**job, "id": str(uuid.uuid5(uuid.UUID(job["id"]), role)), "image_size": [768, 1152]}
        # Every angle uses the same front anchor, never a chain of changing faces.
        refs = ([views[0]] if views else []) + asset["images"][:3]
        spec = asset.get("design_spec", {})
        species = species_of(asset)
        human = species.lower() in {"human", "person", "人", "人类", "人類"}
        form = asset.get("form", "standard")
        framing = ("Head and shoulders face portrait" if role == "face_closeup" else
                   "Full body, entire head and both feet visible, no cropping, neutral standing pose")
        if not human:
            framing = ("Tight animal head portrait, entire skull and ears visible, focus on muzzle, eyes and species-specific head anatomy" if role == "face_closeup" else
                       "Entire animal visible from ears to tail and every paw, natural species-appropriate stance, anatomically correct proportions")
        prompt = (f"Neutral character identity reference: {role.replace('_', ' ')}. {framing}. " +
                  ("Resting face, lips softly closed, level mouth corners, relaxed cheeks and eyelids. " if human else
                   "Relaxed animal resting expression, mouth naturally closed, species-correct muzzle, ears and eyes. ") +
                  f"One individual only, pure solid white (#FFFFFF) seamless background, even studio lighting. Character: {asset['name']}. "
                  f"Fixed facts: {asset['description']}. Design direction: {asset.get('design_notes', '')}. "
                  f"Face structure: {spec.get('face', '')}. Body proportions: {spec.get('body', '')}. "
                  f"Hair: {spec.get('hair', '')}. Fixed outfit: {spec.get('outfit', '')}. "
                  f"Reference rendering: {spec.get('rendering') or 'realistic photographic studio character reference'}. "
                  f"Design form: {form}. "
                  f"The only subject is one {species}. "
                  "Preserve species, age, head anatomy, body proportions, coat/hair markings, colors and specified accessories across all views. "
                  "Correct any reference expression to the neutral resting face. "
                  "Use the reference for identity only, not its expression, crop, pose or background. "
                  "Change camera angle and framing as specified. No text, collage, inset images or duplicate people.")
        if role == "face_closeup":
            prompt += " Tight portrait crop: head fills the image; exclude the full body, torso, legs and feet."
        if not human:
            prompt += (f" Animal-only identity sheet for one {species}. No humans, owner, handler, person holding a lead, "
                       "human face, human body, human hands, clothing or anthropomorphic posture. "
                       "Any collar or chain belongs to the animal and is visible without a handler. Do not substitute a human character for this animal.")
            if species.lower() in {"dog", "cat", "horse", "wolf", "犬", "狗", "猫", "貓", "狼"}:
                prompt += " Natural quadruped anatomy: four legs, four paws/hooves, species-correct tail; never standing upright on two legs."
        if form == "shadow":
            prompt += " This is the separately designed shadow form: a featureless dark silhouette with the specified body proportions on white, not a cast shadow on a floor."
        else:
            prompt += (" Show only the actual physical character in this design form, even when the story mentions shadows. "
                       "Keep hair strands, hairline, ears, neck, clothing edges and body outline clearly separated "
                       "against white with soft even frontal fill light. No shadow companion, shadow figure, "
                       "silhouette overlay, duplicate body, reflection, dark aura or merged hair-and-shadow shapes. "
                       "Do not include a shadow-form design in any view of this set.")
        prompt += " Requested changes: " + str(job["payload"]["options"].get("correction", ""))
        prompt += (" Background requirement overrides any setting in the story, shared style, reference images or requested changes: "
                   "pure solid white background only. Isolate the character and their specified worn clothing/accessories. "
                   "No scenery, room, landscape, furniture, decorative props, floor texture, horizon line, "
                   "background gradients, cast shadows or environmental reflections. Do not reproduce reference backgrounds.")
        prompt += (" Identity-reference expression requirement: calm neutral resting face, relaxed brows and cheeks, "
                   "lips gently closed, relaxed jaw. No smile, grin, laughter, visible teeth, frown, crying, anger, "
                   "surprise or exaggerated emotion, even if the story or reference shows emotion. "
                   "Keep the same neutral expression in every full-body angle and the face close-up. "
                   "These are neutral identity references, not acting or expression studies." if human else
                   " Animal identity reference: relaxed natural animal face, closed mouth and no exposed teeth, species-correct anatomy, never a human smile.")
        seed = (job["payload"]["options"].get("seed", 42) + VIEWS.index(role)) % (2**48)
        if repair:
            item = directed_view(engine, job, asset, role, prompt, refs, seed, managed, project)
            if "handoff" in item:
                return {**item,"views":views}
        else:
            item = managed(project["id"], engine.image(child, prompt, refs, seed=seed), "image")
        views.append({**item, "role": role})
        atomic_write_json(str(checkpoint), views)
    # The combined sheet consumes one reference slot in later shot generation.
    sheet = directory / "character_design_sheet.png"
    canvas = Image.new("RGB", (1152, 1152), "white")
    for index, item in enumerate(views):
        with Image.open(media.verify(item)) as source:
            tile = ImageOps.contain(source.convert("RGB"), (384, 576))
            canvas.paste(tile, ((index % 3) * 384 + (384-tile.width)//2,
                              (index // 3) * 576 + (576-tile.height)//2))
    canvas.save(sheet)
    return {**managed(project["id"], {"path": str(sheet)}, "image"),
            "role": "design_sheet", "views": views}


def directed_view(engine, job, asset, role, prompt, refs, seed, managed, project):
    from . import director
    options = job["payload"]["options"]
    local = options.get("local_only", True)
    previous = (asset.get("candidate") or {}).get("handoff") or {}
    imported = options.get("replacement") if previous.get("role")==role else None
    correction = previous.get("reason","") if role == previous.get("role") else ""
    model = options.get("selected_bundle")
    candidate, review = {}, {}
    for attempt in range(3):
        if attempt == 2 and local and hasattr(engine, "client"):
            available = director.models(engine)["image"]
            current = (model or engine.config["image"])["unet_name"]
            model = next((bundle for name,bundle in available.items() if name != current),model)
        worker = copy.copy(engine)
        if model:
            worker.config = {**engine.config, "image":{**engine.config["image"], **model}}
        render = director.child(job, role+str(attempt), "asset_image", asset["id"])
        render["image_size"] = [768,1152]
        try:
            if imported:
                candidate = imported
            else:
                instruction = prompt+"\nAddress these visual defects: "+correction if correction else prompt
                result = worker.image(render, instruction, refs, seed=(seed+attempt*101) % (2**48))
                candidate = managed(project["id"], result, "image")
            images = [("Identity reference",r) for r in refs]+[("Candidate "+role,candidate)]
            review = director.inspect(engine,director.child(job,"inspect"+role+str(attempt)),images,
                                      {"view":role,"requirements":prompt,"visible_cast":[asset["name"]]})
            if review["decision"]=="pass":
                return {**candidate,"director_review":review}
            correction = review["evidence"]+" "+review["correction"]
        except ValueError as error:
            correction = str(error)[:700]
            if "review" in correction.lower() or "vision model" in correction.lower():
                break
        if imported:
            break
    handoff = {"role":role,"reason":correction,"local_only":local}
    if not local:
        handoff["prompt"] = prompt+"\nMatch the supplied front reference where available. Deliver only this single view as a portrait PNG. "
        if review.get("correction"):
            handoff["prompt"] += "Visual correction: "+str(review["correction"])
    return {**candidate,"handoff":handoff}
