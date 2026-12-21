"""Isolated prop references with optional deterministic, editable label lettering."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from . import media


def label_box(value):
    try:
        x, y, width, height = [float(part.strip()) for part in value.split(",")]
    except (ValueError, AttributeError) as exc:
        raise ValueError("Label box must be x,y,width,height as fractions of the image.") from exc
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < width <= 1-x and 0 < height <= 1-y):
        raise ValueError("Label box must fit entirely within the image (values 0–1).")
    return x, y, width, height


def render_label(source, target, text, box, font_path):
    """Use exact Unicode text, never model-generated glyphs, on an opaque label."""
    if not Path(font_path).is_file():
        raise ValueError("A font supporting your label language is required. Configure label_font in Studio settings.")
    with Image.open(source) as original:
        image = original.convert("RGB")
    x, y, width, height = label_box(box)
    left, top = round(x*image.width), round(y*image.height)
    right, bottom = round((x+width)*image.width), round((y+height)*image.height)
    draw = ImageDraw.Draw(image)
    padding = max(4, round(min(right-left, bottom-top)*.12))
    max_width, max_height = right-left-2*padding, bottom-top-2*padding
    if min(max_width, max_height) < 8:
        raise ValueError("The label box is too small to render readable text.")
    for size in range(min(256, max_height), 7, -1):
        font = ImageFont.truetype(str(font_path), size)
        bounds = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=4)
        if bounds[2]-bounds[0] <= max_width and bounds[3]-bounds[1] <= max_height:
            break
    else:
        raise ValueError("Exact label text does not fit. Enlarge the label box or shorten the text.")
    draw.rectangle((left, top, right, bottom), fill="#e8dfc3", outline="#57472f", width=max(1, image.width//512))
    position = ((left+right-(bounds[2]-bounds[0]))/2-bounds[0], (top+bottom-(bounds[3]-bounds[1]))/2-bounds[1])
    draw.multiline_text(position, text, font=font, fill="#211b16", align="center", spacing=4)
    image.save(target)


def generate(engine, job, asset, project, managed):
    spec = asset.get("design_spec") or {}
    text = spec.get("exact_text", "").strip()
    box = spec.get("label_box") or "0.25,0.18,0.5,0.16"
    if text:
        label_box(box)
    refs = asset["images"][:1] if job["payload"]["options"].get("use_references", True) else []
    notes = asset.get("design_notes", "") if not text else ""
    prompt = (f"Isolated object design reference, one prop only: {asset['name']}. "
              f"Physical object: {asset['description']}. Physical design notes: {notes}. "
              "Entire object visible, centered, on seamless pure white background, soft even studio lighting. "
              "No people, hands, character portraits, photographs, faces, portrait illustrations, scenery, room, "
              "tabletop setting, rain, fog, cast shadows, text, letters, numbers, symbols, logos, watermarks or collage. "
              "If supplied, use references only for object shape, construction and material; replace their lettering "
              "and artwork with clean blank surfaces. Do not copy reference backgrounds or portrait illustrations.")
    if text:
        prompt += (f" Front-facing, flat-on cover/product view with minimal perspective. "
                   f"Leave a clean EMPTY rectangular paper label area at normalized image coordinates x,y,width,height={box}. "
                   "The label must be completely blank; lettering is added separately. No decorative picture on the cover.")
    prompt += " Requested physical changes: " + str(job["payload"]["options"].get("correction", ""))
    result = engine.image({**job, "image_size": [1024, 1024]}, prompt, refs,
                          seed=job["payload"]["options"].get("seed", 42))
    if text:
        directory = engine.directory(job)
        target = directory / "labelled.png"
        from . import platform_utils
        config = getattr(engine, "config", {})
        font = platform_utils.resolve_font("sans", config)
        render_label(result["path"], target, text, box, font)
        result = {**result, "path": str(target), "exact_text": text, "label_box": box,
                  "text_method": "font_composite", "unlettered_path": result["path"]}
    return managed(project["id"], result, "image")
