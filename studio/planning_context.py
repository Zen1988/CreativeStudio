"""Send creative facts to the planner, not storage and workflow metadata."""
import copy


class PlanningOverflow(ValueError):
    """A preflight decision, never a partial model answer."""

    def __init__(self, result):
        self.limit = result["context_max"]
        super().__init__(f"Planning requires {result['required']:,} tokens including the reply. "
                         f"The available context is {self.limit:,} tokens.")


def read_reply(result):
    if result.get("needs_split"):
        raise PlanningOverflow(result)
    return result


def sample(values, limit):
    if not isinstance(values, list):
        return []
    if len(values) <= limit:
        return copy.deepcopy(values)
    return [copy.deepcopy(values[round(i*(len(values)-1)/(limit-1))]) for i in range(limit)]


def music_summary(music):
    result = {key: copy.deepcopy(music[key]) for key in
              ("source", "lyrics", "lyrics_applicable", "generation_prompt") if key in music}
    analysis = (music.get("prepared") or {}).get("analysis") or {}
    if analysis:
        result["analysis"] = {key: copy.deepcopy(analysis[key]) for key in
                              ("duration", "bpm_estimate", "confidence") if key in analysis}
        result["analysis"]["sampled_beat_times"] = sample(analysis.get("beat_times"), 48)
        result["analysis"]["sampled_energy"] = sample(analysis.get("energy"), 24)
        result["analysis"]["sampling_note"] = "Evenly sampled original measurements, not all beats; no inferred lyric alignment."
    mapping = music.get("alignment") or {}
    if mapping.get("approved"):
        result["timed_lyrics"] = [{key: row[key] for key in ("id", "text", "start", "end")} for row in mapping["lines"]]
        result["song_sections"] = [{key: row[key] for key in ("id", "label", "start", "end", "source")} for row in mapping.get("sections",[])]
        result["vocal_segments"] = [{key: row[key] for key in ("start", "end")} for row in mapping.get("vocal_segments",[])]
        result["timing_source"] = "Human-reviewed vocal-stem alignment of supplied lyrics. Use these timestamps, not uniform lyric spacing."
    return result


def plan_context(project, capabilities):
    assets = {}
    for key, asset in project["assets"].items():
        approved = asset.get("approved") or {}
        brief = {field: copy.deepcopy(approved[field]) for field in
                 ("id", "kind", "name", "description", "design_notes", "design_spec", "identity_id", "form", "version", "clarifications") if approved.get(field) is not None}
        images = approved.get("images", [])
        brief["reference_views"] = [item.get("role", "main") for item in images]
        brief["reference_slots"] = 1 if images else 0
        voice = approved.get("voice") or {}
        brief["voice"] = {field: copy.deepcopy(voice[field]) for field in
                          ("voice_id", "language", "approved") if field in voice}
        assets[key] = brief
    direction = {"film_direction":project["film_direction"]} if project.get("film_direction") else {}
    extra = {}
    script = project.get("script") or {}
    chapters = script.get("chapters") or []
    if chapters:
        active_idx = max(1, min(len(chapters), int(script.get("active_chapter", 1))))
        chapter = chapters[active_idx - 1]
        extra["active_chapter"] = {
            "index": chapter["index"],
            "total_chapters": len(chapters),
            "title": chapter["title"],
            "text": chapter["text"],
        }
    if project.get("chapter_handoff"):
        from . import scene_blueprint
        handoff = scene_blueprint.format_handoff_context(project["chapter_handoff"])
        if handoff:
            extra["previous_chapter_continuity"] = handoff
    return {**direction, **extra, "story": project["story"], "mode": project["mode"], "answers": copy.deepcopy(project["answers"]),
            "assets": assets, "style": project["style"], "music": music_summary(project["music"]),
            "capabilities": copy.deepcopy(capabilities)}
