"""Canonical supplied lyrics, timed alignment review and music-aware shot slots."""
import copy
import hashlib
import math
import re
import unicodedata
from difflib import SequenceMatcher
from . import contracts, voice_gender

TIME = re.compile(r"^\[?(?:(\d+):)?(\d{1,2}):(\d{2}(?:\.\d+)?)\]?(.*)$")


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def acoustic_anchors(lines, segments):
    """Monotonic text matches to acoustically transcribed word spans, not timing interpolation."""
    digits = str.maketrans("0123456789〇", "零一二三四五六七八九零")
    try:
        from opencc import OpenCC
        converter = OpenCC("t2s")
        key = lambda text: normalized(converter.convert(text)).translate(digits)
    except ImportError:
        key = lambda text: normalized(text).translate(digits)
    words = [word for segment in segments for word in segment.get("words",[])]
    observed, spans = "", []
    for word in words:
        text = key(word.get("word", ""))
        observed += text
        spans.extend([word]*len(text))
    target = "".join(key(line["text"]) for line in lines)
    matched = {}
    for block in SequenceMatcher(None,target,observed,autojunk=False).get_matching_blocks():
        if block.size>=2:
            matched.update({block.a+i:block.b+i for i in range(block.size)})
    result,cursor = {},0
    for line in lines:
        length = len(key(line["text"]))
        positions = [matched[i] for i in range(cursor,cursor+length) if i in matched]
        if len(positions)>=min(length,max(2,math.ceil(length*.35))):
            first,last = spans[min(positions)],spans[max(positions)]
            if float(last["end"])-float(first["start"])>.3:
                result[line["id"]] = {"start":float(first["start"]),"end":float(last["end"]),
                    "matched_fraction":round(len(positions)/max(1,length),3)}
                if line["id"] == lines[-1]["id"] and length<=4:
                    repeats=[word for word in words if key(word.get("word", ""))==key(line["text"]) and
                             float(last["end"])<=float(word["end"])<=float(last["end"])+8]
                    if repeats:
                        result[line["id"]]["end"] = max(float(word["end"]) for word in repeats)
        cursor += length
    return result


def parse_lyrics(text):
    lines, block, pending, label = [], 0, None, ""
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            if lines and lines[-1]["block"] == block:
                block += 1
            continue
        match = TIME.match(raw)
        if match:
            pending = int(match[1] or 0)*3600+int(match[2])*60+float(match[3])
            raw = match[4].strip()
            if lines and lines[-1]["block"] == block:
                block += 1
            if not raw:
                continue
        if raw.startswith("[") and raw.endswith("]"):
            label = raw[1:-1].strip()
            if lines and lines[-1]["block"] == block:
                block += 1
            continue
        lines.append({"id": f"lyric_{len(lines)+1:03d}", "text": raw, "block": block,
                      "section_hint": label, "anchor": pending})
        pending = None
    if not lines:
        raise ValueError("Supply lyric lines before running lyric alignment.")
    anchors = [line["anchor"] for line in lines if line["anchor"] is not None]
    if any(b <= a for a,b in zip(anchors, anchors[1:])):
        raise ValueError("Supplied lyric timestamps must increase in song order.")
    return lines


def alignment_windows(lines, duration):
    starts = [(0, lines[0].get("anchor") or 0.0)]
    starts += [(index, line["anchor"]) for index,line in enumerate(lines) if index and line.get("anchor") is not None]
    if any(time < 0 or time >= duration for _,time in starts):
        raise ValueError("A supplied lyric timestamp is outside the music duration.")
    windows = []
    for n,(index,start) in enumerate(starts):
        end_index, end = starts[n+1] if n+1<len(starts) else (len(lines),duration)
        windows.append({"start": start, "end": end, "lines": lines[index:end_index]})
    return windows


def align_lines(original, segments, offset=0):
    """Keep supplied text unchanged; map original lines to aligned word spans."""
    if len(segments) == len(original) and all(normalized(segment.get("text", ""))==normalized(line["text"]) for line,segment in zip(original,segments)):
        mapped = segments
    else:
        words = [word for segment in segments for word in segment.get("words", [])]
        given = "".join(normalized(line["text"]) for line in original)
        observed = "".join(normalized(word.get("word", "")) for word in words)
        if given != observed:
            raise ValueError("Forced alignment did not preserve every supplied lyric line. No evenly spaced fallback was substituted.")
        mapped, cursor, positions = [], 0, []
        for word in words:
            length = len(normalized(word.get("word", "")))
            positions.append((cursor,cursor+length,word))
            cursor += length
        cursor = 0
        for line in original:
            stop = cursor+len(normalized(line["text"]))
            selected = [word for start,end,word in positions if start<stop and end>cursor]
            if not selected:
                raise ValueError("An input lyric line has no aligned words; review the audio and supplied lyrics.")
            mapped.append({"start": selected[0]["start"], "end": selected[-1]["end"], "words": selected})
            cursor = stop
    rows = []
    for original,segment in zip(original,mapped):
        words = segment.get("words", [])
        start = float(segment.get("start", words[0]["start"] if words else 0))+offset
        end = float(segment.get("end", words[-1]["end"] if words else 0))+offset
        probabilities = [w["probability"] for w in words if isinstance(w.get("probability"), (float,int))]
        flags = []
        if end <= start:
            flags.append("zero_duration")
        elif len(normalized(original["text"]))/max(.01,end-start)>18:
            flags.append("collapsed_lyric_timing")
        if probabilities and sum(probabilities)/len(probabilities)<.3:
            flags.append("low_word_probability")
        rows.append({**copy.deepcopy(original), "start": round(start,3), "end": round(end,3),
                     "review_flags": flags, "source": "vocal_stem_forced_alignment",
                     "words": [{"text": w.get("word", ""), "start": round(float(w["start"])+offset,3),
                                "end": round(float(w["end"])+offset,3), "probability": w.get("probability")} for w in words]})
    return rows


def sections_from_lines(lines, duration, vocals):
    groups = []
    for line in lines:
        if not groups or groups[-1]["block"] != line["block"]:
            groups.append({"block": line["block"], "lines": []})
        groups[-1]["lines"].append(line)
    keys = ["|".join(normalized(line["text"]) for line in group["lines"]) for group in groups]
    repeated = {key for key in keys if keys.count(key)>1}
    sections, verses, choruses = [], 0, 0
    if lines and lines[0]["start"]>=2:
        sections.append({"id":"section_intro","label":"Intro candidate","start":0,"end":lines[0]["start"],
                         "source":"before_first_aligned_lyric","lyric_ids":[]})
    for index,group in enumerate(groups):
        first,last = group["lines"][0],group["lines"][-1]
        if first.get("section_hint"):
            label, source = first["section_hint"], "supplied_section_label"
        elif keys[index] in repeated:
            choruses += 1
            label, source = f"Chorus {choruses}", "repeated_lyric_block_candidate"
        elif len(group["lines"]) <= 2 and index+1<len(groups) and keys[index+1] in repeated:
            label, source = "Pre-chorus", "lyric_structure_candidate"
        else:
            verses += 1
            label, source = f"Verse / bridge {verses}", "lyric_structure_candidate"
        sections.append({"id": f"section_{len(sections)+1:03d}", "label": label, "start": first["start"],
                         "end": max(last["end"],first["start"]+.01), "source": source,
                         "lyric_ids": [line["id"] for line in group["lines"]]})
    # Instrumental candidates come from the separated vocal stem, not gaps in text.
    cursor = 0.0
    for segment in sorted(vocals,key=lambda item:item["start"])+[{"start": duration,"end": duration}]:
        if segment["start"]-cursor >= 2:
            label = "Intro · instrumental candidate" if cursor == 0 else "Outro · instrumental candidate" if segment["start"]==duration else "Instrumental break candidate"
            sections.append({"id": f"section_{len(sections)+1:03d}", "label": label, "start": round(cursor,3),
                             "end": round(segment["start"],3), "source": "separated_vocal_activity", "lyric_ids": []})
        cursor = max(cursor,segment["end"])
    if lines and duration-lines[-1]["end"]>=2:
        sections.append({"id":"section_outro","label":"Outro candidate","start":lines[-1]["end"],"end":duration,
                         "source":"after_last_aligned_lyric","lyric_ids":[]})
    return sorted(sections,key=lambda row:(row["start"],row["end"]))


def signature(mapping):
    if not mapping:
        return None
    return contracts.digest({key: mapping.get(key) for key in ("audio_sha256", "lyrics_sha256", "lines", "sections", "vocal_segments")})


def require_approved(project, planned=False):
    if project["mode"] != "music" or not project["music"].get("lyrics_applicable"):
        return
    mapping = project["music"].get("alignment") or {}
    lyrics_hash = hashlib.sha256(project["music"].get("lyrics", "").encode()).hexdigest()
    source = project["music"].get("input") or project["music"].get("prepared") or {}
    if not mapping.get("approved") or mapping.get("lyrics_sha256") != lyrics_hash or (source.get("sha256") and source["sha256"] != mapping.get("audio_sha256")):
        raise ValueError("Analyze vocals and align the supplied lyrics, then review and approve the song map before planning.")
    if planned and project.get("storyline_music_map") != signature(mapping):
        raise ValueError("This storyline predates the approved song timing. Replan the storyline using the song map; the current plot is retained in history.")


def validate(mapping, duration):
    value = copy.deepcopy(mapping)
    seen, previous = set(), -1.0
    for line in value.get("lines", []):
        if line["id"] in seen or not isinstance(line.get("text"),str):
            raise ValueError("Lyric IDs must be unique and keep the supplied text.")
        seen.add(line["id"])
        start,end = float(line["start"]),float(line["end"])
        if not (math.isfinite(start) and math.isfinite(end) and 0<=start<end<=duration+.05 and start>=previous):
            raise ValueError(f"Review timing for {line['id']}: line times must increase and fit within the music.")
        if "vocal_gender" in line and line["vocal_gender"] is not None:
            line["vocal_gender"] = voice_gender.normalize_gender(line["vocal_gender"])
        previous = start
    if not seen:
        raise ValueError("The alignment has no timed lyric lines.")
    for section in value.get("sections", []):
        if not str(section.get("label", "")).strip() or not 0<=float(section["start"])<float(section["end"])<=duration+.05:
            raise ValueError("Song sections need a label and valid start/end timestamps.")
    return value


def timed_slots(project):
    mapping = project["music"].get("alignment")
    if not mapping or not mapping.get("approved"):
        return None
    duration = float(project["music"]["prepared"]["analysis"]["duration"])
    total = round(duration*24)
    candidates = {0:100,total:100}
    for row in mapping["lines"]:
        frame=round(row["start"]*24)
        candidates[frame]=max(candidates.get(frame,0),90 if row.get("anchor") is not None else 80)
    for section in mapping.get("sections", []):
        for frame in (round(section["start"]*24),round(section["end"]*24)):
            candidates[frame]=max(candidates.get(frame,0),60)
    boundaries = [0]
    for value in sorted(candidates):
        if value-boundaries[-1] >= 24 and total-value >= 24:
            boundaries.append(value)
        elif len(boundaries)>1 and 0<value-boundaries[-1]<24 and candidates[value]>candidates[boundaries[-1]] and value-boundaries[-2]>=24 and total-value>=24:
            boundaries[-1]=value  # A nearby section end must not displace a supplied cue/lyric onset.
    if total-boundaries[-1]<24 and len(boundaries)>1:
        boundaries.pop()
    boundaries.append(total)
    cuts = [0]
    beat_frames = [round(float(time)*24) for time in project["music"]["prepared"]["analysis"].get("beat_times",[])]
    for stop in boundaries[1:]:
        while stop-cuts[-1]>192:
            low,high = cuts[-1]+24,min(cuts[-1]+192,stop-24)
            target = min(cuts[-1]+144,high)
            possible = [beat for beat in beat_frames if low<=beat<=high]
            cuts.append(min(possible,key=lambda x:abs(x-target)) if possible else target)
        cuts.append(stop)
    if len(cuts)-1>160:
        raise ValueError("The lyric timeline needs more than 160 clips. Split this production into chapters.")
    return annotate_slots(cuts,mapping)


def annotate_slots(cuts,mapping):
    """Attach overlapping lyrics, vocal state and detected vocal gender without changing the supplied cuts."""
    slots = []
    for index,(start,end) in enumerate(zip(cuts,cuts[1:])):
        left,right = start/24,end/24
        lyrics = [line for line in mapping["lines"] if min(right,line["end"])-max(left,line["start"])>.1]
        sections = [row for row in mapping.get("sections",[]) if min(right,row["end"])-max(left,row["start"])>.1]
        overlap = sum(max(0,min(right,row["end"])-max(left,row["start"])) for row in mapping.get("vocal_segments",[]))
        slot = {"id": f"shot_{index+1:03d}", "start": left, "duration": (end-start)/24,
            "lyric_ids": [row["id"] for row in lyrics], "lyric_text": " / ".join(row["text"] for row in lyrics),
            "song_sections": list(dict.fromkeys(row["label"] for row in sections)),
            "vocal_state": "vocals" if lyrics or overlap>.25 else "instrumental_candidate"}
        vocal_gender = voice_gender.summarize_slot_gender(lyrics)
        if vocal_gender != "unknown":
            slot["vocal_gender"] = vocal_gender
        slots.append(slot)
    return slots
