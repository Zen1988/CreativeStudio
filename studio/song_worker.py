"""Isolated local vocal separation and supplied-lyric forced alignment."""
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio.atomic_write import atomic_write_json
from studio import music_map, platform_utils, voice_gender


def progress(path, stage, done=0, total=0):
    atomic_write_json(str(path), {"stage": stage, "completed_seconds": round(done,2),
        "total_seconds": round(total,2), "percent": round(min(100,100*done/total),1) if total else None})


def vocal_activity(vocal, mix, rate):
    import numpy as np
    hop = max(1,round(rate*.1))
    length = min(len(vocal),len(mix))//hop
    vrms = np.sqrt(np.mean(vocal[:length*hop].reshape(length,hop)**2,axis=1)+1e-12)
    mrms = np.sqrt(np.mean(mix[:length*hop].reshape(length,hop)**2,axis=1)+1e-12)
    db = 20*np.log10(vrms+1e-8)
    active = (db>max(-55,float(db.max())-38)) & (vrms/(mrms+1e-8)>.1)
    # Bridge brief syllable gaps; keep longer instrumental intervals visible.
    for index in range(1,len(active)-3):
        if active[index-1] and active[index:index+3].any():
            active[index] = True
    segments, start = [], None
    for index,flag in enumerate(list(active)+[False]):
        if flag and start is None:
            start = index*.1
        elif not flag and start is not None:
            if index*.1-start>=.3:
                segments.append({"start": round(start,3), "end": round(index*.1,3), "source": "separated_vocal_energy_candidate"})
            start = None
    return segments


def separate(request, directory, output_progress):
    import numpy as np
    import soundfile as sf
    import torch
    from demucs.htdemucs import HTDemucs
    from demucs.apply import apply_model
    from safetensors import safe_open
    from safetensors.torch import load_file
    vocal_file = directory/"vocals.wav"
    inst_file = directory/"instrumental.wav"
    activity_file = directory/"vocal_activity.json"
    if vocal_file.exists() and inst_file.exists() and activity_file.exists():
        return vocal_file,inst_file,json.loads(activity_file.read_text(encoding="utf-8"))
    progress(output_progress,"Preparing stereo music")
    stereo = directory/"stereo.wav"
    if not stereo.exists():
        subprocess.run([request["ffmpeg"],"-y","-v","error","-i",request["source"],"-ar","44100","-ac","2","-c:a","pcm_s16le",str(stereo)],check=True)
    wave,rate = sf.read(stereo,dtype="float32",always_2d=True)
    wave = wave.T
    model_path = request["demucs_model"]
    with safe_open(model_path,framework="pt",device="cpu") as stored:
        metadata = stored.metadata()
    if metadata.get("klass") != "demucs.htdemucs.HTDemucs":
        raise ValueError("Expected a local HTDemucs safetensors model with architecture metadata.")
    kwargs = json.loads(metadata["kwargs"])
    if isinstance(kwargs.get("segment"),dict):
        fraction = kwargs["segment"]
        kwargs["segment"] = fraction["numerator"]/fraction["denominator"]
    model = HTDemucs(**kwargs)
    model.load_state_dict(load_file(model_path,device="cpu"),strict=True)
    device = platform_utils.torch_device(torch)
    print("Vocal separation device:",device,flush=True)
    model.eval().to(device)
    audio = torch.from_numpy(wave)
    reference = audio.mean(0)
    mean,std = reference.mean(),reference.std().clamp_min(1e-6)
    normalized = (audio-mean)/std
    duration = wave.shape[1]/rate
    def callback(event):
        if event.get("state")=="end":
            done = min(duration,(event.get("segment_offset",0)/rate)+float(model.segment))
            progress(output_progress,"Separating vocals",done,duration)
    with torch.inference_mode():
        estimates = apply_model(model,normalized[None],device=device,shifts=0,split=True,overlap=.25,
                                num_workers=0,progress=False,callback=callback)[0]
    vocal_idx = model.sources.index("vocals")
    vocals_stereo = (estimates[vocal_idx]*std.to(estimates.device)+mean.to(estimates.device)).cpu().numpy()
    vocals = vocals_stereo.mean(0)
    # Build clean instrumental accompaniment by summing all non-vocal stems (or mix minus vocals).
    non_vocal_indices = [i for i in range(len(model.sources)) if i != vocal_idx]
    if non_vocal_indices:
        inst_stereo = sum((estimates[i]*std.to(estimates.device)+mean.to(estimates.device)).cpu().numpy() for i in non_vocal_indices)
    else:
        inst_stereo = wave - vocals_stereo
    mix = wave.mean(0)
    activity = vocal_activity(vocals,mix,rate)
    raw = directory/"vocals_44100.wav"
    sf.write(raw,np.clip(vocals,-1,1),rate,subtype="PCM_16")
    sf.write(inst_file,np.clip(inst_stereo.T,-1,1),rate,subtype="PCM_16")
    subprocess.run([request["ffmpeg"],"-y","-v","error","-i",str(raw),"-ar","16000","-ac","1","-c:a","pcm_s16le",str(vocal_file)],check=True)
    atomic_write_json(str(activity_file),activity)
    del model,estimates,audio,reference,normalized,vocals,vocals_stereo,inst_stereo,wave
    gc.collect()
    platform_utils.empty_torch_cache(torch)
    return vocal_file,inst_file,activity


def main():
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    result_path = Path(sys.argv[2])
    report = result_path.parent/"analysis_progress.json"
    os.environ["PATH"] = str(Path(request["ffmpeg"]).parent)+os.pathsep+os.environ.get("PATH", "")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import soundfile as sf
    import torch
    directory = Path(request["cache"])
    directory.mkdir(parents=True,exist_ok=True)
    vocal_file,inst_file,activity = separate(request,directory,report)
    wave,rate = sf.read(vocal_file,dtype="float32")
    duration = len(wave)/rate
    parsed = music_map.parse_lyrics(request["lyrics"])
    windows = music_map.alignment_windows(parsed,duration)
    print("Loading local Whisper large-v3 for supplied-lyric alignment",flush=True)
    progress(report,"Loading lyric alignment model")
    import stable_whisper
    device = platform_utils.torch_device(torch)
    model = stable_whisper.load_model(request["whisper_model"],device=device)
    language = request.get("language", "auto")
    if language == "auto":
        import whisper
        onset = next((row["start"] for row in activity if row["end"]-row["start"]>2),0)
        sample = whisper.pad_or_trim(wave[round(onset*rate):round((onset+30)*rate)])
        mel = whisper.log_mel_spectrogram(sample,n_mels=model.dims.n_mels).to(model.device)
        _,probabilities = model.detect_language(mel)
        language = max(probabilities,key=probabilities.get)
    print("Alignment language:",language,"; lyric lines:",len(parsed),"; anchored windows:",len(windows),flush=True)
    aligned = []
    for index,window in enumerate(windows):
        cached = directory/("alignment_"+hashlib.sha256((request["lyrics"]+language).encode()).hexdigest()[:16]+f"_{index}.json")
        if cached.exists():
            segments = json.loads(cached.read_text(encoding="utf-8"))
        else:
            start,end = window["start"],window["end"]
            def callback(done,total):
                progress(report,f"Aligning lyric block {index+1}/{len(windows)}",min(end,start+done),duration)
            result = model.align(wave[round(start*rate):round(end*rate)],"\n".join(row["text"] for row in window["lines"]),language=language,
                original_split=True,token_step=100,max_word_dur=8.0,word_dur_factor=None,nonspeech_skip=3.0,
                remove_instant_words=False,verbose=None,vad=False,suppress_silence=True,progress_callback=callback)
            if result is None:
                raise ValueError("The supplied lyrics could not be aligned to this audio block.")
            segments = result.to_dict()["segments"]
            atomic_write_json(str(cached),segments)
        rows = music_map.align_lines(window["lines"],segments,window["start"])
        weak = [row for row in rows if any(flag in row["review_flags"] for flag in ("zero_duration","collapsed_lyric_timing","low_word_probability"))]
        if weak:
            print(f"Checking acoustic word anchors for weak lyric block {index+1}",flush=True)
            asr_cache = cached.with_name("asr_"+cached.name)
            if asr_cache.exists():
                recognized = json.loads(asr_cache.read_text(encoding="utf-8"))
            else:
                progress(report,f"Checking sung word anchors · block {index+1}",window["start"],duration)
                heard = model.transcribe(wave[round(window["start"]*rate):round(window["end"]*rate)],language=language,
                    word_timestamps=True,condition_on_previous_text=False,temperature=0.0,verbose=None,
                    suppress_silence=True,vad=False,regroup=False)
                recognized = heard.to_dict()["segments"]
                atomic_write_json(str(asr_cache),recognized)
            anchors = music_map.acoustic_anchors(window["lines"],recognized)
            for number,(row,original) in enumerate(zip(rows,window["lines"])):
                # Preserve good forced alignment, especially repeated choruses:
                # a global text match can otherwise jump to a later refrain.
                if index>0 and row not in weak:
                    continue
                anchor = anchors.get(row["id"])
                if anchor is None:
                    if row in weak:
                        row["review_flags"].append("no_acoustic_word_anchor")
                    continue
                if index>0:
                    before=rows[number-1]["start"] if number else window["start"]
                    after=rows[number+1]["start"] if number+1<len(rows) else window["end"]
                    if window["start"]+anchor["end"]<before or window["start"]+anchor["start"]>after+1:
                        row["review_flags"].append("acoustic_anchor_conflicts_with_neighbors")
                        continue
                left=max(window["start"],window["start"]+anchor["start"]-.5)
                right=min(window["end"],window["start"]+anchor["end"]+.5)
                if index==0 and number==0:
                    onsets=[a["start"] for a in activity if a["end"]-a["start"]>=1.5 and 0<=left-a["start"]<=4.5]
                    if onsets:
                        left=max(window["start"],min(onsets)-.2)
                if number and rows[number-1]["end"]>left and rows[number-1]["end"]<right:
                    left=rows[number-1]["end"]
                refined = model.align(wave[round(left*rate):round(right*rate)],original["text"],language=language,
                    original_split=True,token_step=100,max_word_dur=8,word_dur_factor=None,nonspeech_skip=None,
                    remove_instant_words=False,verbose=None,vad=False,suppress_silence=True)
                if refined is not None:
                    updated = music_map.align_lines([original],refined.to_dict()["segments"],left)[0]
                    updated.update(source="acoustic_ASR_guided_forced_alignment",acoustic_match_fraction=anchor["matched_fraction"])
                    if any(flag in updated["review_flags"] for flag in ("collapsed_lyric_timing","zero_duration")) and anchor["matched_fraction"]>=.6:
                        updated.update(start=round(window["start"]+anchor["start"],3),end=round(window["start"]+anchor["end"],3),
                            source="acoustic_word_span_candidate",words=[],review_flags=["verify_line_edges"])
                    rows[number]=updated
        for row in rows:
            if row.get("anchor") is not None:
                row["start"] = row["anchor"]
                row["source"] = "supplied_anchor_with_audio_aligned_end"
            overlap = sum(max(0,min(row["end"],a["end"])-max(row["start"],a["start"])) for a in activity)
            if row["end"]>row["start"] and overlap/(row["end"]-row["start"])<.5:
                row["review_flags"].append("limited_vocal_activity_overlap")
        aligned.extend(rows)
    del model
    gc.collect()
    platform_utils.empty_torch_cache(torch)
    progress(report,"Analyzing vocal gender on isolated stem",duration,duration)
    voice_gender.annotate_lyric_genders(str(vocal_file),aligned,model_path=request.get("voice_gender_model") or None)
    sections = music_map.sections_from_lines(aligned,duration,activity)
    versions = {}
    for name in ("stable-ts","openai-whisper","demucs"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unknown"
    vocals_hq = directory/"vocals_44100.wav"
    output = {"version": 1,"approved": False,"duration":duration,"language":language,"lines":aligned,
        "vocal_segments":activity,"sections":sections,"vocal_audio":{"path":str(vocal_file)},
        "vocals_hq_audio":{"path":str(vocals_hq if vocals_hq.exists() else vocal_file)},
        "instrumental_audio":{"path":str(inst_file)},
        "audio_sha256":request["audio_sha256"],"lyrics_sha256":hashlib.sha256(request["lyrics"].encode()).hexdigest(),
        "method":"HTDemucs vocal stem + Whisper supplied-lyric forced alignment", "package_versions":versions,
        "section_note":"Verse/chorus labels are candidates inferred from supplied tags, repeated lyric blocks and aligned vocal timing; review them.",
        "review_required":True}
    atomic_write_json(str(result_path),output)
    progress(report,"Song map ready for review",duration,duration)
    print("Timed lyric lines:",len(aligned),"; section candidates:",len(sections),flush=True)


if __name__=="__main__":
    main()
