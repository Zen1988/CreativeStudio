"""Voice-gender detection, character gender inference, and vocal-casting locks.

Ensures that during video generation:
- Female singing/speaking audio maps to a female singer/speaker (and male to male),
- Opposite-gender characters on screen keep their lips closed during off-screen vocals,
- Unless the script or Bible explicitly specifies an intentional voice contrast
  (e.g. a mustachioed male with a super soft high-pitched voice).
"""
import math
import re
import struct
import wave
from pathlib import Path

VALID_GENDERS = ("female", "male", "duet", "uncertain", "instrumental", "unknown")
BINARY_GENDERS = ("female", "male")

# Explicit script/Bible cues that intentionally override normal gender-to-voice matching.
VOICE_EXCEPTION_PATTERN = re.compile(
    r"\b(?:"
    r"(?:super|very|extremely|surprisingly|unexpectedly|comically|unusually)\s+(?:soft|gentle|high|delicate|sweet|feminine|girlish|squeaky|tiny|thin)\s+voice|"
    r"(?:soft|high[- ]?pitched|feminine|female[- ]?sounding|soprano|girlish|angelic|delicate|falsetto|countertenor|helium)\s+(?:voice|singing|vocals?|tone)|"
    r"(?:deep|booming|gravelly|raspy|masculine|male[- ]?sounding|manly|bass|baritone)\s+(?:male\s+|masculine\s+)?(?:voice|singing|vocals?)|"
    r"(?:voice\s+swap|swapped\s+voice|contrasting\s+voice|mismatch(?:ed)?\s+voice|opposite[- ]?gender\s+voice|comedic\s+voice)|"
    r"lip[- ]?sync(?:ing|s|ed)?\s+to\s+(?:a\s+|the\s+|her\s+|his\s+)?(?:female|male|woman'?s|man'?s|opposite|other)\s+(?:voice|vocals?|singing)|"
    r"(?:mustache|moustache|bearded|burly|muscular)\s+(?:man|male|guy)[^.;\n]{0,45}(?:soft|high|feminine|sweet|delicate|squeaky|falsetto)\s+(?:voice|singing|vocals?)"
    r")\b|"
    r"反差音|反串|配音反差|声线反差|聲線反差|娘娘腔|假声唱|假聲唱|"
    r"(?:大叔|胡子|鬍子|壮汉|壯漢|猛男)[^。；\n]{0,18}(?:柔声|柔聲|软声|軟聲|细声|細聲|女声|女聲|萝莉音|蘿莉音|少女音|娇柔|嬌柔|甜美声|甜美聲)|"
    r"(?:超柔|极柔|極柔|细柔|細柔|尖细|尖細|娇柔|嬌柔|少女般|女声般|女聲般)[^。；\n]{0,6}(?:嗓音|声音|聲音|声线|聲線|唱腔|歌声|歌聲)|"
    r"(?:低沉|粗犷|粗獷|浑厚|渾厚)[^。；\n]{0,6}(?:男声|男聲|男嗓)|"
    r"(?:对口型|對口型)[^。；\n]{0,10}(?:女声|女聲|男声|男聲|异性|異性)",
    re.I,
)

SINGING_CUE_PATTERN = re.compile(
    r"\b(?:sing|sings|singing|sung|vocalist|singer|lip[- ]?sync(?:s|ing)?|mouth(?:s|ing)?\s+(?:the\s+)?(?:lyrics|words)|"
    r"into\s+(?:the\s+|a\s+)?(?:mic|microphone)|croon(?:s|ing)?|belt(?:s|ing)?\s+out|hum(?:s|ming)?)\b|"
    r"唱歌|歌唱|演唱|开口唱|開口唱|吟唱|哼唱|主唱|歌手|对口型|對口型|麦克风|麥克風|话筒|話筒",
    re.I,
)

# Strong character gender nouns/cues (English & Chinese).
_FEMALE_STRONG = re.compile(
    r"\b(?:female|woman|women|girl|lady|mother|mom|mama|sister|daughter|queen|princess|actress|diva|soprano|alto|heroine|maid|bride|aunt|grandmother)\b|"
    r"女性|女子|女孩|少女|女人|姑娘|女生|女士|母亲|母親|姐姐|妹妹|女儿|女兒|女声|女聲|女歌手|女主|新娘|皇后|公主",
    re.I,
)
_MALE_STRONG = re.compile(
    r"\b(?:male|man|men|boy|gentleman|father|dad|papa|brother|son|king|prince|actor|baritone|tenor|bass|hero|groom|uncle|grandfather|"
    r"mustache|moustache|beard|bearded|goatee|stubble)\b|"
    r"男性|男子|男孩|少年|男人|男生|大叔|先生|父亲|父親|哥哥|弟弟|儿子|兒子|男声|男聲|男歌手|男主|新郎|国王|國王|王子|胡子|鬍子|胡须|鬍鬚",
    re.I,
)
_FEMALE_PRONOUN = re.compile(r"\b(?:she|her|hers|herself)\b|她", re.I)
_MALE_PRONOUN = re.compile(r"\b(?:he|him|his|himself)\b|他", re.I)

_NON_HUMAN_SPECIES = re.compile(
    r"\b(?:dog|cat|bird|horse|wolf|fox|dragon|monkey|pig|bear|tiger|lion|rabbit|deer|fish|snake|shadow|silhouette|spirit|robot|creature|animal)\b|"
    r"狗|犬|猫|貓|鸟|鳥|马|馬|狼|狐|龙|龍|猴|猪|豬|熊|虎|狮|獅|兔|鹿|鱼|魚|蛇|影子|剪影|动物|動物",
    re.I,
)


def normalize_gender(value):
    """Normalize a user or model vocal gender label into VALID_GENDERS."""
    text = str(value or "").strip().lower()
    if not text:
        return "unknown"
    if text in {"f", "female", "woman", "girl", "soprano", "alto", "女", "女声", "女聲"}:
        return "female"
    if text in {"m", "male", "man", "boy", "baritone", "tenor", "bass", "男", "男声", "男聲"}:
        return "male"
    if text in {"duet", "mixed", "both", "chorus", "group", "合唱", "对唱", "對唱", "男女"}:
        return "duet"
    if text in {"instrumental", "music", "none", "silent", "纯音乐", "純音樂", "伴奏"}:
        return "instrumental"
    if text in {"uncertain", "ambiguous", "unsure", "待确认", "待確認"}:
        return "uncertain"
    return "unknown"


def character_gender(asset):
    """Infer 'female' or 'male' from a human character Bible asset, or '' when ambiguous/non-human."""
    if not isinstance(asset, dict):
        return ""
    if asset.get("kind") != "character" or asset.get("form") == "shadow":
        return ""
    spec = asset.get("design_spec") or {}
    species = str(spec.get("species") or "").strip()
    if species and _NON_HUMAN_SPECIES.search(species) and not re.search(r"\bhuman\b|人", species, re.I):
        return ""

    # 1. Explicit gender field takes top priority.
    for candidate in (
        spec.get("gender"),
        (asset.get("voice") or {}).get("gender"),
        asset.get("gender"),
    ):
        norm = normalize_gender(candidate)
        if norm in BINARY_GENDERS:
            return norm

    # 2. Structured fields (age_gender, face, body, hair, description, design_notes).
    desc = str(asset.get("description") or "").split(" Visible reference details (written direction takes priority):")[0]
    primary = " ".join(str(x or "") for x in (
        spec.get("age_gender"),
        spec.get("face"),
        spec.get("body"),
        spec.get("hair"),
        desc,
        asset.get("design_notes"),
    ))
    if not primary.strip():
        return ""
    # Do not classify animals described without an explicit species field.
    if not species and _NON_HUMAN_SPECIES.search(primary) and not re.search(
        r"\b(?:human|person|woman|man|girl|boy|female|male|singer|actor|actress)\b|人类|人類|女性|男性|女子|男子|少女|少年|大叔|姑娘",
        primary, re.I,
    ):
        return ""

    f_strong = len(_FEMALE_STRONG.findall(primary))
    m_strong = len(_MALE_STRONG.findall(primary))
    if f_strong > m_strong:
        return "female"
    if m_strong > f_strong:
        return "male"
    if f_strong == 0 and m_strong == 0:
        f_pro = len(_FEMALE_PRONOUN.findall(primary))
        m_pro = len(_MALE_PRONOUN.findall(primary))
        if f_pro > m_pro:
            return "female"
        if m_pro > f_pro:
            return "male"
    return ""


def voice_exception(shot, assets=None, row=None):
    """Return the scripted voice-contrast exception cue if an opposite/unusual voice is intentional."""
    shot = shot or {}
    row = row or {}
    plan = shot.get("scene_plan") or row.get("scene_plan") or {}
    for explicit in (shot.get("voice_exception"), row.get("voice_exception"), plan.get("voice_exception")):
        if str(explicit or "").strip():
            return str(explicit).strip()[:180]

    texts = [
        shot.get("image_prompt", ""),
        shot.get("motion_prompt", ""),
        row.get("summary", ""),
        plan.get("story", ""),
        plan.get("beat", ""),
        plan.get("continuity", ""),
    ]
    visible = set((shot.get("incoming") or {}).get("cast") or []) | set((shot.get("outgoing") or {}).get("cast") or [])
    visible |= set(row.get("cast") or [])
    if assets:
        for cid in visible:
            asset = assets.get(cid)
            if not asset:
                continue
            spec = asset.get("design_spec") or {}
            voice = asset.get("voice") or {}
            for explicit in (voice.get("exception"), spec.get("voice_exception")):
                if str(explicit or "").strip():
                    return str(explicit).strip()[:180]
            texts.extend([
                spec.get("voice_style", ""),
                asset.get("design_notes", ""),
                asset.get("description", ""),
            ])

    combined = " ".join(str(t or "") for t in texts)
    match = VOICE_EXCEPTION_PATTERN.search(combined)
    return match.group(0).strip() if match else ""


# ---------------------------------------------------------------------------
# Audio Voice-Gender Detection (Local AI model OR zero-download acoustic DSP)
# ---------------------------------------------------------------------------

def _read_wav_mono(path, start=0.0, end=None):
    """Read a mono float list/array slice from a WAV file using stdlib wave (or soundfile fallback)."""
    try:
        import numpy as np
        try:
            import soundfile as sf
            info = sf.info(str(path))
            rate = int(info.samplerate)
            frame_start = max(0, round(float(start or 0.0) * rate))
            frame_stop = info.frames if end is None else min(info.frames, max(frame_start, round(float(end) * rate)))
            data, rate = sf.read(str(path), start=frame_start, stop=frame_stop, dtype="float32", always_2d=True)
            mono = data.mean(axis=1) if len(data) else np.zeros(0, dtype=np.float32)
            return mono, rate
        except ImportError:
            pass
    except ImportError:
        np = None

    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        total = handle.getnframes()
        frame_start = max(0, min(total, round(float(start or 0.0) * rate)))
        frame_stop = total if end is None else max(frame_start, min(total, round(float(end) * rate)))
        handle.setpos(frame_start)
        raw = handle.readframes(frame_stop - frame_start)
    if width != 2:
        raise ValueError(f"Unsupported WAV sample width ({width} bytes); expected 16-bit PCM.")
    count = len(raw) // 2
    if count == 0:
        return ([] if np is None else np.zeros(0, dtype=np.float32)), rate
    samples = struct.unpack(f"<{count}h", raw)
    if channels > 1:
        mono_list = [
            sum(samples[i:i + channels]) / (channels * 32768.0)
            for i in range(0, len(samples), channels)
        ]
    else:
        mono_list = [s / 32768.0 for s in samples]
    if np is not None:
        return np.asarray(mono_list, dtype=np.float32), rate
    return mono_list, rate


def _classify_with_local_model(samples, sample_rate, model_path):
    """Run a pinned local HuggingFace audio-classification voice-gender model (strictly offline)."""
    import numpy as np
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    path = Path(model_path)
    if not path.is_dir():
        raise ValueError("A pinned local voice_gender_model directory is required; automatic downloads are disabled.")
    extractor = AutoFeatureExtractor.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForAudioClassification.from_pretrained(str(path), local_files_only=True)
    from . import platform_utils
    device = platform_utils.torch_device(torch)
    model.eval().to(device)

    target_sr = int(getattr(extractor, "sampling_rate", 16000) or 16000)
    wave_arr = np.asarray(samples, dtype=np.float32)
    if sample_rate != target_sr and len(wave_arr) > 0:
        old_x = np.linspace(0.0, 1.0, len(wave_arr), endpoint=False)
        new_len = max(1, round(len(wave_arr) * target_sr / sample_rate))
        new_x = np.linspace(0.0, 1.0, new_len, endpoint=False)
        wave_arr = np.interp(new_x, old_x, wave_arr).astype(np.float32)

    id2label = getattr(model.config, "id2label", {}) or {}

    def score_chunk(chunk):
        inputs = extractor(chunk, sampling_rate=target_sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
            logits = getattr(outputs, "logits", None)
            if logits is None and isinstance(outputs, (tuple, list)):
                logits = outputs[0]
            probs = torch.softmax(logits[0], dim=-1).cpu().tolist()
        mapped = {"female": 0.0, "male": 0.0}
        for idx, prob in enumerate(probs):
            label = str(id2label.get(idx, id2label.get(str(idx), ""))).lower()
            if "female" in label or "woman" in label:
                mapped["female"] += float(prob)
            elif "male" in label or "man" in label:
                mapped["male"] += float(prob)
        return mapped

    # Check sub-windows on longer segments to detect duets.
    win = int(2.5 * target_sr)
    hop = int(1.5 * target_sr)
    chunks = [wave_arr[i:i + win] for i in range(0, max(1, len(wave_arr) - win // 2), hop) if len(wave_arr[i:i + win]) >= int(0.4 * target_sr)]
    if not chunks:
        chunks = [wave_arr]
    chunk_scores = [score_chunk(c) for c in chunks]
    avg_f = sum(s["female"] for s in chunk_scores) / len(chunk_scores)
    avg_m = sum(s["male"] for s in chunk_scores) / len(chunk_scores)
    strong_f = sum(1 for s in chunk_scores if s["female"] >= 0.72 and s["female"] > s["male"])
    strong_m = sum(1 for s in chunk_scores if s["male"] >= 0.72 and s["male"] > s["female"])

    if len(chunk_scores) >= 2 and strong_f >= 1 and strong_m >= 1:
        gender, conf = "duet", round(min(1.0, (avg_f + avg_m)), 3)
    elif avg_f >= 0.65 and avg_f > avg_m:
        gender, conf = "female", round(avg_f, 3)
    elif avg_m >= 0.65 and avg_m > avg_f:
        gender, conf = "male", round(avg_m, 3)
    else:
        gender, conf = "uncertain", round(max(avg_f, avg_m), 3)
    return {
        "gender": gender,
        "confidence": conf,
        "scores": {"female": round(avg_f, 3), "male": round(avg_m, 3)},
        "method": "local_voice_gender_model",
    }


def _estimate_frame_f0_and_clarity(frame, rate, fmin=75.0, fmax=480.0):
    """Normalized autocorrelation pitch estimator for one windowed audio frame."""
    n = len(frame)
    mean = sum(frame) / n
    centered = [x - mean for x in frame]
    energy = sum(x * x for x in centered)
    if energy < 1e-7:
        return None, 0.0
    min_lag = max(2, int(rate / fmax))
    max_lag = min(n // 2, int(rate / fmin))
    if min_lag >= max_lag:
        return None, 0.0

    # Compute normalized autocorrelation (NSDF-style) over voice lags.
    best_lag = 0
    best_corr = -1.0
    corrs = {}
    for lag in range(min_lag, max_lag + 1):
        num = 0.0
        den_a = 0.0
        den_b = 0.0
        limit = n - lag
        for i in range(limit):
            a = centered[i]
            b = centered[i + lag]
            num += a * b
            den_a += a * a
            den_b += b * b
        denom = math.sqrt(den_a * den_b)
        val = (num / denom) if denom > 1e-12 else 0.0
        corrs[lag] = val
        if val > best_corr:
            best_corr = val
            best_lag = lag

    if best_corr < 0.55 or not best_lag:
        return None, best_corr

    # Prefer the shortest lag (highest true fundamental, avoiding sub-harmonic octave errors)
    # that forms a strong local peak >= 0.92 * best_corr.
    threshold = max(0.62, best_corr * 0.92)
    chosen = best_lag
    for lag in range(min_lag + 1, max_lag):
        c = corrs[lag]
        if c >= threshold and c >= corrs[lag - 1] and c >= corrs[lag + 1]:
            chosen = lag
            best_corr = c
            break

    return rate / float(chosen), float(best_corr)


def _classify_acoustic(samples, sample_rate):
    """Zero-download acoustic pitch (F0) + spectral brightness classifier for clean vocals/speech."""
    try:
        import numpy as np
        arr = np.asarray(samples, dtype=np.float32)
        if arr.size == 0:
            return {"gender": "instrumental", "confidence": 0.0, "f0_hz": None, "method": "acoustic_f0_formant"}
        # Downsample to <= 16 kHz for fast, consistent vocal band analysis.
        if sample_rate > 16000:
            step = max(1, int(round(sample_rate / 16000)))
            arr = arr[::step]
            sample_rate = int(round(sample_rate / step))
        rms_total = float(np.sqrt(np.mean(arr * arr) + 1e-12))
        if rms_total < 0.004:
            return {"gender": "instrumental", "confidence": 0.0, "f0_hz": None, "method": "acoustic_f0_formant"}

        win = max(128, int(0.032 * sample_rate))
        hop = max(64, int(0.016 * sample_rate))
        if len(arr) < win:
            return {"gender": "uncertain", "confidence": 0.0, "f0_hz": None, "method": "acoustic_f0_formant"}

        fmin, fmax = 75.0, 480.0
        min_lag = max(2, int(sample_rate / fmax))
        max_lag = min(win // 2, int(sample_rate / fmin))
        freqs = np.fft.rfftfreq(win, d=1.0 / sample_rate)
        hann = np.hanning(win).astype(np.float32)
        low_mask = (freqs >= 120.0) & (freqs <= 900.0)
        high_mask = (freqs >= 1100.0) & (freqs <= 3800.0)

        f0_values = []
        frame_times = []
        brightness_vals = []
        pure_sine_count = 0

        energy_floor = max(0.008, rms_total * 0.25)
        for idx in range(0, len(arr) - win + 1, hop):
            seg = arr[idx:idx + win]
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            if rms < energy_floor:
                continue
            centered = seg - float(np.mean(seg))
            # Fast autocorrelation via FFT.
            nfft = 1 << (2 * win - 1).bit_length()
            spec = np.fft.rfft(centered, n=nfft)
            ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[:max_lag + 1]
            # Cumulative energy normalization for accurate lag comparison.
            sq = centered * centered
            prefix = np.concatenate(([0.0], np.cumsum(sq)))
            lags = np.arange(min_lag, max_lag + 1)
            den_a = prefix[win - lags]
            den_b = prefix[win] - prefix[lags]
            denom = np.sqrt(np.maximum(den_a * den_b, 1e-12))
            nsdf = ac[min_lag:max_lag + 1] / denom
            peak_idx = int(np.argmax(nsdf))
            best_corr = float(nsdf[peak_idx])
            if best_corr < 0.58:
                continue
            threshold = max(0.64, best_corr * 0.92)
            chosen_idx = peak_idx
            for k in range(1, len(nsdf) - 1):
                if nsdf[k] >= threshold and nsdf[k] >= nsdf[k - 1] and nsdf[k] >= nsdf[k + 1]:
                    chosen_idx = k
                    break
            lag = int(lags[chosen_idx])
            f0 = sample_rate / float(lag)

            # Check harmonic richness vs pure single-frequency test beep.
            mag = np.abs(np.fft.rfft(centered * hann))
            mag_sq = mag * mag
            total_p = float(np.sum(mag_sq) + 1e-12)
            peak_bin = int(np.argmax(mag_sq))
            lo_b, hi_b = max(0, peak_bin - 2), min(len(mag_sq), peak_bin + 3)
            if float(np.sum(mag_sq[lo_b:hi_b])) / total_p > 0.96:
                pure_sine_count += 1
                continue

            low_e = float(np.sum(mag_sq[low_mask]) + 1e-12)
            high_e = float(np.sum(mag_sq[high_mask]))
            brightness_vals.append(high_e / low_e)
            f0_values.append(f0)
            frame_times.append(idx / float(sample_rate))

        if len(f0_values) < 4:
            if pure_sine_count >= 4:
                return {"gender": "uncertain", "confidence": 0.0, "f0_hz": None, "method": "acoustic_f0_formant", "note": "pure_tone_not_voice"}
            return {"gender": "instrumental", "confidence": 0.0, "f0_hz": None, "method": "acoustic_f0_formant"}

        f0_arr = np.asarray(f0_values, dtype=np.float32)
        median_f0 = float(np.median(f0_arr))
        bright = float(np.median(brightness_vals)) if brightness_vals else 0.3

        # Detect duet/mixed voices when both sustained male (<155 Hz) and female (>215 Hz) regions exist.
        low_frames = int(np.sum(f0_arr < 155.0))
        high_frames = int(np.sum(f0_arr > 215.0))
        if len(f0_arr) >= 14 and low_frames >= 5 and high_frames >= 5 and (low_frames / len(f0_arr)) >= 0.25 and (high_frames / len(f0_arr)) >= 0.25:
            return {
                "gender": "duet",
                "confidence": round(min(0.95, 0.55 + min(low_frames, high_frames) / len(f0_arr)), 3),
                "f0_hz": round(median_f0, 1),
                "brightness": round(bright, 3),
                "voiced_frames": len(f0_values),
                "method": "acoustic_f0_formant",
            }

        # Combined F0 + vocal-tract brightness decision.
        if median_f0 >= 195.0 or (median_f0 >= 178.0 and bright >= 0.35):
            conf = min(0.96, 0.62 + max(0.0, (median_f0 - 175.0) / 110.0) * 0.34)
            gender = "female"
        elif median_f0 <= 152.0 or (median_f0 <= 165.0 and bright <= 0.28):
            conf = min(0.96, 0.62 + max(0.0, (168.0 - median_f0) / 85.0) * 0.34)
            gender = "male"
        else:
            conf = 0.45
            gender = "uncertain"

        return {
            "gender": gender,
            "confidence": round(float(conf), 3),
            "f0_hz": round(median_f0, 1),
            "brightness": round(bright, 3),
            "voiced_frames": len(f0_values),
            "method": "acoustic_f0_formant",
        }
    except ImportError:
        # Pure-Python fallback when numpy is unavailable.
        data = list(samples)
        if not data:
            return {"gender": "instrumental", "confidence": 0.0, "f0_hz": None, "method": "acoustic_f0_stdlib"}
        if sample_rate > 8000:
            step = max(1, int(round(sample_rate / 8000)))
            data = data[::step]
            sample_rate = int(round(sample_rate / step))
        rms_total = math.sqrt(sum(x * x for x in data) / len(data))
        if rms_total < 0.004:
            return {"gender": "instrumental", "confidence": 0.0, "f0_hz": None, "method": "acoustic_f0_stdlib"}
        win = max(128, int(0.032 * sample_rate))
        hop = max(64, int(0.024 * sample_rate))
        f0s = []
        pure_sine_count = 0
        for idx in range(0, len(data) - win + 1, hop):
            seg = data[idx:idx + win]
            rms = math.sqrt(sum(x * x for x in seg) / win)
            if rms < max(0.008, rms_total * 0.25):
                continue
            f0, _ = _estimate_frame_f0_and_clarity(seg, sample_rate)
            if not f0:
                continue
            # Reject single-frequency test beeps (negligible 2nd/3rd vocal harmonics).
            mean = sum(seg) / win
            tot_e = sum((x - mean) * (x - mean) for x in seg) + 1e-12
            harm_e = 0.0
            for mult in (2, 3):
                if f0 * mult < sample_rate * 0.45:
                    w = 2.0 * math.pi * (f0 * mult) / sample_rate
                    c_sum = sum((seg[k] - mean) * math.cos(w * k) for k in range(win))
                    s_sum = sum((seg[k] - mean) * math.sin(w * k) for k in range(win))
                    harm_e += 2.0 * (c_sum * c_sum + s_sum * s_sum) / win
            if harm_e / tot_e < 0.03:
                pure_sine_count += 1
                continue
            f0s.append(f0)
        if len(f0s) < 3:
            if pure_sine_count >= 3:
                return {"gender": "uncertain", "confidence": 0.0, "f0_hz": None, "method": "acoustic_f0_stdlib", "note": "pure_tone_not_voice"}
            return {"gender": "instrumental", "confidence": 0.0, "f0_hz": None, "method": "acoustic_f0_stdlib"}
        low_frames = sum(1 for x in f0s if x < 155.0)
        high_frames = sum(1 for x in f0s if x > 215.0)
        f0s_sorted = sorted(f0s)
        median_f0 = f0s_sorted[len(f0s_sorted) // 2]
        if len(f0s) >= 10 and low_frames >= 4 and high_frames >= 4 and (low_frames / len(f0s)) >= 0.25 and (high_frames / len(f0s)) >= 0.25:
            return {
                "gender": "duet",
                "confidence": round(min(0.95, 0.55 + min(low_frames, high_frames) / len(f0s)), 3),
                "f0_hz": round(median_f0, 1),
                "method": "acoustic_f0_stdlib",
            }
        if median_f0 >= 195.0:
            return {"gender": "female", "confidence": 0.82, "f0_hz": round(median_f0, 1), "method": "acoustic_f0_stdlib"}
        if median_f0 <= 152.0:
            return {"gender": "male", "confidence": 0.82, "f0_hz": round(median_f0, 1), "method": "acoustic_f0_stdlib"}
        return {"gender": "uncertain", "confidence": 0.45, "f0_hz": round(median_f0, 1), "method": "acoustic_f0_stdlib"}


def classify_waveform(samples, sample_rate, model_path=None):
    """Detect vocal gender from mono audio samples using local AI model (if configured) or acoustic analysis."""
    if model_path and Path(model_path).is_dir():
        return _classify_with_local_model(samples, sample_rate, model_path)
    return _classify_acoustic(samples, sample_rate)


def classify_wav(path, start=0.0, end=None, model_path=None):
    """Detect vocal gender for a WAV file or time interval [start, end] in seconds."""
    samples, rate = _read_wav_mono(path, start=start, end=end)
    return classify_waveform(samples, rate, model_path=model_path)


def annotate_lyric_genders(vocal_path, lines, model_path=None):
    """Tag each aligned lyric line with vocal_gender, confidence, and flag ambiguous vocals for human review."""
    samples, rate = _read_wav_mono(vocal_path)
    total = len(samples)
    for row in lines:
        s_idx = max(0, min(total, round(float(row["start"]) * rate)))
        e_idx = max(s_idx, min(total, round(float(row["end"]) * rate)))
        if e_idx - s_idx < int(0.15 * rate):
            row["vocal_gender"] = "uncertain"
            row["vocal_gender_confidence"] = 0.0
            row["vocal_gender_source"] = "too_short"
            if "verify_vocal_gender" not in row.setdefault("review_flags", []):
                row["review_flags"].append("verify_vocal_gender")
            continue
        result = classify_waveform(samples[s_idx:e_idx], rate, model_path=model_path)
        gender = result.get("gender", "uncertain")
        conf = float(result.get("confidence") or 0.0)
        row["vocal_gender"] = gender if gender in VALID_GENDERS else "uncertain"
        row["vocal_gender_confidence"] = round(conf, 3)
        row["vocal_gender_source"] = result.get("method", "acoustic_f0_formant")
        if result.get("f0_hz") is not None:
            row["vocal_f0_hz"] = result["f0_hz"]
        if row["vocal_gender"] == "uncertain":
            if "verify_vocal_gender" not in row.setdefault("review_flags", []):
                row["review_flags"].append("verify_vocal_gender")
    return lines


def summarize_slot_gender(lyrics):
    """Aggregate vocal_gender across lyric lines overlapping a timed music slot."""
    genders = [normalize_gender(row.get("vocal_gender")) for row in (lyrics or [])]
    genders = [g for g in genders if g not in {"unknown", "instrumental"}]
    if not genders:
        return "unknown"
    if "duet" in genders or ("female" in genders and "male" in genders):
        return "duet"
    if "female" in genders:
        return "female"
    if "male" in genders:
        return "male"
    return "uncertain"


# ---------------------------------------------------------------------------
# Shot Vocal-Casting Contract (Conditioning + Director Review + Audio Check)
# ---------------------------------------------------------------------------

def shot_voice_contract(shot, assets, row=None, audio_gender=None):
    """Build the vocal-casting contract for a shot (music vocal or spoken dialogue)."""
    shot = shot or {}
    row = row or {}
    assets = assets or {}

    visible_ids = list(dict.fromkeys(
        list((shot.get("incoming") or {}).get("cast") or [])
        + list((shot.get("outgoing") or {}).get("cast") or [])
        + list(row.get("cast") or [])
    ))
    female_cast, male_cast, unknown_cast = [], [], []
    for cid in visible_ids:
        asset = assets.get(cid)
        if not asset or asset.get("kind") != "character" or asset.get("form") == "shadow":
            continue
        g = character_gender(asset)
        if g == "female":
            female_cast.append(asset["name"])
        elif g == "male":
            male_cast.append(asset["name"])
        else:
            unknown_cast.append(asset["name"])

    # Determine expected vocal gender from (1) explicit shot/slot vocal_gender, (2) analyzed audio, or (3) dialogue speaker.
    vocal_gender = normalize_gender(shot.get("vocal_gender") or row.get("vocal_gender") or audio_gender)
    dialogue_speakers = []
    for line in shot.get("dialogue") or []:
        sid = line.get("speaker_id")
        if sid and sid in assets:
            dialogue_speakers.append((assets[sid]["name"], character_gender(assets[sid])))
    if vocal_gender not in BINARY_GENDERS and dialogue_speakers:
        spk_genders = {g for _, g in dialogue_speakers if g in BINARY_GENDERS}
        if len(spk_genders) == 1:
            vocal_gender = next(iter(spk_genders))

    if vocal_gender not in BINARY_GENDERS:
        return None

    exception = voice_exception(shot, assets, row)
    eligible = female_cast if vocal_gender == "female" else male_cast
    opposite = male_cast if vocal_gender == "female" else female_cast
    opposite_label = "male" if vocal_gender == "female" else "female"

    if exception:
        mode = "scripted_exception"
        rule = (
            f"SCRIPTED VOICE EXCEPTION ({exception}): The scene explicitly specifies a contrasting voice "
            f"(detected/planned {vocal_gender} vocal). Honor this intentional contrast; do NOT force normal gender matching."
        )
    elif eligible:
        mode = "match_singer"
        opp_clause = (
            f" Opposite-gender character(s) on screen ({', '.join(opposite)}) MUST keep their lips closed and must NOT sing or lip-sync."
            if opposite else ""
        )
        rule = (
            f"VOCAL GENDER LOCK ({vocal_gender.upper()} VOICE): The singing/speaking voice in this shot is {vocal_gender}. "
            f"Only the {vocal_gender} character(s) ({', '.join(eligible)}) may visibly sing, open mouth to sing, or lip-sync."
            + opp_clause
        )
    elif opposite:
        mode = "offscreen_vocal"
        rule = (
            f"VOCAL GENDER LOCK ({vocal_gender.upper()} VOICE · OFF-SCREEN): The singing/speaking voice in this shot is {vocal_gender}, "
            f"but only {opposite_label} character(s) ({', '.join(opposite)}) are visible and no contrasting-voice exception is scripted. "
            f"Keep every visible {opposite_label} character's lips closed — treat the {vocal_gender} vocal as off-screen voiceover/soundtrack; "
            f"NEVER let a {opposite_label} character visibly sing or lip-sync to a {vocal_gender} voice."
        )
    else:
        return None

    return {
        "vocal_gender": vocal_gender,
        "female_cast": female_cast,
        "male_cast": male_cast,
        "eligible_singers": eligible,
        "non_singing_cast": opposite,
        "voice_exception": exception,
        "mode": mode,
        "rule": rule,
    }


def conditioning_rule(shot, assets, row=None):
    """Return a concise prompt-conditioning directive for video generation, or '' if not applicable."""
    contract = shot_voice_contract(shot, assets, row=row)
    return contract["rule"] if contract else ""


def is_singing_prompt(shot, row=None):
    """Return True if the shot prompt explicitly asks an on-screen character to sing or lip-sync."""
    shot = shot or {}
    row = row or {}
    plan = shot.get("scene_plan") or row.get("scene_plan") or {}
    text = " ".join(str(x or "") for x in (
        shot.get("image_prompt", ""),
        shot.get("motion_prompt", ""),
        row.get("summary", ""),
        plan.get("story", ""),
    ))
    return bool(SINGING_CUE_PATTERN.search(text))


def verify_audio_gender(shot, assets, audio_path, row=None, model_path=None):
    """Check whether a shot's actual rendered dialogue/vocal WAV conflicts with the scripted speaker's gender.

    Returns None when passing/ambiguous/not applicable, or a failure report dict when a confident mismatch is found.
    """
    if not audio_path or not Path(audio_path).is_file():
        return None
    if voice_exception(shot, assets, row):
        return None
    speakers = [line.get("speaker_id") for line in (shot.get("dialogue") or []) if line.get("speaker_id") in (assets or {})]
    if not speakers:
        return None
    expected_set = {character_gender(assets[sid]) for sid in speakers}
    expected_set.discard("")
    if len(expected_set) != 1:
        return None
    expected = next(iter(expected_set))
    detected = classify_wav(audio_path, model_path=model_path)
    actual = detected.get("gender")
    conf = float(detected.get("confidence") or 0.0)
    if actual in BINARY_GENDERS and actual != expected and conf >= 0.72:
        names = ", ".join(dict.fromkeys(assets[sid]["name"] for sid in speakers))
        return {
            "decision": "fail",
            "expected_gender": expected,
            "detected_gender": actual,
            "confidence": conf,
            "f0_hz": detected.get("f0_hz"),
            "method": detected.get("method"),
            "reason": (
                f"Generated audio voice gender ({actual}, confidence {conf:.2f}"
                + (f", F0={detected['f0_hz']} Hz" if detected.get("f0_hz") else "")
                + f") conflicts with {expected} character {names} and no contrasting-voice exception is scripted."
            ),
        }
    return None
