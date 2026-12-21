"""Generate one line from a pinned local VoxCPM2 model and reference recording."""

import json
from pathlib import Path
import sys


def main():
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    import numpy as np
    import torch
    import torchaudio
    from voxcpm import VoxCPM
    model_path = Path(request["model"])
    if not model_path.is_dir():
        raise ValueError("A local VoxCPM2 model directory is required; automatic model downloads are disabled.")
    mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if torch.cuda.is_available():
        device = "cuda"
    elif mps_ok:
        device = "mps"
    else:
        raise ValueError("The configured local speech adapter requires CUDA or Apple Silicon MPS; no CPU/voice fallback.")
    torch.manual_seed(int(request["seed"]))
    model = VoxCPM.from_pretrained(str(model_path), load_denoiser=False, optimize=False)
    if callable(getattr(model, "to", None)):
        model = model.to(device)
    options = {"text": request["text"], "reference_wav_path": request["reference_audio"],
               "cfg_value": 2.0, "inference_timesteps": 10, "min_len": 2, "max_len": 4096,
               "normalize": False, "denoise": False, "retry_badcase": False}
    if request.get("reference_transcript"):
        options.update(prompt_wav_path=request["reference_audio"], prompt_text=request["reference_transcript"])
    waveform = np.asarray(model.generate(**options), dtype=np.float32).squeeze()
    if waveform.ndim != 1:
        raise ValueError("Speech model returned an unexpected waveform shape.")
    rate = int(getattr(getattr(model, "tts_model", None), "sample_rate", 48000))
    audio = torch.from_numpy(waveform).unsqueeze(0)
    if rate != 24000:
        audio = torchaudio.functional.resample(audio, rate, 24000)
    torchaudio.save(sys.argv[2], audio, 24000, format="wav", encoding="PCM_S", bits_per_sample=16)


if __name__ == "__main__":
    main()
