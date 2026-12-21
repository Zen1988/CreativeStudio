"""Isolated local Singing Voice Conversion (SVC) worker supporting pinned Seed-VC and RVC v2."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _run_seed_vc(request, output_path):
    seed_vc_dir = Path(request["seed_vc_dir"])
    script = seed_vc_dir / "inference.py"
    if not script.is_file():
        raise ValueError("A pinned local Seed-VC directory containing inference.py is required; automatic downloads are disabled.")
    work_dir = Path(output_path).parent / "seed_vc_out"
    work_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTORCH_ENABLE_MPS_FALLBACK": "1"}
    cmd = [
        sys.executable, "-X", "utf8", "-B", str(script),
        "--source", str(request["source_audio"]),
        "--target", str(request["reference_audio"]),
        "--output", str(work_dir),
        "--diffusion-steps", str(int(request.get("diffusion_steps", 25))),
        "--length-adjust", "1.0",
        "--inference-cfg-rate", str(float(request.get("cfg_rate", 0.7))),
        "--f0-condition", "True",
        "--auto-f0-adjust", "False",
        "--semi-tone-shift", str(int(request.get("pitch_shift", 0))),
    ]
    subprocess.run(cmd, cwd=str(seed_vc_dir), env=env, check=True)
    produced = sorted(work_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not produced:
        raise ValueError("Seed-VC finished without writing a converted WAV file.")
    shutil.copy2(produced[0], output_path)


def _run_rvc(request, output_path):
    model_path = Path(request["model_path"])
    if not model_path.is_file():
        raise ValueError("Pinned local RVC model checkpoint was not found.")
    pitch = int(request.get("pitch_shift", 0))
    f0_method = str(request.get("f0_method") or "rmvpe")
    index_path = str(request.get("index_path") or "")
    index_rate = float(request.get("index_rate", 0.55))
    protect = float(request.get("protect", 0.33))

    rvc_script = str(request.get("rvc_script") or "").strip()
    if rvc_script:
        if not Path(rvc_script).is_file():
            raise ValueError("Configured local RVC inference script was not found.")
        env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"}
        cmd = [
            sys.executable, "-X", "utf8", "-B", rvc_script,
            "--model", str(model_path),
            "--input", str(request["source_audio"]),
            "--output", str(output_path),
            "--pitch", str(pitch),
            "--f0_method", f0_method,
            "--index_rate", str(index_rate),
            "--protect", str(protect),
        ]
        if index_path:
            cmd.extend(["--index", index_path])
        subprocess.run(cmd, env=env, check=True)
        return

    # Fallback: local rvc_python package if installed in the configured environment.
    try:
        from rvc_python.infer import RVCInference
    except ImportError as exc:
        raise ValueError(
            "Configure singing_voice.rvc_script (pointing to your local RVC/Applio CLI) "
            "or install rvc_python in singing_voice.rvc_python."
        ) from exc
    import torch
    mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    device = "cuda:0" if torch.cuda.is_available() else "mps" if mps_ok else "cpu"
    rvc = RVCInference(device=device)
    rvc.load_model(str(model_path))
    rvc.set_params(f0up_key=pitch, f0method=f0_method, index_rate=index_rate, protect=protect)
    rvc.infer_file(str(request["source_audio"]), str(output_path))


def main():
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    output_path = Path(sys.argv[2])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    backend = str(request.get("backend") or "seed_vc").lower()
    if backend == "seed_vc":
        _run_seed_vc(request, output_path)
    elif backend == "rvc":
        _run_rvc(request, output_path)
    else:
        raise ValueError(f"Unsupported SVC worker backend: {backend}")
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise ValueError("Singing voice conversion did not produce a valid output WAV.")


if __name__ == "__main__":
    main()
