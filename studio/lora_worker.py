"""Owned training subprocess: durable status, progress and validated output."""
import json
import os
from pathlib import Path
import re
import subprocess
import queue
import threading
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from studio.atomic_write import atomic_write_json
from studio.lora_training import validate_weights


def main():
    request=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    directory=Path(request['directory']); result=directory/'training_result.json'
    try:
        env={**os.environ,'PYTHONUNBUFFERED':'1','HF_HUB_DISABLE_TELEMETRY':'1','DISABLE_TELEMETRY':'YES','NO_ALBUMENTATIONS_UPDATE':'1'}
        flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
        atomic_write_json(str(directory/'training_progress.json'),{'stage':'Loading training models','completed_steps':0,'total_steps':request['steps']})
        with (directory/'training.log').open('w',encoding='utf-8') as log:
            process=subprocess.Popen([sys.executable,'-u',str(Path(request['toolkit'])/'run.py'),request['config']],cwd=request['toolkit'],env=env,
                                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',creationflags=flags)
            lines=queue.Queue()
            def read_output():
                for line in process.stdout:lines.put(line)
            threading.Thread(target=read_output,daemon=True).start()
            while process.poll() is None or not lines.empty():
                if (directory/'cancel_training.json').exists():
                    if os.name=='nt':subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True)
                    else:process.terminate()
                    process.wait()
                    atomic_write_json(str(result),{'cancelled':True})
                    return
                try:line=lines.get(timeout=1)
                except queue.Empty:continue
                log.write(line); log.flush()
                clean=re.sub(r'\x1b\[[0-9;]*m','',line)
                matches=re.findall(r'(\d+)\s*/\s*'+str(request['steps'])+r'\b',clean)
                if matches:
                    step=min(int(matches[-1]),request['steps'])
                    atomic_write_json(str(directory/'training_progress.json'),{'stage':'Training','completed_steps':step,'total_steps':request['steps'],'percent':round(100*step/request['steps'],1)})
            code=process.wait()
        if code: raise ValueError(f'Trainer exited with code {code}. See training.log.')
        files=list((directory/'output').rglob('*.safetensors'))
        if not files: raise ValueError('Trainer returned success without a LoRA checkpoint.')
        weights=validate_weights(max(files,key=lambda p:p.stat().st_mtime),request['family'])
        # Reject NaNs/infinities before any checkpoint can become a candidate.
        import torch
        from safetensors import safe_open
        with safe_open(weights['path'],framework='pt',device='cpu') as tensors:
            if any(not torch.isfinite(tensors.get_tensor(key)).all() for key in tensors.keys()):
                raise ValueError('LoRA contains non-finite weights; checkpoint rejected.')
        atomic_write_json(str(result),{**{k:request[k] for k in ('trigger','family','source_basis','steps','backend_revision')},'weights':weights,'job_id':directory.name,'status':'awaiting_evaluation'})
        atomic_write_json(str(directory/'training_progress.json'),{'stage':'Training complete; evaluation required','completed_steps':request['steps'],'total_steps':request['steps'],'percent':100})
    except Exception as exc:
        atomic_write_json(str(result),{'error':str(exc)})
        raise


if __name__=='__main__':main()
