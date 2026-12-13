"""Isolated local GGUF task: release all model memory when the process exits."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio.atomic_write import atomic_write_json


def main():
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print("Loading local planning model…", flush=True)
    from llama_cpp import Llama
    model = Llama(model_path=request["model"], n_ctx=request.get("context", 16384),
                  n_gpu_layers=request.get("gpu_layers", -1), flash_attn=True, verbose=False)
    try:
        print("Local model loaded; counting prompt tokens…", flush=True)
        prompt_tokens = len(model.tokenize(request["prompt"].encode("utf-8"), add_bos=True))
        context = request.get("context", 16384)
        output_tokens = min(request.get("max_tokens", 5000), context-prompt_tokens-512)
        print(f"Planning prompt: {prompt_tokens} tokens; context: {context}; output budget: {output_tokens}", flush=True)
        if output_tokens < 1024:
            raise ValueError("The compact planning input leaves insufficient output space. Plan a smaller story section; the model context was not increased.")
        result = model.create_chat_completion(
            messages=[{"role": "user", "content": request["prompt"]}],
            max_tokens=output_tokens, temperature=0.2,
            response_format={"type": "json_object", **({"schema": request["json_schema"]} if request.get("json_schema") else {})},
        )
        text = result["choices"][0]["message"]["content"]
    finally:
        model.close()
    atomic_write_json(sys.argv[2], {"text": text,"finish_reason":result["choices"][0].get("finish_reason"),
                                 "usage":result.get("usage"),"prompt_tokens":prompt_tokens,"output_budget":output_tokens})


if __name__ == "__main__":
    main()
