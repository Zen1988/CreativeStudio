"""Isolated GGUF planner. Size the formatted request before allocating the KV cache."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio.atomic_write import atomic_write_json

MARGIN = 512


def choose_context(request, tokens, metadata):
    base = int(request.get("context", 16384))
    cap = int(request.get("context_max", max(base, 32768)))
    architecture = metadata.get("general.architecture", "")
    trained = int(metadata.get(architecture + ".context_length") or 0)
    # Unknown training length is not permission to extrapolate.
    cap = min(cap, trained if trained > 0 else base)
    base = min(base, cap)
    output = int(request.get("max_tokens", 5000))
    if min(base, output) <= 0:
        raise ValueError("Planning context and output size must be positive.")
    need = tokens + output + MARGIN
    size = base if need <= base else min(cap, ((need + 2047) // 2048) * 2048)
    return {"prompt_tokens": tokens, "context": size, "base": base, "context_max": cap,
            "output_budget": output, "required": need, "needs_split": need > size}


def preflight(request, llama):
    # Run the installed chat formatter, including its special tokens, but stop
    # at the completion boundary. The vocabulary-only model cannot infer.
    class Counted(Exception):
        pass

    class Tokenizer(llama):
        def create_completion(self, prompt, *args, **kwargs):
            if isinstance(prompt, str):
                prompt = self.tokenize(prompt.encode("utf-8"), add_bos=True, special=True)
            raise Counted(len(prompt))

    vocab = Tokenizer(model_path=request["model"], vocab_only=True, n_ctx=512,
                      n_gpu_layers=0, verbose=False)
    try:
        try:
            vocab.create_chat_completion(messages=messages(request), max_tokens=1)
        except Counted as count:
            return choose_context(request, count.args[0], vocab.metadata)
        raise ValueError("The planning chat format did not expose a tokenized prompt.")
    finally:
        vocab.close()


def messages(request):
    return [{"role": "user", "content": request["prompt"]}]


def plan(request, llama, report, shared=None):
    report("Checking planning context")
    sizing = preflight(request, llama)
    print("Planning preflight:", sizing, flush=True)
    if sizing["needs_split"]:
        return sizing
    context = sizing["context"]
    report(f"Planning · {sizing['prompt_tokens']:,} input + {sizing['output_budget']:,} output reserved · {context:,} context")
    try:
        model = shared(context) if shared else llama(model_path=request["model"], n_ctx=context,
                      n_gpu_layers=request.get("gpu_layers", -1), flash_attn=True, verbose=False)
    except (MemoryError, RuntimeError, ValueError) as exc:
        if context <= sizing["base"] or not (isinstance(exc, MemoryError) or
                any(s in str(exc).lower() for s in ("out of memory", "allocat", "create llama_context", "create context"))):
            raise
        print("Expanded context could not be allocated. Retrying in parts.", flush=True)
        return {**sizing, "needs_split": True, "context_max": sizing["base"]}
    try:
        result = model.create_chat_completion(
            messages=messages(request), max_tokens=sizing["output_budget"], temperature=0.2,
            response_format={"type": "json_object", **({"schema": request["json_schema"]} if request.get("json_schema") else {})},
        )
        choice = result["choices"][0]
        return {**sizing, "text": choice["message"]["content"],
                "finish_reason": choice.get("finish_reason"), "usage": result.get("usage")}
    finally:
        if not shared:
            model.close()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    from llama_cpp import Llama

    def report(stage):
        if request.get("progress"):
            path = Path(request["progress"])
            current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            atomic_write_json(path, {**current, "stage": request.get("section", "") + stage})

    atomic_write_json(sys.argv[2], plan(request, Llama, report))


if __name__ == "__main__":
    main()
