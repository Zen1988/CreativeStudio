"""Check the subprocess contract against llama-cpp's supported call shape."""

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from studio import llm_worker
from studio.planning_context import read_reply, PlanningOverflow


class WorkerTests(unittest.TestCase):
    def test_real_film_budget_and_model_limits(self):
        request = {"context":16384, "max_tokens":2100}
        metadata = {"general.architecture":"gemma4", "gemma4.context_length":"262144"}
        result = llm_worker.choose_context(request, 16026, metadata)
        self.assertEqual((result["context"], result["output_budget"]), (20480, 2100))
        self.assertFalse(result["needs_split"])
        self.assertEqual(llm_worker.choose_context(request, 13000, metadata)["context"], 16384)
        self.assertEqual(llm_worker.choose_context(request, 100, {**metadata, "gemma4.context_length":8192})["context"],8192)
        self.assertTrue(llm_worker.choose_context(request, 16026, {})["needs_split"])
        self.assertTrue(llm_worker.choose_context(request, 33000, metadata)["needs_split"])

    def test_oversize_skips_weights_and_allocation_failure_caps_retry(self):
        request = {"model":"test", "max_tokens":2100}
        with patch.object(llm_worker,"preflight",return_value={"needs_split":True,"context_max":16384,"required":18638}):
            with self.assertRaises(PlanningOverflow):
                read_reply(llm_worker.plan(request, None, lambda _:None))
        sized = {"needs_split":False, "prompt_tokens":16026, "context":20480, "context_max":32768,
                 "base":16384, "output_budget":2100, "required":18638}
        def fail(**kwargs):
            raise ValueError("Failed to create llama_context")
        with patch.object(llm_worker,"preflight",return_value=sized):
            with self.assertRaises(PlanningOverflow) as error:
                read_reply(llm_worker.plan(request, fail, lambda _:None))
        self.assertEqual(error.exception.limit, 16384)

    def test_worker_uses_supported_chat_arguments_and_closes_the_model(self):
        closed = []

        class FakeLlama:
            def __init__(self, model_path, n_ctx, n_gpu_layers, verbose, flash_attn=False, vocab_only=False):
                self.model_path = model_path
                self.vocab_only = vocab_only
                self.metadata = {}

            def tokenize(self, text, add_bos=True):
                return list(text)

            # Intentionally matches the installed chat API without unsupported
            # chat_template_kwargs. It must fail if the worker reintroduces it.
            def create_chat_completion(self, messages, max_tokens, temperature=None, response_format=None):
                if self.vocab_only:
                    return self.create_completion(prompt=[1,2]+self.tokenize(messages[0]["content"].encode()))
                return {"choices": [{"message": {"content": '{"assets":[],"questions":[],"style":"Ink"}'}}]}

            def close(self):
                closed.append(self.vocab_only)

        module = types.ModuleType("llama_cpp")
        module.Llama = FakeLlama
        with tempfile.TemporaryDirectory() as root:
            request, output = Path(root) / "request.json", Path(root) / "result.json"
            request.write_text(json.dumps({"model": "test-model.gguf", "prompt": "Test"}), encoding="utf-8")
            with patch.dict(sys.modules, {"llama_cpp": module}), patch.object(sys, "argv", ["worker", str(request), str(output)]):
                llm_worker.main()
            self.assertIn("assets", json.loads(output.read_text())["text"])
            self.assertEqual(json.loads(output.read_text())["prompt_tokens"], 6)
            self.assertEqual(closed, [True,False])


if __name__ == "__main__":
    unittest.main()
