"""Check the subprocess contract against llama-cpp's supported call shape."""

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from studio import llm_worker


class WorkerTests(unittest.TestCase):
    def test_worker_uses_supported_chat_arguments_and_closes_the_model(self):
        closed = []

        class FakeLlama:
            def __init__(self, model_path, n_ctx, n_gpu_layers, flash_attn, verbose):
                self.model_path = model_path

            def tokenize(self, text, add_bos=True):
                return list(text)

            # Intentionally matches the installed chat API without unsupported
            # chat_template_kwargs. It must fail if the worker reintroduces it.
            def create_chat_completion(self, messages, max_tokens, temperature, response_format):
                return {"choices": [{"message": {"content": '{"assets":[],"questions":[],"style":"Ink"}'}}]}

            def close(self):
                closed.append(True)

        module = types.ModuleType("llama_cpp")
        module.Llama = FakeLlama
        with tempfile.TemporaryDirectory() as root:
            request, output = Path(root) / "request.json", Path(root) / "result.json"
            request.write_text(json.dumps({"model": "test-model.gguf", "prompt": "Test"}), encoding="utf-8")
            with patch.dict(sys.modules, {"llama_cpp": module}), patch.object(sys, "argv", ["worker", str(request), str(output)]):
                llm_worker.main()
            self.assertIn("assets", json.loads(output.read_text())["text"])
            self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
