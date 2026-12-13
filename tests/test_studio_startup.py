import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from studio import startup


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.data = self.repo / "studio_data"
        self.config = self.repo / "config.json"
        self.config.write_text(json.dumps({"llm_python": sys.executable}), encoding="utf-8")
        self.ready = {"service": "creative-studio", "data_id": startup.data_id(self.data)}

    def test_running_studio_is_reused_without_another_worker(self):
        with patch.object(startup, "health", return_value=self.ready), patch.object(startup.subprocess, "Popen") as spawn:
            self.assertEqual(startup.ensure_studio(self.repo, self.config, self.data), "http://127.0.0.1:8767")
        spawn.assert_not_called()

    def test_different_data_library_is_not_silently_opened(self):
        with patch.object(startup, "health", return_value={"service": "creative-studio", "data_id": "another-library"}), patch.object(startup.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError, "another data directory"):
                startup.ensure_studio(self.repo, self.config, self.data)
        spawn.assert_not_called()

    def test_new_worker_uses_original_library_and_writes_owned_pid(self):
        process = Mock(pid=12345)
        process.poll.return_value = None
        with patch.object(startup, "health", side_effect=[None, self.ready]), patch.object(startup.subprocess, "Popen", return_value=process) as spawn:
            startup.ensure_studio(self.repo, self.config, self.data)
        args = spawn.call_args.args[0]
        self.assertIn(str(self.data), args)
        self.assertIn(str(self.config), args)
        self.assertEqual(spawn.call_args.kwargs["cwd"], self.repo)
        self.assertEqual((self.data/"server.pid").read_text(), "12345")

    def test_failed_startup_exposes_log_path(self):
        process = Mock()
        process.poll.return_value = 1
        with patch.object(startup, "health", return_value=None), patch.object(startup.subprocess, "Popen", return_value=process), patch.object(startup.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "studio.log"):
                startup.ensure_studio(self.repo, self.config, self.data)


if __name__ == "__main__":
    unittest.main()
