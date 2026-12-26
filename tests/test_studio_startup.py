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
            self.assertEqual(startup.ensure_studio(self.repo, self.config, self.data), "http://127.0.0.1:8768")
        spawn.assert_not_called()

    def test_bridge_uses_shared_external_library_and_only_publishes_port(self):
        studio = self.repo / "studio"
        studio.mkdir()
        web = self.root / "web"
        web.mkdir()
        (studio/"launch.local.json").write_text(json.dumps({
            "config":"config.json", "data":"../my library", "port":8877}), encoding="utf-8")
        with patch.object(startup,"comfy_available",return_value=True), patch.object(startup,"ensure_studio") as ensure:
            startup.start_bridge(self.repo,{"port":8768},web)
            ensure.assert_called_once_with(self.repo,self.config,self.root/"my library",8877)
        self.assertEqual(json.loads((web/"launcher.json").read_text()),{"port":8877})

    def test_bridge_defaults_and_port_validation(self):
        studio = self.repo / "studio"
        studio.mkdir()
        (studio/"config.local.json").write_text("{}", encoding="utf-8")
        with patch.object(startup,"comfy_available",return_value=True), patch.object(startup,"ensure_studio") as ensure:
            startup.start_bridge(self.repo,{},self.root)
            ensure.assert_called_once_with(self.repo,studio/"config.local.json",self.data,8768)
            for bad in [True,0,65536,"8768/other"]:
                with self.assertRaises(ValueError):
                    startup.start_bridge(self.repo,{"port":bad},self.root)
            self.assertEqual(ensure.call_count,1)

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
