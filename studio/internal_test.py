"""Run the release's internal checks and save an explicit scope-aware report."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import unittest

from studio.atomic_write import atomic_write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default="studio_internal_report.json")
    args = parser.parse_args()
    tests = Path(__file__).resolve().parents[1] / "tests"
    sys.path.insert(0, str(tests))
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_studio_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "tests_run": result.testsRun,
              "passed": result.wasSuccessful(), "failures": [(str(test), details) for test, details in result.failures],
              "errors": [(str(test), details) for test, details in result.errors],
              "skipped": [(str(test), reason) for test, reason in result.skipped],
              "scope": {"gpu_rendering": "simulated ComfyUI server; no live model-quality claim",
                        "voice_cloning": "reference/profile persistence tested; real cloning requires local model and user audition",
                        "native_tts": "real installed Windows voice when available",
                        "media": "real FFmpeg audio/video fixtures when available",
                        "review": "structural checks plus simulated vision review; user approval remains required"}}
    report["scope"]["browser_visual_check"] = "Not part of this suite; see the separate browser verification record."
    atomic_write_json(args.report, report)
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
