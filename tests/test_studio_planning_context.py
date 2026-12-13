import copy
import json
import unittest
from studio.planning_context import plan_context


class PlanningContextTests(unittest.TestCase):
    def test_planner_keeps_approved_facts_and_omits_render_storage_metadata(self):
        project = {"story": "A wolf enters a village", "mode": "music", "answers": {"q": "Night"}, "style": "Ink",
            "assets": {"wolf": {"approved": {"id": "wolf", "name": "Wolf", "kind": "character", "version": 2,
                "description": "Black wolf", "design_spec": {"species": "wolf", "body": "Large quadruped"},
                "images": [{"role": "design_sheet", "path": "PRIVATE_FILE", "sha256": "HASH", "graph_path": "GRAPH"}],
                "voice": {"voice_id": "fixed", "approved": True, "reference": {"path": "VOICE_FILE"}}}}},
            "music": {"lyrics": "words", "source": "external", "prepared": {"path": "MUSIC_FILE", "analysis": {
                "duration": 240, "bpm_estimate": 90, "beat_times": list(range(10000)),
                "energy": [{"time": i, "rms": i%5} for i in range(10000)]}}}}
        before = copy.deepcopy(project)
        result = plan_context(project, {"image_references": 4})
        self.assertEqual(project, before)
        self.assertEqual(result["assets"]["wolf"]["design_spec"]["species"], "wolf")
        self.assertEqual(result["assets"]["wolf"]["version"], 2)
        self.assertEqual(result["assets"]["wolf"]["reference_views"], ["design_sheet"])
        self.assertEqual(result["assets"]["wolf"]["voice"]["voice_id"], "fixed")
        self.assertLessEqual(len(result["music"]["analysis"]["sampled_beat_times"]), 48)
        self.assertLessEqual(len(result["music"]["analysis"]["sampled_energy"]), 24)
        serialized = json.dumps(result)
        for secret in ("PRIVATE_FILE", "MUSIC_FILE", "VOICE_FILE", "sha256", "graph_path"):
            self.assertNotIn(secret, serialized)
        self.assertLess(len(serialized), 5000)


if __name__ == "__main__":
    unittest.main()
