import unittest
from studio.engine import omit_unused_cleanup


class CleanupTests(unittest.TestCase):
    def test_only_unused_missing_maintenance_branches_are_removed(self):
        graph = {'v': {'class_type': 'VRAMCleanup', 'inputs': {}},
                 'r': {'class_type': 'RAMCleanup', 'inputs': {'anything': ['v', 0]}},
                 'render': {'class_type': 'Render', 'inputs': {}}}
        result, removed = omit_unused_cleanup(graph, {'Render': {}})
        self.assertEqual(set(result), {'render'})
        self.assertEqual(removed, ['r', 'v'])
        self.assertEqual(len(graph), 3)
        graph['render']['inputs']['image'] = ['v', 0]
        with self.assertRaisesRegex(ValueError, 'required workflow'):
            omit_unused_cleanup(graph, {'Render': {}})

    def test_installed_helpers_are_preserved(self):
        graph = {'v': {'class_type': 'VRAMCleanup', 'inputs': {}}}
        self.assertEqual(omit_unused_cleanup(graph, {'VRAMCleanup': {}}), (graph, []))
