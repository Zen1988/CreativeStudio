import unittest

from studio import contracts, storyline
from tests.test_studio_production import extracted, shot_plan


class EntityStateTests(unittest.TestCase):
    def setUp(self):
        self.assets = {a['id']: {**a, 'approved': {'images': []}} for a in extracted()['assets']}

    def test_prop_operating_state_and_missing_character_status(self):
        value = shot_plan(False)
        for shot in value['shots']:
            for field in ('incoming', 'outgoing'):
                state = shot[field]
                state.update(cast=[], outfits={}, positions={}, mechanisms={'key': 'turning', 'lin': 'missing'})
        result = contracts.plan(value, self.assets)
        self.assertEqual(result[0]['incoming']['mechanisms'], {'key': 'turning'})
        self.assertEqual(result[0]['incoming']['entity_states'], {'lin': 'missing'})

    def test_unknown_entity_is_rejected(self):
        value = shot_plan(False)
        value['shots'][0]['incoming']['entity_states'] = {'unknown': 'missing'}
        with self.assertRaisesRegex(ValueError, 'selected approved assets'):
            contracts.plan(value, self.assets)

    def test_schema_limits_keys_by_asset_kind(self):
        row = {'id': 'one', 'duration': 2, 'relation': 'new_scene', 'asset_ids': ['tower', 'lin', 'key'], 'location_id': 'tower', 'cast': []}
        schema = storyline.details_schema([row], {'assets': self.assets, 'mode': 'music'})
        maps = schema['properties']['shots']['items'][0]['properties']['incoming']['properties']
        self.assertEqual(set(maps['mechanisms']['properties']), {'key'})
        self.assertEqual(maps['positions']['properties'], {})
        self.assertEqual(set(maps['entity_states']['properties']), {'tower', 'lin', 'key'})

    def test_continuing_batch_inherits_exact_previous_state(self):
        row = {'id': 'one', 'duration': 2, 'relation': 'continue', 'asset_ids': ['tower', 'lin', 'key'], 'location_id': 'tower', 'cast': ['lin']}
        previous = shot_plan(False)['shots'][0]['outgoing']
        schema = storyline.details_schema([row], {'assets': self.assets, 'mode': 'music'}, previous)
        self.assertEqual(schema['properties']['shots']['items'][0]['properties']['incoming'], {'const': previous})
