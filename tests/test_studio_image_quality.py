import unittest
from studio.image_quality import validate,require_approval,CATEGORIES


class ImageQualityTests(unittest.TestCase):
    def test_disabled_vision_backend_does_not_load_or_claim_a_pass(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock
        from studio.engine import LiveEngine
        with tempfile.TemporaryDirectory() as root:
            engine=LiveEngine(Path(root),{'image_quality':{'enabled':False,'disabled_reason':'Smart App Control blocked the DLL'}})
            engine.client=Mock()
            result=engine.review_image({}, {}, [], {})
            self.assertEqual(result['decision'],'not_checked')
            engine.client.request.assert_not_called()

    def test_contradictory_pass_cannot_bypass_failures(self):
        value={'decision':'pass','checks':dict.fromkeys(CATEGORIES,'pass'),'issues':[]}
        value['checks']['anatomy']='fail'
        result=validate(value)
        self.assertEqual(result['decision'],'repair')
        with self.assertRaisesRegex(ValueError,'failed visual quality'):
            require_approval({'quality':result},True)

    def test_unknown_quality_requires_real_human_acknowledgement(self):
        for quality in ({'decision':'uncertain'},{'decision':'not_checked'}):
            with self.assertRaisesRegex(ValueError,'not verified'):
                require_approval({'quality':quality},False)
            require_approval({'quality':quality},True)
        with self.assertRaises(ValueError):
            validate({'decision':'pass','checks':{},'issues':[]})

    def test_uncertain_category_is_never_a_pass(self):
        value={'decision':'pass','checks':dict.fromkeys(CATEGORIES,'pass'),'issues':[]}
        value['checks']['identity']='uncertain'
        self.assertEqual(validate(value)['decision'],'uncertain')
