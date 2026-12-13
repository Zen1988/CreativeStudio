import copy
import unittest
from studio.release_control import record,audit,require_ready
from tests.test_studio_production import shot_plan


class ReleaseTests(unittest.TestCase):
    def ready(self):
        shot=shot_plan(False)['shots'][0]
        shot['audio']={'sha256':'audio'}
        shot['keyframe']={'sha256':'image','human_quality_reviewed':True}
        shot['keyframe']['quality_review']=record(shot,shot['keyframe'],{'image_quality':True})
        video={'sha256':'video'}
        shot['accepted']={**video,'quality_review':record(shot,video,{'identity':True,'boundary':True,'audio':True})}
        return {'shots':[shot]}

    def test_only_current_reviewed_media_can_be_released(self):
        project=self.ready()
        self.assertTrue(require_ready(project)['ready'])
        for mutate in (
            lambda s:s['accepted'].update(sha256='other_video'),
            lambda s:s.update(motion_prompt='Changed action'),
            lambda s:s['audio'].update(sha256='other_audio'),
            lambda s:s['keyframe'].update(sha256='other_image'),
            lambda s:s['accepted'].pop('quality_review'),
            lambda s:s['accepted']['quality_review']['checks'].update(identity=False),
            lambda s:s['accepted'].update(machine_review={'decision':'repair'}),
        ):
            changed=copy.deepcopy(project)
            mutate(changed['shots'][0])
            with self.assertRaisesRegex(ValueError,'Release quality gate'):
                require_ready(changed)
        self.assertFalse(audit({'shots':[]})['ready'])
