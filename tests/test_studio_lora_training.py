import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest
from PIL import Image
from studio import media,lora_training as lora


class LoraTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        images=[]
        for index in range(5):
            path=self.root/f'{index}.png';Image.new('RGB',(256,256),(index*40,10,20)).save(path)
            images.append({**media.import_file(self.root,str(path),'image'),'role':'full_body_front'})
        self.asset={'id':'lin','kind':'character','name':'Lin','approved':{'version':1,'images':images},'lora_training':None}
        self.data={'trigger':'studio_lin','family':'flux3','steps':1000,'rank':16,'resolution':512,'reviewed_dataset':True,
                   'images':[{**r,'reviewed':True,'caption':'studio_lin, adult woman, front view'} for r in images]}

    def test_dataset_requires_reviewed_unique_single_images(self):
        spec=lora.settings(self.data,self.asset)
        self.assertEqual(spec['base_model'],lora.FAMILIES['flux3'])
        for modify in (lambda d:d.update(reviewed_dataset=False),lambda d:d['images'][0].update(reviewed=False),
                       lambda d:d['images'][0].update(caption='someone'),lambda d:d['images'].append(d['images'][0]),
                       lambda d:d.update(steps=99999),lambda d:d['images'].pop()):
            bad=copy.deepcopy(self.data);modify(bad)
            with self.assertRaises(ValueError):lora.settings(bad,self.asset)

    def test_config_preserves_family_and_safe_training_limits(self):
        spec=lora.settings(self.data,self.asset)
        process=lora.config_for(spec,self.root/'dataset',self.root/'output','test')['config']['process'][0]
        self.assertEqual(process['model']['arch'],'flux3')
        self.assertTrue(process['train']['gradient_checkpointing'])
        self.assertFalse(process['train']['train_text_encoder'])
        self.assertTrue(process['train']['disable_sampling'])

    def test_incomplete_or_non_lora_weights_rejected(self):
        path=self.root/'x.safetensors';path.write_bytes(b'bad')
        with self.assertRaises(ValueError):lora.validate_weights(path)
        header=json.dumps({'lora_A.weight':{'dtype':'F32','shape':[1],'data_offsets':[0,4]},'lora_B.weight':{'dtype':'F32','shape':[1],'data_offsets':[4,8]}}).encode()
        path.write_bytes(struct.pack('<Q',len(header))+header+struct.pack('<ff',0.1,0.2))
        self.assertEqual(lora.validate_weights(path,'flux3')['tensor_count'],2)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):lora.validate_weights(path)

    def test_smoke_runs_cannot_publish_and_models_cannot_cross_families(self):
        with self.assertRaisesRegex(ValueError,'smoke-test'):
            lora.publish({},self.asset,{'steps':3})
        self.assertEqual(lora.model_family('flux3-image-klein-int8-convrot.safetensors'),'flux3')
        self.assertNotEqual(lora.model_family('flux-2-klein-4b-fp8.safetensors'),'flux3')
        with self.assertRaisesRegex(ValueError,'download/configure'):
            lora.require_models({},'flux3')

    def test_batch_review_is_atomic_and_never_trains_or_overwrites(self):
        from studio.store import Store
        from studio.service import Studio
        store = Store(str(self.root / 'store'))
        p = store.create('Review', 'Cast and location.', 'silent')
        studio = Studio(store, type('Engine', (), {'config': {}})())
        second = dict(self.asset, id='room', name='Room', kind='location')
        p = store.update(p['id'], p['revision'], lambda doc: doc['assets'].update(lin=self.asset, room=second))
        room = dict(self.data, target='room', trigger='studio_room', images=[
            dict(v, caption='studio_room, evening') for v in self.data['images'][:4]])
        request = dict(action='save_lora_datasets', datasets=[dict(self.data, target='lin'), room], revision=p['revision'])
        room['reviewed_dataset'] = False
        with self.assertRaisesRegex(ValueError, 'Room'):
            studio.command(p['id'], request)
        self.assertIsNone(store.get(p['id'])['assets']['lin']['lora_training'])
        room['reviewed_dataset'] = True
        result = studio.command(p['id'], request)['project']
        self.assertEqual(result['revision'], p['revision'] + 1)
        for subject in result['assets'].values():
            self.assertTrue(subject['lora_training']['dataset_reviewed'])
        self.assertFalse(store.jobs(p['id']))
        with self.assertRaisesRegex(ValueError, 'already has'):
            studio.command(p['id'], dict(request, revision=result['revision']))

    def test_training_is_a_durable_serialized_job_with_frozen_dataset(self):
        import sys
        from unittest.mock import patch
        from studio.store import Store
        from studio.service import Studio
        store=Store(str(self.root/'store'))
        p=store.create('Training','One character.','silent')
        (self.root/'run.py').write_text('')
        (self.root/'base.safetensors').write_text('placeholder')
        engine=type('Trainer',(),{'config':{'lora_training':{'verified':True,'python':sys.executable,'toolkit':str(self.root),
              'model_paths':{'flux3':dict.fromkeys(('base','vae','text_encoder'),str(self.root/'base.safetensors'))}}}})()
        store.update(p['id'],p['revision'],lambda doc:doc['assets'].update(lin=self.asset))
        studio=Studio(store,engine)
        def action(name,**extra):
            return studio.command(p['id'],{'revision':store.get(p['id'])['revision'],'action':name,'target':'lin',**extra})
        action('save_lora_dataset',**self.data)
        job=action('train_lora')['job']
        self.assertEqual(job['status'],'queued')
        self.assertEqual(job['payload']['snapshot']['assets']['lin']['lora_training']['trigger'],'studio_lin')
        with self.assertRaisesRegex(ValueError,'already has'):
            action('train_lora')
        with self.assertRaisesRegex(ValueError,'Wait for'):
            action('save_lora_dataset',**self.data)
        result={'job_id':job['id'],'weights':{'sha256':'test'},'family':'flux3','steps':1000,'trigger':'studio_lin'}
        with patch('studio.lora_training.train',return_value=result):studio.tick()
        self.assertEqual(store.job(job['id'])['status'],'completed')
        self.assertEqual(store.get(p['id'])['assets']['lin']['lora_runs'][0]['job_id'],job['id'])
        self.assertNotIn('active_lora',store.get(p['id'])['assets']['lin'])

    def test_publishing_rechecks_adapter_and_four_evaluation_images(self):
        path=self.root/'trained.safetensors'
        header=json.dumps({'lora_A.weight':{'dtype':'F32','shape':[1],'data_offsets':[0,4]},'lora_B.weight':{'dtype':'F32','shape':[1],'data_offsets':[4,8]}}).encode()
        path.write_bytes(struct.pack('<Q',len(header))+header+struct.pack('<ff',0.1,0.2))
        weights=lora.validate_weights(path,'flux3')
        config={'image':{'unet_name':'flux3-image-klein-int8-convrot.safetensors'},'lora_training':{'comfy_lora_dir':str(self.root)}}
        run={'steps':1000,'weights':weights,'family':'flux3','trigger':'studio_lin','job_id':'test_run',
             'evaluation':{'images':self.asset['approved']['images'][:4],'model':config['image']['unet_name'],'weights_sha256':weights['sha256'],'adapter_graph_verified':True}}
        binding=lora.publish(config,self.asset,run)
        self.assertTrue(Path(binding['path']).is_file())
        self.assertEqual(binding['family'],'flux3')
        run['evaluation']['images']=run['evaluation']['images'][:3]
        with self.assertRaisesRegex(ValueError,'four held-out'):
            lora.publish(config,self.asset,run)
