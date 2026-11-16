"""Model gradients, inference boundaries and true mid-epoch resume."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset_v2 import AbsoluteTcpDataset,Normalizer
from grid_splits import DEFAULT_MANIFEST
from policies import build_policy
from policies.inference import PolicyInference,decode_absolute_actions
from train_policy import train,training_epochs,validate
from unittest_splits_loader import write_batch


def configuration(algorithm):
    model=dict(algorithm=algorithm,observation_horizon=2,action_horizon=8,backbone='resnet18',backbone_weights='none',
        hidden_dim=32,heads=4,layers=1,latent_dim=8,dropout=0.,kl_weight=.1,channels=[16,32,64],
        diffusion_steps=8,inference_steps=4,clip_sample=True,image_size=[24,32])
    options=dict(epochs=2,batch_size=2,learning_rate=.001,weight_decay=0.,num_workers=0,seed=7,
        normalization='standard' if algorithm=='act' else 'minmax',gradient_clip=1.,
        ema_decay=.9 if algorithm=='dp' else 0.,image_size=[24,32],stride=1,log_every=1)
    return dict(model=model,training=options)


def sample_batch():
    generator=torch.Generator().manual_seed(11)
    return dict(observations=dict(rgb=torch.rand(2,2,3,24,32,generator=generator),
                state=torch.rand(2,2,7,generator=generator)),
        actions=torch.rand(2,8,8,generator=generator),
        action_valid=torch.tensor([[True]*8,[True,True,True,False,False,False,False,False]]),
        is_pad=torch.tensor([[False]*8,[False,False,False,True,True,True,True,True]]),
        observation_valid=torch.tensor([[False,True],[True,True]]))


class PolicyModelTests(unittest.TestCase):
    def test_both_policies_backpropagate_and_predict_absolute_chunk_dimensions(self):
        for algorithm in ('act','dp'):
            torch.manual_seed(1)
            model=build_policy(configuration(algorithm)['model'])
            optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            before=(model.model.action_head.weight if algorithm=='act' else model.model.model.final_conv[-1].weight).detach().clone()
            result=model.loss(sample_batch())
            self.assertTrue(torch.isfinite(result['loss']))
            result['loss'].backward();optimizer.step()
            after=model.model.action_head.weight if algorithm=='act' else model.model.model.final_conv[-1].weight
            self.assertFalse(torch.equal(before,after))
            model.eval();observations=sample_batch()['observations']
            first=model.predict(observations,generator=torch.Generator().manual_seed(2))
            second=model.predict(observations,generator=torch.Generator().manual_seed(2))
            self.assertEqual(first.shape,(2,8,8));self.assertTrue(torch.isfinite(first).all())
            torch.testing.assert_close(first,second)

    def test_invalid_padding_values_do_not_affect_either_loss(self):
        batch=sample_batch();changed=copy.deepcopy(batch)
        changed['actions'][~changed['action_valid']]=999.
        for algorithm in ('act','dp'):
            model=build_policy(configuration(algorithm)['model']).eval()
            first=model.loss(batch,generator=torch.Generator().manual_seed(3))['loss']
            second=model.loss(changed,generator=torch.Generator().manual_seed(3))['loss']
            torch.testing.assert_close(first,second,atol=1e-6,rtol=1e-6)

    def test_act_prediction_does_not_access_demonstrated_actions(self):
        model=build_policy(configuration('act')['model']).eval()
        def reject(*args,**kwargs):raise AssertionError('Posterior used during inference')
        model.model.encoder.forward=reject
        self.assertEqual(model.predict(sample_batch()['observations']).shape,(2,8,8))

    def test_diffusion_schedule_and_checkpoint_epoch_schedule(self):
        model=build_policy(configuration('dp')['model'])
        self.assertTrue(all(not p.requires_grad for p in model.model.normalizer.parameters()))
        self.assertTrue(torch.all((model.model.noise_scheduler.alphas_cumprod>0)&(model.model.noise_scheduler.alphas_cumprod<1)))
        self.assertTrue(torch.all(torch.diff(model.model.noise_scheduler.alphas_cumprod)<0))
        self.assertEqual(training_epochs(100,20),set(range(5,101,5)))
        self.assertEqual(training_epochs(100,10),set(range(10,101,10)))


class TrainingLoopTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.data=write_batch(self.root,'data',[('r08_c08',0.,True),('r08_c09',1.,True)])

    def arguments(self,algorithm,output,steps,resume=False):
        config=self.root/(algorithm+'.json')
        if not config.exists():config.write_text(json.dumps(configuration(algorithm)))
        return argparse.Namespace(config=config,data_dirs=[self.data],output_dir=output,clearance_mm=.5,
            split_manifest=DEFAULT_MANIFEST,device='cpu',allow_partial=True,smoke=False,resume=resume,
            max_steps=steps,val_batches=1,epochs=None,batch_size=None,num_workers=None,seed=None,
            backbone=None,no_tensorboard=True)

    def test_act_and_dp_resume_mid_epoch_without_repeating_or_skipping_updates(self):
        for algorithm in ('act','dp'):
            complete=self.root/(algorithm+'_complete');split=self.root/(algorithm+'_split')
            train(self.arguments(algorithm,complete,3))
            train(self.arguments(algorithm,split,1))
            first=torch.load(split/'checkpoints/latest.pt',weights_only=False)
            self.assertEqual((first['next_epoch'],first['next_batch']),(0,1))
            train(self.arguments(algorithm,split,3,resume=True))
            expected=torch.load(complete/'checkpoints/latest.pt',weights_only=False)
            resumed=torch.load(split/'checkpoints/latest.pt',weights_only=False)
            self.assertEqual(resumed['global_step'],3)
            self.assertEqual((resumed['next_epoch'],resumed['next_batch']),(1,1))
            for key in expected['model']:
                torch.testing.assert_close(expected['model'][key],resumed['model'][key],atol=1e-6,rtol=1e-6)
            if algorithm=='dp':
                for key in expected['ema']:
                    torch.testing.assert_close(expected['ema'][key],resumed['ema'][key],atol=1e-6,rtol=1e-6)
            runtime=PolicyInference(split/'checkpoints/latest.pt')
            raw=AbsoluteTcpDataset([self.data],split='train',clearance_mm=.5,observation_horizon=2,
                                   action_horizon=8,require_full_coverage=False)
            batch=next(iter(DataLoader(raw,batch_size=1)))
            requested,accepted=runtime.predict(batch['observations'],batch['observation_valid'])
            self.assertEqual(accepted.shape,(1,8,8));self.assertTrue(np.isfinite(requested).all())
            np.testing.assert_allclose(np.linalg.norm(accepted[...,3:7],axis=-1),1.,atol=1e-6)

    def test_resume_refuses_a_changed_episode_set(self):
        output=self.root/'run';train(self.arguments('act',output,1))
        manifest=self.data/'manifest.json';value=json.loads(manifest.read_text())
        # A growing collection must start a new run, not silently alter epochs.
        new=write_batch(self.root,'additional',[('r00_c00',0.,True)])
        args=self.arguments('act',output,2,resume=True);args.data_dirs.append(new)
        with self.assertRaisesRegex(ValueError,'episode set changed'):train(args)

    def test_zero_quaternion_and_nonfinite_policy_outputs_are_rejected(self):
        raw=AbsoluteTcpDataset([self.data],split='train',clearance_mm=.5,require_full_coverage=False)
        normalizer=Normalizer.fit(raw)
        action=np.array([[.3,0,.1,0,0,0,0,.02]],dtype=np.float32)
        with self.assertRaises(ValueError):decode_absolute_actions(normalizer.transform(action,'action'),normalizer,.09)
        action[0,3]=np.nan
        with self.assertRaises(ValueError):decode_absolute_actions(action,normalizer,.09)

    def test_validation_uses_fixed_noise_without_consuming_training_rng(self):
        raw=AbsoluteTcpDataset([self.data],split='val',clearance_mm=.5,observation_horizon=2,action_horizon=8,require_full_coverage=False)
        loader=DataLoader(raw,batch_size=2,generator=torch.Generator().manual_seed(1))
        model=build_policy(configuration('dp')['model'])
        before=torch.get_rng_state().clone()
        first=validate(model,loader,torch.device('cpu'),[24,32],seed=1)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        second=validate(model,loader,torch.device('cpu'),[24,32],seed=1)
        self.assertEqual(first['metrics'],second['metrics'])
