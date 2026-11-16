import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch.utils.data import DataLoader
from validation_schedule import ValidationBudget,fixed_subset_indices
from train_policy import validate

CONFIG=dict(max_fraction=.05,subset_samples=512,full_every_epochs=20,estimate_margin=1.25)

class BudgetTests(unittest.TestCase):
    def test_credit_is_fraction_of_training_plus_validation(self):
        b=ValidationBudget(CONFIG);b.training_seconds=190
        self.assertAlmostEqual(b.credit,10)
        b.record(10,512)
        self.assertAlmostEqual(b.summary()['validation_fraction'],.05)
        self.assertEqual(b.plan(1,100,87000)[0],'skip')

    def test_actual_overrun_is_reported_and_future_validation_waits(self):
        b=ValidationBudget(CONFIG);b.training_seconds=190;b.record(12,512)
        self.assertTrue(b.summary()['over_budget']);self.assertEqual(b.credit,0)
        b.training_seconds+=190
        self.assertFalse(b.summary()['over_budget']);self.assertGreater(b.credit,0)

    def test_full_is_deferred_until_affordable_and_reserves_final(self):
        b=ValidationBudget(CONFIG);b.training_seconds=6000;b.seconds_per_sample=.004
        self.assertEqual(b.plan(20,100,87000),('subset','full_deferred'))
        self.assertTrue(b.full_pending)
        b.training_seconds=12000
        self.assertEqual(b.plan(21,100,87000)[0],'full')
        b.record(350,87000,full_complete=True,epoch=21)
        self.assertEqual(b.last_full_epoch,21);self.assertFalse(b.full_pending)
        tight=ValidationBudget(CONFIG);tight.training_seconds=9000;tight.seconds_per_sample=.004
        self.assertEqual(tight.plan(90,100,87000)[0],'subset')
        self.assertEqual(tight.plan(100,100,87000)[0],'full')

    def test_100_epoch_schedule_keeps_measured_validation_below_five_percent(self):
        b=ValidationBudget(CONFIG);fulls=[]
        for epoch in range(1,101):
            b.training_seconds+=552
            kind,_=b.plan(epoch,100,87198)
            if kind=='full':b.record(354,87198,full_complete=True,epoch=epoch);fulls.append(epoch)
            elif kind=='subset':b.record(2.1,512)
            self.assertLessEqual(b.summary()['validation_fraction'],.05)
        self.assertEqual(fulls,[20,40,60,80,100])
        self.assertLess(b.summary()['validation_fraction'],.04)

    def test_resume_preserves_costs_pending_full_and_subset_best(self):
        b=ValidationBudget(CONFIG);b.training_seconds=220;b.record(5,512);b.full_pending=True;b.best_subset_loss=.3
        restored=ValidationBudget(CONFIG,b.state_dict())
        self.assertEqual(restored.summary(),b.summary());self.assertEqual(restored.best_subset_loss,.3)
        self.assertEqual(restored.plan(21,100,87000),b.plan(21,100,87000))

    def test_fixed_subset_covers_episodes_and_temporal_bins_without_duplicates(self):
        ends=[20,40,60,80];a=fixed_subset_indices(ends,12,7)
        self.assertEqual(a,fixed_subset_indices(ends,12,7));self.assertEqual(len(a),len(set(a)))
        for start in (0,20,40,60):
            values=[x-start for x in a if start<=x<start+20]
            self.assertEqual(len(values),3)
            for i,value in enumerate(values):self.assertTrue(i*20//3<=value<(i+1)*20//3)
        self.assertEqual(fixed_subset_indices([2,5],512,7),[0,1,2,3,4])

    def test_timer_can_stop_before_fetch_and_never_invents_metrics(self):
        class Model:
            def eval(self):return self
            def loss(self,*a,**kw):raise AssertionError('Model should not execute')
        loader=DataLoader([1,2],batch_size=1,generator=torch.Generator().manual_seed(1))
        with patch('train_policy.time.perf_counter',side_effect=[0.,1.]):
            result=validate(Model(),loader,torch.device('cpu'),[1,1],0,max_seconds=.5)
        self.assertFalse(result['complete']);self.assertEqual(result['metrics'],{});self.assertEqual(result['samples'],0)


class TrainingIntegrationTests(unittest.TestCase):
    def test_subset_full_checkpoint_separation_and_budget_resume_for_both_models(self):
        import argparse
        from train_policy import train
        from unittest_training import configuration
        from unittest_splits_loader import write_batch
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);data=write_batch(root,'data',[('r08_c08',0.,True),('r08_c09',1.,True)])
            for algorithm in ('act','dp'):
                config=configuration(algorithm)
                # A generous budget makes this tiny integration test independent
                # of machine scheduling; production5% math is tested above.
                config['training']['validation_budget']=dict(max_fraction=.9,subset_samples=1,full_every_epochs=2,estimate_margin=1.01)
                path=root/(algorithm+'.json');path.write_text(json.dumps(config));out=root/algorithm
                args=argparse.Namespace(config=path,data_dirs=[data],output_dir=out,clearance_mm=.5,
                    split_manifest=__import__('grid_splits').DEFAULT_MANIFEST,device='cpu',allow_partial=True,
                    smoke=False,resume=False,max_steps=3,val_batches=None,epochs=None,batch_size=None,
                    num_workers=None,seed=None,backbone=None,no_tensorboard=True)
                first=train(args)
                self.assertTrue((out/'checkpoints/best_subset.pt').exists())
                self.assertFalse((out/'checkpoints/best_val.pt').exists())
                saved=torch.load(out/'checkpoints/latest.pt',weights_only=False)
                self.assertIn('validation_budget',saved)
                self.assertGreater(saved['validation_budget']['training_seconds'],0)
                plan=(out/'validation_subset.json').read_bytes()
                args.resume=True;args.max_steps=None
                final=train(args)
                self.assertEqual((out/'validation_subset.json').read_bytes(),plan)
                self.assertTrue(final['final_full_validation_completed'])
                self.assertTrue((out/'checkpoints/best_val.pt').exists())
                events=[json.loads(x) for x in (out/'metrics.jsonl').read_text().splitlines()]
                self.assertTrue(any(x['kind']=='val_subset' and not x['complete'] for x in events))
                self.assertTrue(any(x['kind']=='val_full' and x['complete'] for x in events))
                latest=torch.load(out/'checkpoints/latest.pt',weights_only=False)
                self.assertGreaterEqual(latest['validation_budget']['training_seconds'],saved['validation_budget']['training_seconds'])

    def test_subset_covering_entire_small_val_is_reported_as_full(self):
        import argparse
        from train_policy import train
        from unittest_training import configuration
        from unittest_splits_loader import write_batch
        from grid_splits import DEFAULT_MANIFEST
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);data=write_batch(root,'data',[('r08_c08',0.,True),('r08_c09',1.,True)])
            config=configuration('act');config['training']['epochs']=1
            config['training']['validation_budget']=dict(CONFIG,max_fraction=.9)
            path=root/'config.json';path.write_text(json.dumps(config));out=root/'run'
            args=argparse.Namespace(config=path,data_dirs=[data],output_dir=out,clearance_mm=.5,
                split_manifest=DEFAULT_MANIFEST,device='cpu',allow_partial=True,smoke=False,resume=False,
                max_steps=None,val_batches=None,epochs=None,batch_size=None,num_workers=None,seed=None,
                backbone=None,no_tensorboard=True)
            report=train(args)
            self.assertTrue(report['final_full_validation_completed'])
            self.assertTrue((out/'checkpoints/best_val.pt').exists())
            self.assertFalse((out/'checkpoints/best_subset.pt').exists())

if __name__=='__main__':unittest.main()
