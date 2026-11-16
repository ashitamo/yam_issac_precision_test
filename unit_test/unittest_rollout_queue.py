import unittest
from tools.run_policy_rollouts import aggregate
from grid_splits import load_manifest

class QueueTests(unittest.TestCase):
    def rows(self):
        split=load_manifest();ids=split['groups']['rollout_train']+split['groups']['rollout_val']
        rows=[dict(grid_id=g,group='train' if i<16 else 'val',state='completed',task_success=i<16,
                   reason='success' if i<16 else 'policy_timeout',preinsertion=None) for i,g in enumerate(ids)]
        return rows,ids
    def test_full32_groups_and_missing_alignment(self):
        rows,ids=self.rows();s=aggregate(rows,ids)
        self.assertEqual(s['train']['task_success_rate'],1)
        self.assertEqual(s['val']['task_success_rate'],0)
        self.assertEqual(s['all']['timeouts'],16)
        self.assertEqual(s['all']['preinsertion_missing'],32)
        self.assertIsNone(s['all']['preinsertion_xy_mean_m'])
    def test_duplicate_missing_or_running_is_rejected(self):
        rows,ids=self.rows()
        for changed in (rows[:-1],rows[:-1]+[rows[0]],[dict(r,state='running') for r in rows]):
            with self.assertRaises(ValueError):aggregate(changed,ids)

class EndToEndQueueTests(unittest.TestCase):
    def test_all32_batches_write_one_completed_event(self):
        import tempfile,json
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from tools.run_policy_rollouts import process
        from grid_splits import digest
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);request=root/'rollout_requests/epoch_010.json';request.parent.mkdir()
            checkpoint=root/'epoch_010.pt';checkpoint.write_bytes(b'fixed checkpoint')
            split=load_manifest();ids=split['groups']['rollout_train']+split['groups']['rollout_val']
            request.write_text(json.dumps(dict(state='pending_runner',checkpoint=str(checkpoint),grid_ids=ids,split_manifest_sha256=digest(split))))
            args=SimpleNamespace(batch_envs=4,infra_attempts=2,device='cuda:0',min_free_mib=1,scope='development_32',wandb=False)
            def worker(checkpoint,out,batch,args,stop):
                return [dict(grid_id=g,group='train' if g in split['groups']['rollout_train'] else 'val',state='completed',task_success=False,preinsertion=None,reason='policy_timeout') for g in batch]
            with patch('tools.run_policy_rollouts.ROOT',root),patch('tools.run_policy_rollouts.free_memory',return_value=20000),patch('tools.run_policy_rollouts.worker',side_effect=worker) as fake:
                process(request,args)
                self.assertEqual(fake.call_count,8)
            self.assertEqual(json.loads(request.read_text())['state'],'completed')
            event=json.loads((root/'rollout_metrics.jsonl').read_text())
            self.assertEqual(event['summary']['all']['completed'],32)
            self.assertEqual(event['summary']['all']['timeouts'],32)

class SmallQueueTests(unittest.TestCase):
    def test_onepoint_request_never_expands_into_full_grid(self):
        import tempfile,json
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from tools.run_policy_rollouts import process
        from grid_splits import digest
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);request=root/'rollout_requests/epoch_010.json';request.parent.mkdir()
            checkpoint=root/'epoch_010.pt';checkpoint.write_bytes(b'fixed checkpoint');split=load_manifest()
            request.write_text(json.dumps(dict(schema='yam_rollout_request_v2',scope='development_subset',runtime_profile='fast_cpu16',execution_horizon=1,state='pending_runner',checkpoint=str(checkpoint),grid_ids=['r08_c08'],split_manifest_sha256=digest(split))))
            args=SimpleNamespace(batch_envs=4,infra_attempts=2,device='cuda:0',min_free_mib=1,scope='development_32',wandb=False)
            def worker(checkpoint,out,batch,args,stop):
                self.assertEqual(batch,['r08_c08']);self.assertEqual(args.runtime_profile,'fast_cpu16');self.assertEqual(args.execution_horizon,1)
                return [dict(grid_id='r08_c08',group='train',state='completed',task_success=False,preinsertion=None,reason='policy_timeout')]
            with patch('tools.run_policy_rollouts.ROOT',root),patch('tools.run_policy_rollouts.free_memory',return_value=20000),patch('tools.run_policy_rollouts.worker',side_effect=worker) as fake:
                process(request,args);self.assertEqual(fake.call_count,1)
            event=json.loads((root/'rollout_metrics.jsonl').read_text())
            self.assertEqual(event['scope'],'development_subset');self.assertEqual(event['summary']['all']['total'],1)
            self.assertEqual(event['summary']['val']['total'],0)

if __name__=='__main__':unittest.main()
