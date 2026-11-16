import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from tools import replay_repair_campaign as campaign

class ReplayRepairTests(unittest.TestCase):
 def inventory(self):
  return dict(source_manifest='original.json',groups=[dict(clearance_mm=v,contract_sha256='contract',cases=[dict(grid_id=f'r{r:02d}_c{c:02d}',file=f'/source/{v}/{r}/{c}.hdf5') for r in range(17) for c in range(17)]) for v in (1.,.5,.25,.1)])
 def test_inventory_rejects_missing_duplicate_and_wrong_clearance(self):
  good=self.inventory();self.assertEqual(len(campaign.validate_inventory(good)),1156)
  for mode in ('missing','duplicate','clearance'):
   data=self.inventory()
   if mode=='missing':data['groups'][0]['cases'].pop()
   if mode=='duplicate':data['groups'][0]['cases'][-1]=data['groups'][0]['cases'][0]
   if mode=='clearance':data['groups'][0]['clearance_mm']=.2
   with self.assertRaises(ValueError):campaign.validate_inventory(data)
 def scenario(self,missing_row=False):
  with tempfile.TemporaryDirectory() as directory:
   out=Path(directory);inv=self.inventory();campaign.save(out/'inventory.json',inv)
   cases={campaign.key(g['clearance_mm'],c['grid_id']):dict(c,clearance_mm=g['clearance_mm'],state='verified_original',history=[]) for g in inv['groups'] for c in g['cases']}
   selected=cases['0.50/r00_c00'];selected['state']='replay_pending';worker=out/'external';worker.mkdir()
   job=dict(id=0,kind='replay_original',state='external_benchmark',cases=[dict(grid_id='r00_c00',file=selected['file'])],clearance_mm=.5,directory=str(worker),lane=0,started_unix_s=0)
   state=dict(pid=999999999,cases=cases,jobs=[job],started_unix_s=0);campaign.save(out/'status.json',state);campaign.save(worker/'status.json',dict(state='running'))
   def finish(_):campaign.save(worker/'status.json',dict(state='completed',rows=[] if missing_row else [dict(grid_id='r00_c00',source_file=selected['file'],task_success=True)],wall_s=1.))
   with patch('sys.argv',['campaign','--output_dir',str(out),'--resume']),patch.object(campaign,'ROOT',out),patch.object(campaign.time,'sleep',side_effect=finish) as sleep,patch.object(campaign.subprocess,'Popen') as spawn:
    if missing_row:
     with self.assertRaisesRegex(RuntimeError,'Incomplete replay'):campaign.main()
    else:campaign.main()
    self.assertEqual(sleep.call_count,1);spawn.assert_not_called()
   final=json.loads((out/'status.json').read_text())
   self.assertEqual(final['state'],'error' if missing_row else 'completed')
   self.assertEqual(final['verified_total'],1155 if missing_row else 1156)
 def test_resumed_external_worker_is_waited_for_without_duplicate_launch(self):self.scenario()
 def test_completed_worker_with_missing_row_cannot_certify_coverage(self):self.scenario(missing_row=True)

 def test_complete_failed_expert_outcomes_are_preserved_as_task_failures(self):
  with tempfile.TemporaryDirectory() as directory:
   out=Path(directory);inv=self.inventory();campaign.save(out/'inventory.json',inv)
   cases={campaign.key(g['clearance_mm'],c['grid_id']):dict(c,clearance_mm=g['clearance_mm'],state='verified_original',history=[]) for g in inv['groups'] for c in g['cases']}
   selected=[cases['0.10/r00_c00'],cases['0.10/r00_c01']]
   for case in selected:case['state']='recollect_running'
   worker=out/'collector';worker.mkdir();job=dict(id=0,kind='recollect',state='running',cases=selected,clearance_mm=.1,directory=str(worker),lane=0,started_unix_s=0)
   campaign.save(out/'status.json',dict(pid=999999999,cases=cases,jobs=[job],started_unix_s=0))
   campaign.save(worker/'collection_summary.json',dict(state='error',error='Some episodes failed',episodes=[dict(grid_id=c['grid_id'],file=f'episode_{i}.hdf5',structure_valid=True,episode_success=False) for i,c in enumerate(selected)]))
   with patch('sys.argv',['campaign','--output_dir',str(out),'--resume']),patch.object(campaign,'ROOT',out),patch.object(campaign.subprocess,'Popen') as spawn:campaign.main();spawn.assert_not_called()
   final=json.loads((out/'status.json').read_text());self.assertEqual(final['state'],'needs_engineering_fix');self.assertEqual(final['verified_total'],1154)
   for name in ('0.10/r00_c00','0.10/r00_c01'):
    case=final['cases'][name];self.assertEqual(case['state'],'needs_expert_fix');self.assertFalse(case['history'][-1]['episode_success'])

 def test_repair_cannot_recollect_an_already_verified_position(self):
  with tempfile.TemporaryDirectory() as directory:
   out=Path(directory);inv=self.inventory();campaign.save(out/'inventory.json',inv)
   cases={campaign.key(g['clearance_mm'],c['grid_id']):dict(c,clearance_mm=g['clearance_mm'],state='verified_original',history=[]) for g in inv['groups'] for c in g['cases']}
   original=dict(pid=999999999,cases=cases,jobs=[],started_unix_s=0);campaign.save(out/'status.json',original)
   with patch('sys.argv',['campaign','--output_dir',str(out),'--resume','--repair_cases','0.10/r00_c00','--repair_reason','diagnosis']),patch.object(campaign,'ROOT',out):
    with self.assertRaisesRegex(ValueError,'only actual failed'):campaign.main()
   self.assertEqual(json.loads((out/'status.json').read_text()),original)

if __name__=='__main__':unittest.main()
