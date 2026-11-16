"""Selective collection must not rerun covered grids or die on NVML telemetry."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from tools import complete_missing_collection as completion

class CompletionPlanTests(unittest.TestCase):
    def test_only_missing_or_unrepaired_grids_are_selected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);repaired=root/'new.hdf5';repaired.touch()
            for value in (1.,.5,.25,.1):
                rows={f'r{r:02d}_c{c:02d}':{'grid_id':f'r{r:02d}_c{c:02d}','status':'success','file':f'episode_{r}_{c}.hdf5'} for r in range(17) for c in range(17)}
                if value==.25:rows['r16_c15']['status']='pending'
                if value==.1:
                    for grid in ('r04_c00','r04_c01'):rows[grid]['status']='pending'
                    rows['r05_c05']['status']='task_failure'
                p=root/f'data/c{completion.tag(value)}_warning_center_checkerboard_20261113_001';p.mkdir(parents=True)
                (p/'collection.json').write_text(json.dumps({'cases':rows,'settings':{'collection_order':list(rows)}}))
            p=root/'outputs/recollections_failed_grids_20261114_001';p.mkdir(parents=True)
            (p/'replacement_manifest.json').write_text(json.dumps({'replacements':[{'clearance_mm':.1,'grid_id':'r05_c05','replacement':{'file':str(repaired),'success':True}}]}))
            with patch.object(completion,'ROOT',root),patch.object(completion,'source_hashes',return_value={}),patch.object(completion,'asset_hashes',return_value={}):
                state=completion.initialize(root/'outputs/test',3)
            self.assertEqual(set(state['cases']),{'0.25/r16_c15','0.10/r04_c00','0.10/r04_c01'})
            self.assertEqual(state['baseline']['0.10']['r05_c05']['origin'],'previous_successful_recollection')
            self.assertEqual(sum(len(v) for v in state['baseline'].values()),1153)
    def test_gpu_telemetry_failure_defers_launch_instead_of_crashing(self):
        with patch.object(completion.subprocess,'run',return_value=SimpleNamespace(returncode=1)):
            self.assertIsNone(completion.memory())
