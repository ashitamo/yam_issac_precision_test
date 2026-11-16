"""Fresh-process collection order and bounded pilot gate."""
import unittest
import hashlib
import tempfile
from pathlib import Path
from collect_dataset import collection_order,pilot_gate,pilot_blocks_expansion,allow_supervisor_revision,source_hashes
from grid_splits import load_manifest


class CollectionPlanTests(unittest.TestCase):
    def test_pilot_covers_fixed_train_and_val_before_remaining_grid(self):
        m=load_manifest();order=collection_order(m)
        self.assertEqual(len(order),289);self.assertEqual(len(set(order)),289)
        self.assertEqual(order[:32:2],m['groups']['rollout_train'])
        self.assertEqual(order[1:32:2],m['groups']['rollout_val'])
        self.assertEqual(set(order),set(m['groups']['final_all']))

    def test_gate_requires_all_32_original_successes(self):
        order=collection_order(load_manifest())
        cases={grid:dict(status='pending') for grid in order}
        self.assertEqual(pilot_gate(cases,order),'pending')
        for grid in order[:32]:cases[grid]['status']='success'
        self.assertEqual(pilot_gate(cases,order),'passed')
        cases[order[9]]['status']='task_failure'
        self.assertEqual(pilot_gate(cases,order),'failed')

    def test_explicit_continuation_preserves_failed_gate_and_never_skips_pending(self):
        order=collection_order(load_manifest())
        cases={grid:dict(status='pending') for grid in order}
        self.assertTrue(pilot_blocks_expansion(cases,order,True))
        for grid in order[:32]:cases[grid]['status']='success'
        cases[order[0]]['status']='task_failure'
        self.assertTrue(pilot_blocks_expansion(cases,order))
        self.assertFalse(pilot_blocks_expansion(cases,order,True))
        self.assertEqual(pilot_gate(cases,order),'failed')

    def test_supervisor_revision_keeps_original_snapshot_and_rejects_producer_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);old=directory/'source_snapshot/collect_dataset.py'
            old.parent.mkdir();old.write_bytes(b'original supervisor')
            frozen=source_hashes();previous=dict(frozen)
            previous['collect_dataset.py']=hashlib.sha256(old.read_bytes()).hexdigest()
            state={'sources':dict(previous)}
            altered=dict(frozen);altered['env_expert.py']='different producer'
            with self.assertRaises(RuntimeError):allow_supervisor_revision(directory,state,altered)
            self.assertEqual(state['sources'],previous)
            allow_supervisor_revision(directory,state,frozen)
            self.assertEqual(old.read_bytes(),b'original supervisor')
            self.assertEqual(state['sources'],frozen)
            self.assertEqual(len(state['supervisor_revisions']),1)
            self.assertTrue((directory/'supervisor_revisions/001/revision.json').exists())
