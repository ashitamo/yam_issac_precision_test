"""Certification conditions never rewrite original collection outcomes."""
import copy
import unittest
from validate_absolute_tcp import summarize


class ProcessResetTests(unittest.TestCase):
    def inputs(self):
        original=dict(num_envs=2,passed=False,replay_requested=True,episodes=[
            dict(env_id=i,grid_id=str(i),episode_success=True,structure_valid=True) for i in (1,0)])
        replay=dict(source_matches_current=True,passed=True,command_mode='tcp',reset_mode='fresh',rows=[
            dict(env_id=i,grid_id=str(i),replay_success=True,passed=True,max_position_difference_m=0.) for i in range(2)])
        return original,replay

    def test_fresh_condition_is_separate_from_failed_warm_summary(self):
        original,replay=self.inputs()
        before=copy.deepcopy(original)
        result=summarize(original,replay)
        self.assertTrue(result['passed'])
        self.assertFalse(result['original_summary_passed'])
        self.assertEqual(original,before)

    def test_original_failure_cannot_be_relabelled_by_replay(self):
        original,replay=self.inputs()
        original['episodes'][0]['episode_success']=False
        self.assertFalse(summarize(original,replay)['passed'])
        original,replay=self.inputs()
        replay['source_matches_current']=False
        self.assertFalse(summarize(original,replay)['passed'])

    def test_missing_duplicate_or_mismatched_rows_are_rejected(self):
        for rows in ([0],[0,0],[0,2],[0,1]):
            original,replay=self.inputs()
            template=replay['rows'][0]
            replay['rows']=[dict(template,env_id=i) for i in rows]
            with self.assertRaises(ValueError):
                summarize(original,replay)

    def test_other_replay_conditions_cannot_be_certified_as_fresh_tcp(self):
        for change in (dict(command_mode='joint'),dict(reset_mode='simulation'),dict(reset_mode='state')):
            original,replay=self.inputs()
            replay.update(change)
            with self.assertRaises(ValueError):
                summarize(original,replay)
