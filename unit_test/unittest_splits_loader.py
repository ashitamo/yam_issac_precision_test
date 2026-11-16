"""Split leakage, causal windows, schema integrity and train-only statistics."""
import copy
import json
from pathlib import Path
import pickle
import shutil
import tempfile
import unittest

import h5py
import numpy as np
import torch

from env_dataset import EpisodeRecorder
from grid_splits import DEFAULT_MANIFEST,build_manifest,digest,load_manifest,validate_manifest
from dataset_v2 import AbsoluteTcpDataset,EmptySplitError,Normalizer,POLICY_KEYS,build_index
from unittest_recorder import state,frame


def write_batch(root,name,examples,*,clearance=.5,source='a',short_terminal=False,profile='baseline'):
    directory=Path(root)/name
    directory.mkdir()
    common=dict(action_schema='base_absolute_tcp_pose_opening_v2',clearance_mm=clearance,
        source_sha256={'fixture.py':source*64},policy_observation_keys=sorted(POLICY_KEYS),
        privileged_not_policy_input=True,physics_dt_s=1/480,policy_period_s=1/30,servo_period_s=1/240,solver_profile=profile,
        robot_config=dict(gripper_joint_open_m=-.0475,gripper_contact_overlap_m=.001039,arm_effort_limit_sim=10.))
    (directory/'environment_config.json').write_text(json.dumps(common))
    points={p['grid_id']:p for p in load_manifest()['points']}
    entries=[]
    for number,(grid_id,value,success) in enumerate(examples):
        path=directory/f'episode_{number}.hdf5'
        metadata=dict(common,grid_id=grid_id,initial_state=dict(privileged=dict(hole_position_base=points[grid_id]['hole_position_m'])))
        writer=EpisodeRecorder(path,metadata)
        obs=state(0.)
        obs['joint_position'][:]=value
        writer.begin(obs,frame(0.,1))
        start=0.
        for i in range(4):
            count=1 if short_terminal and i==3 else 8
            end=start+count/240
            obs=state(end)
            obs['joint_position'][:]=999. if i==3 else value+(i+1)*.01
            a=np.array([.3+value+i*.001,0.,.1,0.,0.,0.,1.,.02])
            servo=np.zeros((count,7));servo[:,-1]=.02
            native=np.zeros((count,8));native[:,6:]=-.5*(.02+.001039)
            writer.append(a,a[:7],obs,frame(end,i+2),servo_actions=servo,
                servo_timestamps=start+np.arange(count)/240,servo_joint_positions=np.zeros((count,6)),
                servo_native_targets=native,servo_feedforwards=np.ones((count,6)),
                servo_drive_limits=np.full((count,6),9.),terminated=i==3,truncated=False,reward=float(i==3))
            start=end
        writer.finish(success=success,reason='success' if success else 'failure')
        entries.append(dict(file=path.name,grid_id=grid_id,episode_success=success,structure_valid=True,transitions=4))
    (directory/'manifest.json').write_text(json.dumps(dict(schema='yam_absolute_tcp_rgbd_v2',split='unassigned',episodes=entries)))
    return directory


class SplitManifestTests(unittest.TestCase):
    def test_frozen_manifest_matches_generator_and_partitions_all_positions(self):
        m=load_manifest()
        self.assertEqual(m,build_manifest())
        self.assertEqual(len(m['groups']['train']),145)
        self.assertEqual(len(m['groups']['val']),144)
        self.assertIn('r08_c08',m['groups']['train'])
        self.assertFalse(set(m['groups']['train'])&set(m['groups']['val']))
        self.assertEqual(len(m['groups']['final_all']),289)
        for role in ('train','val'):
            ids=m['groups']['rollout_'+role]
            self.assertEqual(len(set(ids)),16)
            self.assertTrue(set(ids)<=set(m['groups'][role]))
        for role in ('train','val','rollout_train','rollout_val','final_all'):
            view=json.loads((DEFAULT_MANIFEST.parent/f'{role}.json').read_text())
            self.assertEqual(view['grid_ids'],m['groups'][role])
            self.assertEqual(view['manifest_sha256'],digest(m))

    def test_manifest_rejects_overlap_parity_and_independent_test_mislabel(self):
        for change in ('overlap','parity','holdout'):
            m=copy.deepcopy(build_manifest())
            if change=='overlap':m['groups']['val'][0]=m['groups']['train'][0]
            if change=='parity':m['points'][0]['split']='val'
            if change=='holdout':m['final_evaluation']['independent_holdout']=True
            with self.assertRaises(ValueError):validate_manifest(m)


class DatasetLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.directory=write_batch(self.root,'batch',[('r08_c08',0.,True),('r08_c09',1.,True)])

    def dataset(self,split='train',**kwargs):
        return AbsoluteTcpDataset([self.directory],split=split,clearance_mm=.5,require_full_coverage=False,**kwargs)

    def test_split_is_by_grid_not_frames_and_policy_has_no_privileged_inputs(self):
        train,val=self.dataset(),self.dataset('val')
        self.assertEqual(len(train),4);self.assertEqual(len(val),4)
        self.assertEqual(train[0]['grid_id'],'r08_c08');self.assertEqual(val[0]['grid_id'],'r08_c09')
        sample=train[0]
        self.assertEqual(set(sample['observations']),{'rgb','state'})
        self.assertEqual(sample['observations']['rgb'].dtype,torch.float32)
        self.assertGreaterEqual(sample['observations']['rgb'].min(),0)
        self.assertLessEqual(sample['observations']['rgb'].max(),1)
        np.testing.assert_allclose(sample['actions'][0].numpy(),[.3,0,.1,0,0,0,1,.02])

    def test_histories_are_causal_and_padding_stays_inside_episode(self):
        dataset=self.dataset(observation_horizon=3,action_horizon=3)
        first,last=dataset[0],dataset[-1]
        self.assertEqual(first['observation_valid'].tolist(),[False,False,True])
        self.assertEqual(first['observations']['state'][:,:6].tolist(),[[0.]*6]*3)
        self.assertEqual(last['action_valid'].tolist(),[True,False,False])
        self.assertEqual(last['is_pad'].tolist(),[False,True,True])
        torch.testing.assert_close(last['actions'][0],last['actions'][2])
        self.assertTrue(torch.all(last['observations']['state'][:,:6]<1.))
        self.assertEqual(last['observation_valid'].tolist(),[True,True,True])
        self.assertAlmostEqual(float(last['observation_timestamp_s'][-1]),3/30)
        self.assertEqual(len(pickle.loads(pickle.dumps(dataset))),4)

    def test_act_and_dp_use_same_raw_action_contract_with_different_horizons(self):
        act=self.dataset(observation_horizon=1,action_horizon=3)
        dp=self.dataset(observation_horizon=2,action_horizon=4)
        self.assertEqual(act[0]['actions'].shape,(3,8));self.assertEqual(dp[0]['actions'].shape,(4,8))
        torch.testing.assert_close(act[0]['actions'],dp[0]['actions'][:3])
        torch.testing.assert_close(act[0]['observations']['state'][-1],dp[0]['observations']['state'][-1])

    def test_formal_loader_requires_complete_coverage_and_empty_val_has_no_fallback(self):
        with self.assertRaisesRegex(ValueError,'Incomplete split coverage'):
            AbsoluteTcpDataset([self.directory],split='train',clearance_mm=.5)
        other=write_batch(self.root,'train_only',[('r00_c00',0.,True)])
        episodes,audit=build_index([other],split='val',clearance_mm=.5)
        self.assertFalse(episodes);self.assertEqual(audit['available_positions'],0)
        with self.assertRaises(EmptySplitError):
            AbsoluteTcpDataset([other],split='val',clearance_mm=.5,require_full_coverage=False)
        with self.assertRaises(ValueError):
            AbsoluteTcpDataset([other],split='final_all',clearance_mm=.5)

    def test_short_terminal_transition_is_valid_and_does_not_use_terminal_observation(self):
        other=write_batch(self.root,'short',[('r00_c00',0.,True)],short_terminal=True)
        dataset=AbsoluteTcpDataset([other],split='train',clearance_mm=.5,require_full_coverage=False)
        self.assertEqual(len(dataset),4)
        self.assertLess(float(dataset[-1]['observations']['state'].max()),1.)

    def test_failure_labels_are_preserved_and_not_used_for_training(self):
        other=write_batch(self.root,'failed',[('r00_c00',0.,False)])
        before=(other/'manifest.json').read_bytes()
        episodes,audit=build_index([other],split='train',clearance_mm=.5)
        self.assertFalse(episodes)
        self.assertEqual(audit['excluded'][0]['reason'],'original_task_failure')
        self.assertEqual(before,(other/'manifest.json').read_bytes())
        raw=json.loads(before);raw['episodes'][0]['episode_success']=True
        (other/'manifest.json').write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError,'success labels'):
            build_index([other],split='train',clearance_mm=.5)

    def test_normalization_is_train_only_and_excludes_terminal_or_padded_frames(self):
        train,val=self.dataset(observation_horizon=3,action_horizon=8),self.dataset('val')
        stats=Normalizer.fit(train)
        self.assertEqual(stats.stats['action']['count'],4)
        self.assertEqual(stats.stats['state']['count'],4)
        self.assertAlmostEqual(stats.stats['state']['max'][0],.03,places=6)
        self.assertEqual(stats.stats['training_grid_ids'],['r08_c08'])
        with self.assertRaises(ValueError):Normalizer.fit(val)
        for mode in ('standard','minmax'):
            norm=Normalizer(stats.stats,mode)
            normalized=self.dataset('val',normalizer=norm)
            raw=val[0]['actions'].numpy()
            np.testing.assert_allclose(norm.inverse(normalized[0]['actions'].numpy(),'action'),raw,atol=2e-6)
            self.assertGreater(float(normalized[0]['actions'][0,0]),1.)
        path=self.root/'stats.json';stats.save(path)
        restored=Normalizer.load(path)
        self.assertEqual(restored.stats,stats.stats)
        with self.assertRaises(FileExistsError):stats.save(path)
        broken=copy.deepcopy(stats.stats);broken['fitted_split']='val'
        with self.assertRaises(ValueError):Normalizer(broken)
        broken=copy.deepcopy(stats.stats);broken['clearance_mm']=.1
        with self.assertRaises(ValueError):self.dataset('val',normalizer=Normalizer(broken))

    def test_clearances_sources_and_duplicate_files_cannot_be_mixed(self):
        wrong=write_batch(self.root,'wrong_clearance',[('r00_c00',0.,True)],clearance=.1)
        source=write_batch(self.root,'wrong_source',[('r00_c00',0.,True)],source='b')
        for dirs in ([self.directory,wrong],[self.directory,source],[self.directory,self.directory]):
            with self.assertRaises(ValueError):build_index(dirs,split='train',clearance_mm=.5)

    def test_same_source_with_different_runtime_profile_cannot_be_mixed(self):
        other=write_batch(self.root,'profile',[('r00_c00',0.,True)],profile='precision128')
        with self.assertRaisesRegex(ValueError,'runtime/control'):
            build_index([self.directory,other],split='train',clearance_mm=.5)

    def test_validation_must_use_statistics_from_matching_runtime_settings(self):
        stats=Normalizer.fit(self.dataset())
        other=write_batch(self.root,'val_profile',[('r08_c09',1.,True)],profile='precision128')
        with self.assertRaisesRegex(ValueError,'collection_contract'):
            AbsoluteTcpDataset([other],split='val',clearance_mm=.5,normalizer=stats,require_full_coverage=False)

    def test_corrupt_schema_commands_clocks_and_servo_inputs_are_rejected(self):
        path=self.directory/'episode_0.hdf5'
        original=path.read_bytes()
        for corruption in ('delta','partial','target','clock','servo','servo_rate'):
            path.write_bytes(original)
            with h5py.File(path,'r+') as f:
                if corruption=='delta':f.attrs['action_schema']='base_measured_delta_rotvec_absolute_opening_v1'
                if corruption=='partial':f.attrs['complete']=False
                if corruption=='target':f['commands/ee_target_base'][0,0]=.9
                if corruption=='clock':f['time/camera_s'][1]=.9
                if corruption=='servo':f['servo/command_timestamp_s'][0]=.9
                if corruption=='servo_rate':f['servo/command_timestamp_s'][1]+=.0001
            with self.assertRaises(ValueError,msg=corruption):
                self.dataset()

    def campaign(self):
        campaign=self.root/'campaign'
        campaign.mkdir()
        worker=campaign/'batch_000'
        shutil.copytree(self.directory,worker)
        published={e['grid_id']:e for e in json.loads((worker/'manifest.json').read_text())['episodes']}
        cases=[]
        for p in load_manifest()['points']:
            case=dict(grid_id=p['grid_id'],clearance_mm=.5,status='pending')
            if p['grid_id'] in published:
                entry=published[p['grid_id']]
                case.update(entry,status='success',file='batch_000/'+entry['file'])
            cases.append(case)
        raw=dict(clearance_mm=.5,expected=289,cases=cases)
        (campaign/'manifest.json').write_text(json.dumps(raw))
        return campaign,worker,raw

    def test_campaign_cases_resolve_only_published_worker_references(self):
        campaign,worker,_=self.campaign()
        dataset=AbsoluteTcpDataset([campaign],split='train',clearance_mm=.5,require_full_coverage=False)
        self.assertEqual(len(dataset),4)
        self.assertEqual(sum(x['reason']=='pending_case' for x in dataset.audit['excluded']),287)
        torch.testing.assert_close(dataset[0]['actions'],self.dataset()[0]['actions'])
        with self.assertRaisesRegex(ValueError,'Duplicate episode'):
            build_index([campaign,worker],split='train',clearance_mm=.5)

    def test_campaign_worker_disagreement_and_path_escape_are_rejected(self):
        campaign,_,raw=self.campaign()
        for corruption in ('label','escape'):
            changed=copy.deepcopy(raw)
            case=next(c for c in changed['cases'] if c['status']=='success')
            if corruption=='label':case['transitions']=99
            else:case['file']='../outside.hdf5'
            (campaign/'manifest.json').write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                build_index([campaign],split='train',clearance_mm=.5)


if __name__=='__main__':
    unittest.main()
