"""Mixed-source loading requires an explicit, successful replay selection."""
import json
from pathlib import Path
import tempfile
import unittest
from dataset_v2 import build_index, Normalizer, AbsoluteTcpDataset
from unittest_splits_loader import write_batch

class VerifiedLoaderTests(unittest.TestCase):
    def test_verified_mix_and_rejection_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ids=[f'r{r:02d}_c{c:02d}' for r in range(17) for c in range(17)]
            batches=[write_batch(root,'old',[(g,0.,True) for g in ids[:140]],source='a'),
                     write_batch(root,'new',[(g,0.,True) for g in ids[140:]],source='b',profile='cpu16')]
            rows=[];selected={}
            proof=root/'proof.json'
            for batch in batches:
                for entry in json.loads((batch/'manifest.json').read_text())['episodes']:
                    file=str(batch/entry['file']);grid=entry['grid_id']
                    rows.append(dict(source_file=file,grid_id=grid,task_success=True,source_unchanged=True))
                    selected[grid]=dict(file=file,origin='verified_original',validation=str(proof))
            report=dict(state='completed',device='cpu',solver_iterations=16,clearance_mm=.5,rows=rows)
            proof.write_text(json.dumps(report))
            manifest=root/'coverage_manifest.json'
            raw=dict(schema='yam_replay_verified_explicit_sources_v1',runtime_profile='fast_cpu16',datasets={'0.50':selected})
            manifest.write_text(json.dumps(raw))
            train,audit=build_index(manifest,split='train',clearance_mm=.5)
            val,vaudit=build_index(manifest,split='val',clearance_mm=.5)
            self.assertEqual((len(train),len(val)),(145,144))
            self.assertEqual(audit['collection_source_sha256'],vaudit['collection_source_sha256'])
            self.assertEqual(audit['collection_contract_sha256'],vaudit['collection_contract_sha256'])
            ds=AbsoluteTcpDataset(manifest,split='train',clearance_mm=.5)
            Normalizer.fit(ds).check(vaudit)
            with self.assertRaisesRegex(ValueError,'Mixed collection source'):
                build_index(batches,split='train',clearance_mm=.5)
            for field in ('task_success','source_unchanged'):
                report['rows'][0][field]=False;proof.write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError,'no successful unchanged-source replay'):
                    build_index(manifest,split='train',clearance_mm=.5)
                report['rows'][0][field]=True
            proof.write_text(json.dumps(report))
            selected[ids[1]]['file']=selected[ids[0]]['file'];manifest.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError,'Duplicate verified episode'):
                build_index(manifest,split='train',clearance_mm=.5)

if __name__=='__main__':unittest.main()
