"""Versioned position splits, shared by all clearances and both policies."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from env_workspace_grid import make_manifest

SCHEMA = 'yam_checkerboard_split_v1'
DEFAULT_MANIFEST = Path(__file__).resolve().parent/'splits/checkerboard_v1/manifest.json'
ROLES = ('train', 'val', 'rollout_train', 'rollout_val', 'final_all')


def digest(manifest):
    return hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def build_manifest():
    grid = make_manifest()
    if grid['side_count'] != 17 or len(grid['points']) != 289:
        raise ValueError('This experiment requires the complete 17x17 grid')
    points = [dict(grid_id=p['grid_id'],row=p['row'],col=p['col'],hole_position_m=p['hole_position_m'],
                   split='train' if (p['row']+p['col'])%2==0 else 'val') for p in grid['points']]
    groups = {role:[p['grid_id'] for p in points if p['split']==role] for role in ('train','val')}
    anchors = np.linspace(0,16,4)
    # Nearest point in each parity pool, deterministic row/column tie breaking.
    # Selecting the same even-stride lattice twice would yield no Val points.
    selections = {}
    for role in ('train','val'):
        selected = []
        for row in anchors:
            for col in anchors:
                candidates = [p for p in points if p['split']==role and p['grid_id'] not in selected]
                point = min(candidates,key=lambda p:((p['row']-row)**2+(p['col']-col)**2,p['row'],p['col']))
                selected.append(point['grid_id'])
        selections['rollout_'+role] = selected
    manifest = dict(schema=SCHEMA,version=1,frame='YAM_BASE',side_count=17,width_m=grid['width_m'],
        spacing_m=grid['spacing_m'],center_xy_m=grid['center_xy_m'],center_grid_id='r08_c08',
        clearances_mm=[1.,.5,.25,.1],rule='(row + col) % 2 == 0 => train; otherwise val',
        rollout_selection=dict(status='fixed_v1',anchors_row_col=anchors.tolist(),
            method='nearest unique point within each parity pool; tie: row then col'),
        final_evaluation=dict(independent_holdout=False,freeze_checkpoints_before_evaluation=True,
            report_groups=['train','val','all'],used_for_checkpoint_selection=False),
        groups=dict(**groups,**selections,final_all=[p['grid_id'] for p in points]),points=points)
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest):
    side = manifest.get('side_count')
    if manifest.get('schema')!=SCHEMA or side not in (9,17):
        raise ValueError('Unsupported split manifest')
    stride = 16 // (side - 1)
    points = manifest['points']
    expected = {f'r{r:02d}_c{c:02d}' for r in range(0,17,stride) for c in range(0,17,stride)}
    if len(points)!=side**2 or {p['grid_id'] for p in points}!=expected:
        raise ValueError('Require all unique grid points for the selected size')
    groups = manifest['groups']
    for p in points:
        if p['grid_id']!=f"r{p['row']:02d}_c{p['col']:02d}":
            raise ValueError('Grid ID and row/column disagree')
        role = 'train' if (p['row']//stride+p['col']//stride)%2==0 else 'val'
        if p['split']!=role:
            raise ValueError('Checkerboard parity mismatch')
    for role,count in (('train',(side**2+1)//2),('val',side**2//2),('rollout_train',16),('rollout_val',16),('final_all',side**2)):
        ids = groups[role]
        if len(ids)!=count or len(set(ids))!=count or not set(ids)<=expected:
            raise ValueError('Invalid membership/count: '+role)
    if set(groups['train']) & set(groups['val']) or set(groups['train']) | set(groups['val']) != expected:
        raise ValueError('Train and Val must partition the grid')
    for role in ('train','val'):
        if set(groups[role])!={p['grid_id'] for p in points if p['split']==role}:
            raise ValueError('Point labels and groups disagree')
        if not set(groups['rollout_'+role])<=set(groups[role]):
            raise ValueError('Rollout point is in the wrong pool')
    if 'r08_c08' not in groups['train'] or set(groups['final_all'])!=expected:
        raise ValueError('Center must be Train; final evaluation must cover the whole grid')
    if manifest['final_evaluation'].get('independent_holdout') is not False:
        raise ValueError('Full-grid evaluation is not an independent holdout')
    return manifest


def load_manifest(path=DEFAULT_MANIFEST):
    manifest = validate_manifest(json.loads(Path(path).read_text(encoding='utf-8')))
    current = {p['grid_id']:p for p in make_manifest()['points']}
    for p in manifest['points']:
        if not np.allclose(p['hole_position_m'],current[p['grid_id']]['hole_position_m'],atol=1e-10,rtol=0):
            raise ValueError('Split geometry differs from the current workspace')
    return manifest


def plot_manifest(manifest, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(10,9))
    colors = dict(train='#1769aa',val='#d97706')
    for role in ('train','val'):
        points = [p for p in manifest['points'] if p['split']==role]
        ax.scatter([p['col'] for p in points],[p['row'] for p in points],s=22,c=colors[role],
                   alpha=.5,label=f'{role.title()}: {len(points)} positions')
        mapping = {p['grid_id']:p for p in points}
        for i,grid_id in enumerate(manifest['groups']['rollout_'+role],1):
            p = mapping[grid_id]
            ax.scatter(p['col'],p['row'],s=160,facecolors='none',edgecolors=colors[role],linewidths=2)
            ax.annotate(f'{role[0].upper()}{i:02d}',(p['col'],p['row']),xytext=(6,7),
                        textcoords='offset points',fontsize=8,color=colors[role])
    ax.scatter(8,8,marker='*',s=160,c='#172554',label='Center r08_c08 = Train',zorder=5)
    ax.set(xlim=(-.9,17.2),ylim=(-.8,17),xlabel='Column (increasing BASE X)',ylabel='Row (increasing BASE Y)',
           title='Checkerboard v1: Train 145 / Val 144\nCircles: fixed development rollout 16 + 16; final evaluation: all 289')
    ax.set_xticks(range(17));ax.set_yticks(range(17));ax.set_aspect('equal');ax.grid(alpha=.15)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.08),ncol=3,fontsize=9)
    fig.tight_layout()
    for extension in ('png','svg'):
        fig.savefig(directory/f'grid_split.{extension}',dpi=160)
    plt.close(fig)


def write_manifests(directory):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError('Split versions are immutable; choose a new output directory')
    directory.mkdir(parents=True,exist_ok=True)
    manifest = build_manifest()
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    for role in ROLES:
        payload = dict(schema=SCHEMA,role=role,manifest_sha256=digest(manifest),grid_ids=manifest['groups'][role])
        (directory/f'{role}.json').write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    plot_manifest(manifest,directory)
    return manifest


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir',type=Path,default=DEFAULT_MANIFEST.parent)
    result = write_manifests(parser.parse_args().output_dir)
    print(json.dumps({role:len(result['groups'][role]) for role in ROLES},indent=2))
