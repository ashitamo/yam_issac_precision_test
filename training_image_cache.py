"""Lossless, immutable float32 cache of the existing CPU bilinear learning view."""
import hashlib,json,os
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.nn import functional as F
from grid_splits import digest

SCHEMA='yam_rgb_float32_cache_v1'
COPIED=('obs/joint_position','obs/gripper_opening','obs/ee_pose_base','actions/tcp_pose_absolute','time/observation_s','time/action_start_s')

def fingerprint(path):
    s=Path(path).stat()
    return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)

def build_episode(source,directory):
    """Atomic per-file construction; original recordings are read-only."""
    torch.set_num_threads(1)
    source=Path(source).resolve();directory=Path(directory)
    initial=fingerprint(source);identity=digest(dict(source=str(source),fingerprint=initial,schema=SCHEMA))
    target=directory/(identity+'.hdf5')
    if target.exists():
        with h5py.File(target,'r') as f:
            if f.attrs.get('complete',False) and f.attrs.get('identity')==identity:
                return dict(source=str(source),source_fingerprint=initial,file=target.name,cache_fingerprint=fingerprint(target),frames=int(f['obs/images/rgb'].shape[0]),reused=True)
        raise ValueError('Incomplete or mismatched cache file: '+str(target))
    temporary=target.with_suffix('.building')
    try:
        with h5py.File(source,'r') as src,h5py.File(temporary,'w') as dst:
            for name in COPIED:dst.create_dataset(name,data=src[name][:])
            frames=len(src['obs/images/rgb'])
            rgb=dst.create_dataset('obs/images/rgb',shape=(frames,180,320,3),dtype='float32',chunks=(1,180,320,3),compression='lzf',shuffle=True)
            for start in range(0,frames,32):
                original=src['obs/images/rgb'][start:start+32]
                resized=F.interpolate(torch.from_numpy(np.moveaxis(original,-1,1).copy()).float()/255.,size=(180,320),mode='bilinear',align_corners=False)
                rgb[start:start+len(original)]=np.moveaxis(resized.numpy(),1,-1)
            # Verify representative frames against exactly the prior preprocessing.
            for index in sorted({0,frames//2,frames-1}):
                original=src['obs/images/rgb'][index:index+1]
                expected=F.interpolate(torch.from_numpy(np.moveaxis(original,-1,1).copy()).float()/255.,size=(180,320),mode='bilinear',align_corners=False).numpy()[0]
                if not np.array_equal(np.moveaxis(rgb[index],-1,0),expected):raise ValueError('Cache pixel mismatch')
            for name in COPIED:
                if not np.array_equal(src[name][:],dst[name][:]):raise ValueError('Cache labels/clocks mismatch')
            if fingerprint(source)!=initial:raise ValueError('Source recording changed while caching')
            dst.attrs.update(schema=SCHEMA,identity=identity,complete=True,source=str(source))
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True);raise
    return dict(source=str(source),source_fingerprint=initial,file=target.name,cache_fingerprint=fingerprint(target),frames=frames,reused=False)

def load_cache(directory,episodes):
    directory=Path(directory).resolve();manifest=json.loads((directory/'manifest.json').read_text())
    if manifest.get('schema')!=SCHEMA or manifest.get('state')!='completed':raise ValueError('Require complete lossless RGB cache')
    paths={}
    for episode in episodes:
        source=episode.path.resolve();entry=manifest['episodes'].get(str(source))
        if not entry or entry['source_fingerprint']!=fingerprint(source):raise ValueError('Stale/missing cache source: '+str(source))
        target=(directory/entry['file']).resolve()
        if not target.is_relative_to(directory) or fingerprint(target)!=entry['cache_fingerprint']:raise ValueError('Cache file changed: '+str(target))
        paths[str(source)]=target
    return paths,digest(manifest)
