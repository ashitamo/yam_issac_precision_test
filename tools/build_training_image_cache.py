"""Build a shared lossless image cache only for explicitly selected recordings."""
import argparse,concurrent.futures,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training_image_cache import build_episode,SCHEMA

def main():
    p=argparse.ArgumentParser();p.add_argument('--selection',type=Path,required=True);p.add_argument('--clearance_mm',type=float,required=True);p.add_argument('--output_dir',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    raw=json.loads(a.selection.read_text())
    if raw.get('schema')!='yam_replay_verified_explicit_sources_v1':raise ValueError('Require explicit verified selection')
    selected=raw['datasets'][f'{a.clearance_mm:.2f}'];sources=[str(Path(s['file']).resolve()) for s in selected.values()]
    if len(sources)!=289 or len(set(sources))!=289:raise ValueError('Require exactly289 unique selected recordings')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    manifest_path=a.output_dir/'manifest.json'
    if manifest_path.exists():
        from types import SimpleNamespace
        from training_image_cache import load_cache
        existing=json.loads(manifest_path.read_text())
        if set(existing.get('episodes',{}))!=set(sources):raise ValueError('Existing cache selection differs; use a new directory')
        load_cache(a.output_dir,[SimpleNamespace(path=Path(s)) for s in sources])
        print('Complete cache verified and reused without rewriting its manifest',flush=True);return
    started=time.time();rows={}
    def save(name,data):
        t=a.output_dir/(name+'.tmp');t.write_text(json.dumps(data,indent=2)+'\n');t.replace(a.output_dir/name)
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(build_episode,s,a.output_dir):s for s in sources}
        for future in concurrent.futures.as_completed(futures):
            row=future.result();rows[row['source']]=row
            save('status.json',dict(state='building',completed=len(rows),total=len(sources),elapsed_s=time.time()-started,cache_bytes=sum(r['cache_fingerprint']['bytes'] for r in rows.values())))
            print(f'{len(rows)}/{len(sources)} elapsed={time.time()-started:.1f}s',flush=True)
    manifest=dict(schema=SCHEMA,state='completed',selection=str(a.selection.resolve()),clearance_mm=a.clearance_mm,image_wh=[320,180],dtype='float32',preprocessing='torch CPU bilinear align_corners=False after uint8/255; lossless LZF shuffle',episodes=rows,elapsed_s=time.time()-started)
    save('manifest.json',manifest);save('status.json',dict(state='completed',completed=len(rows),total=len(sources),elapsed_s=time.time()-started,cache_bytes=sum(r['cache_fingerprint']['bytes'] for r in rows.values())))
if __name__=='__main__':main()
