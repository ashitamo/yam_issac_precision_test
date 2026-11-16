#!/usr/bin/env python3
"""Read-only live view of policy pilots and collection; no training imports."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}

def last_metrics(path):
    try:
        with path.open('rb') as f:
            f.seek(max(0,f.seek(0,2)-65536));lines=f.read().decode('utf-8',errors='replace').splitlines()
    except OSError:return {}
    found={}
    for line in reversed(lines):
        try:row=json.loads(line)
        except ValueError:continue
        kind=row.get('kind')
        if kind in ('train','val') and kind not in found:found[kind]=row
        if len(found)==2:break
    return found

def process(pid):
    if not pid:return '未啟動'
    try:os.kill(int(pid),0);return '存活'
    except ProcessLookupError:return '已停止'
    except PermissionError:return '存在'

def number(value):
    return f'{value:.6f}' if isinstance(value,(int,float)) else '—'

def render(queue_dir,campaign,rollout_dir=None,pipeline_dir=None):
    pipeline=read(pipeline_dir/'status.json') if pipeline_dir else {}
    items=pipeline.get('items',[])
    train_index=pipeline.get('active_training');collect_index=pipeline.get('active_collection')
    if train_index is not None and items[train_index].get('training_run'):
        queue_dir=Path(items[train_index]['training_run'])
    if collect_index is not None:
        campaign=Path(items[collect_index]['campaign'])
    q=read(queue_dir/'status.json');c=read(campaign/'status.json')
    lines=[f"即時狀態  {datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y-%m-%d %H:%M:%S %Z')}",
           f"訓練 queue：{q.get('state','無狀態檔')}　程序：{process(q.get('pid'))}"]
    if pipeline:
        lines.append(f"多公差排程：{pipeline.get('state')}；可用磁碟 {pipeline.get('free_disk_gb',0):.1f} GB")
        for item in items:
            audits=item.get('audit',{})
            coverage=f" Train {audits['train']['available_positions']}/145、Val {audits['val']['available_positions']}/144" if audits else ''
            progress=read(Path(item['campaign'])/'status.json')
            count=f" {progress.get('completed',0)}/289" if progress else ''
            device=item.get('collection_device','cuda:0')
            lines.append(f"  {item['clearance_mm']:.2f} mm：收錄 {item['collection_state']}{count} ({device}) | 訓練 {item['training_state']}{coverage}")
            if item['training_state']=='running' and item.get('training_run'):
                pieces=[]
                for alg in ('act','dp'):
                    model=read(Path(item['training_run'])/alg/'status.json')
                    pieces.append(f"{alg.upper()} epoch {model.get('epochs_completed',0)}/{model.get('planned_epochs',100)}, step {model.get('global_step',0):,}")
                lines.append('    '+' | '.join(pieces))
        if pipeline.get('error'):lines.append('排程錯誤：'+str(pipeline['error']))
    jobs={j['algorithm']:j for j in q.get('jobs',[])}
    for alg in ('act','dp'):
        job=jobs.get(alg,{})
        s=read(queue_dir/alg/'status.json');metrics=last_metrics(queue_dir/alg/'metrics.jsonl')
        lines.append(f"\n{alg.upper()} | GPU 1 | {s.get('state',job.get('state','未啟動'))} | 程序：{process(job.get('pid'))}")
        if s:
            lines.append(f"  epoch 已完成 {s.get('epochs_completed',0)}/{s.get('planned_epochs','?')}，目前 {s.get('epoch_in_progress','—')}；step {s.get('global_step',0):,}")
            val=s.get('last_validation',{}).get('metrics',{}).get('loss')
            lines.append(f"  Train loss {number(metrics.get('train',{}).get('loss'))} | Val loss {number(val)} | Best Val {number(s.get('best_val_loss'))}")
            lines.append(f"  固定資料 Train {s.get('train_positions','?')}／Val {s.get('val_positions','?')} 個位置")
        if job.get('returncode') not in (None,0):lines.append(f"  異常退出碼 {job['returncode']}，請查看 {queue_dir/ (alg+'.log')}")
    primary_device=items[collect_index].get('collection_device','cuda:0') if collect_index is not None else 'cuda:0'
    lines += [f"\n收資料 | {primary_device} | {c.get('state','無狀態檔')} | 程序：{process(c.get('pid'))}",
              f"  完成 {c.get('completed',0)}/{c.get('expected',289)}；成功 {c.get('success',0)}／失敗 {c.get('failures',0)}",
              f"  成功位置 Train {c.get('train_success',0)}／Val {c.get('val_success',0)}"]
    active=c.get('active') or {};progress=c.get('worker_progress') or {}
    if active:lines.append(f"  目前位置 {', '.join(active.get('grid_ids',[]))}；policy tick {progress.get('policy_ticks','—')}")
    if c.get('updated_unix_s'):lines.append(f"  狀態更新於 {max(0,int(time.time()-c['updated_unix_s']))} 秒前；可用磁碟 {c.get('free_disk_gb',0):.1f} GB")
    if c.get('error'):lines.append('  錯誤：'+str(c['error']))
    lines.append(f"  初始 pilot gate：{c.get('pilot_gate','—')}；失敗後擴收授權：{c.get('continue_after_pilot_failure',False)}")
    for other_index in pipeline.get('active_collections',[]):
        if other_index==collect_index:continue
        item=items[other_index];other=read(Path(item['campaign'])/'status.json')
        work=other.get('worker_progress') or {};active=other.get('active') or {}
        lines.append(f"\n並行收錄 {item['clearance_mm']:.2f}mm | {item.get('collection_device','cuda:0')} | {other.get('state','starting')}")
        lines.append(f"  完成 {other.get('completed',0)}/289，成功 {other.get('success',0)}／失敗 {other.get('failures',0)}；tick {work.get('policy_ticks','—')}")
        if active:lines.append('  位置 '+', '.join(active.get('grid_ids',[])))
        if other.get('error'):lines.append('  錯誤：'+str(other['error']))
    try:
        gpu=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total','--format=csv,noheader'],capture_output=True,text=True,timeout=3)
        if gpu.returncode==0:lines += ['\nGPU 使用率／顯存：',gpu.stdout.strip()]
    except (OSError,subprocess.TimeoutExpired):pass
    if rollout_dir is not None:
        rq=read(rollout_dir/'status.json')
        if rq:
            lines.append('\n舊版 checkpoint rollout 小量診斷（非目前V3模型；每模型Train1＋Val1）：')
            jobs={job['algorithm']:job for job in rq.get('jobs',[])}
            for alg in ('act','dp'):
                ev=read(rollout_dir/alg/'status.json');job=jobs.get(alg,{})
                summary=ev.get('summary',{})
                lines.append(f"  {alg.upper()} | {ev.get('state',job.get('state','未啟動'))} | 完成 {summary.get('completed',0)}/2 | tick {ev.get('policy_tick',0)}")
                lines.append(f"    成功 {summary.get('task_successes',0)} | 抬起 {summary.get('lifted',0)} | 插入 {summary.get('insertions',0)}；僅統計已完成回合")
                for row in ev.get('rows',[]):
                    pre=row.get('preinsertion') or {};xy=pre.get('xy_error_m')
                    error='未到達取樣事件' if xy is None else f'{xy*1000:.4f} mm'
                    current=row.get('current_axis_xy_error_m')
                    live='—' if current is None else f'{current*1000:.3f} mm'
                    lines.append(f"    {row['group']} {row['grid_id']}: {row['state']} | 當前軸距 {live} | 插入前誤差 {error}")
                if ev.get('error'):lines.append('    錯誤：'+str(ev['error'])[:240])
                if job.get('checkpoint'):lines.append('    checkpoint: '+Path(job['checkpoint']).name)
    lines.append('\nCtrl+C 離開監控；不會停止訓練或收資料。')
    return '\n'.join(lines)

def render_completion(directory):
    s=read(directory/'status.json')
    lines=[f"即時狀態  {datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"缺口補收 V4：{s.get('state','starting')} | 程序：{process(s.get('pid'))}",
        f"  本次成功 {s.get('completed_target',0)}/{s.get('target_positions',0)}；失敗嘗試 {s.get('attempt_failures',0)}（原始回合保留）"]
    for label,c in s.get('coverage_by_clearance',{}).items():
        lines.append(f"  {label} mm 有效成功覆蓋 {c['accepted_grid_positions']}/289；尚缺 {c['remaining']}")
    for job in s.get('active_workers',[]):
        progress=job.get('worker_progress') or {}
        lines.append(f"\n{job['device']} | {job['clearance_mm']:.2f} mm | {progress.get('state') or 'initializing'} | tick {progress.get('policy_ticks','—')}")
        lines.append('  '+', '.join(job['grid_ids']))
    unresolved=[c for c in s.get('cases',{}).values() if c['state'] in ('failed_exhausted','blocked_infrastructure')]
    if unresolved:lines.append('需人工檢查：'+', '.join(f"{x['clearance_mm']:.2f}mm/{x['grid_id']}" for x in unresolved))
    if s.get('gpu_query_note'):lines.append(s['gpu_query_note'])
    if s.get('error'):lines.append('錯誤：'+str(s['error']))
    lines.append(f"\n可用磁碟 {s.get('free_disk_gb',0):.1f} GB；每位置最多 {s.get('max_attempts',3)} 次任務嘗試")
    lines.append('\n新 batch8 訓練與正式 rollout：')
    newbase=ROOT/'outputs/batch8_rollout_v4_c0p50_seed0_20261114_001'
    for alg in ('act','dp'):
        model=read(newbase/alg/'status.json')
        lines.append(f"  {alg.upper()}: {model.get('state','資料驗證／初始化')} | epoch {model.get('epochs_completed',0)}/100 | step {model.get('global_step',0)}")
        requests=sorted((newbase/alg/'rollout_requests').glob('epoch_*.json'))
        if not requests:lines.append('    rollout：等待 epoch 10，固定 Train16 + Val16')
        for request in requests[-2:]:
            r=read(request);progress=read(newbase/alg/'rollout_results'/request.stem/'progress.json')
            lines.append(f"    {request.stem}: {r.get('state')} | 完成 {progress.get('completed',0)}/32")
            if r.get('result'):
                result=read(Path(r['result']))
                for group in ('train','val'):
                    m=result.get('summary',{}).get(group,{})
                    lines.append(f"      {group}: 成功 {m.get('task_successes',0)}/{m.get('completed',0)} | 對位有效 {m.get('preinsertion_valid',0)}")
    lines.append('\n既有完整資料訓練：')
    base=ROOT/'outputs/multiclearance_pose_v3_20261113_001'
    for folder in sorted(base.glob('c*_seed0')):
        for alg in ('act','dp'):
            model=read(folder/alg/'status.json')
            if model:lines.append(f"  {folder.name}/{alg}: {model.get('state')}，epoch {model.get('epochs_completed',0)}/{model.get('planned_epochs',100)}，step {model.get('global_step',0):,}")
    try:
        gpu=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total','--format=csv,noheader'],capture_output=True,text=True,timeout=3)
        if gpu.returncode==0:lines+=['\nGPU使用率／顯存：',gpu.stdout.strip()]
    except (OSError,subprocess.TimeoutExpired):pass
    lines.append('\nCtrl+C只關閉監控。新／舊來源與每次失敗各自保留，覆蓋率不是單次成功率。')
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--watch',action='store_true');p.add_argument('--interval',type=float,default=3.)
    p.add_argument('--queue_dir',type=Path,default=ROOT/'outputs/policy_pose_v3_c0p50_seed0_20261113_001')
    p.add_argument('--campaign',type=Path,default=ROOT/'data/c0p50_warning_center_checkerboard_20261113_001')
    p.add_argument('--rollout_dir',type=Path,default=ROOT/'outputs/rollout_preview_20261113_001')
    p.add_argument('--pipeline_dir',type=Path,default=ROOT/'outputs/multiclearance_pose_v3_20261113_001')
    p.add_argument('--completion_dir',type=Path,default=ROOT/'outputs/collection_completion_v4_20261114_001')
    args=p.parse_args()
    if args.interval<1:p.error('--interval must be at least 1 second')
    try:
        while True:
            content=render_completion(args.completion_dir) if (args.completion_dir/'status.json').exists() else render(args.queue_dir,args.campaign,args.rollout_dir,args.pipeline_dir)
            if args.watch and sys.stdout.isatty():print('\033[2J\033[H',end='')
            print(content,flush=True)
            if not args.watch:break
            time.sleep(args.interval)
    except KeyboardInterrupt:pass
if __name__=='__main__':main()
