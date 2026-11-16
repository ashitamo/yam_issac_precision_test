#!/usr/bin/env python3
"""Reproduce pinned upstream checkouts without overwriting existing edits."""
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
lock=json.loads((ROOT/'third_party/policies.lock.json').read_text())
for name,spec in lock.items():
    target=ROOT/'third_party'/name
    if not target.exists():
        subprocess.run(['git','clone',spec['url'],str(target)],check=True)
        subprocess.run(['git','-C',str(target),'checkout','--detach',spec['commit']],check=True)
    head=subprocess.check_output(['git','-C',str(target),'rev-parse','HEAD'],text=True).strip()
    if head!=spec['commit']:raise RuntimeError(f'{name}: unexpected HEAD; preserve edits and inspect manually')
    patch=ROOT/'third_party/patches'/f'{name}_yam.patch'
    args=['git','-C',str(target),'apply']
    if subprocess.run([*args,'--reverse','--check',str(patch)],capture_output=True).returncode==0:
        print(name,'pinned adaptation already present');continue
    subprocess.run([*args,'--check',str(patch)],check=True)
    subprocess.run([*args,str(patch)],check=True)
subprocess.run([sys.executable,'-m','pip','install','--target','/workspace/yam_policy_deps',
    '--no-deps','-r',str(ROOT/'configs/policy_requirements.txt')],check=True)
