# 5 mm peg-in-hole checkpoint

## 先單獨執行 checkpoint

在專案根目錄的 Windows PowerShell 執行。此命令跑 10 回合確定性動作、關閉介入，不需要 learner。每次使用新輸出目錄。

```powershell
$src = 'hil_serl_data/runs/fixed20_5mm_001'
$evalArgs = @(
    '--hil-repo', './outputs/hil-serl-upstream', '--actor', '--debug'
    '--hil-eval-checkpoint', "$src/checkpoints/checkpoint_105000"
    '--hil-reset-jitter', '--hil-near-start', '--hil-wrist-resolution', '720p'
    '--hil-max-translation-mm-s', '37.5', '--hil-max-rotation-rad-s', '0.6'
    '--eval_n_trajs', '10', '--seed', '42'
    '--hil-output', "hil_serl_data/analysis/fixed5_eval_$(Get-Date -Format yyyyMMdd_HHmmss)"
)
& .\outputs\hil_yam_runtime\Scripts\python.exe -u .\train_hil_yam.py @evalArgs
```

## 從 step 105000 繼續訓練

請在原訓練結束後操作。以下從指定權重分岔，重新載入原示範與來源目錄已落盤的 replay；兩者各自定期保存，並非同一瞬間的逐步快照。新 actor 使用獨立紀錄與 buffer。先確認兩個終端都在專案根目錄，WSL GPU 環境與 W&B 登入已就緒。上游 HIL-SERL 版本為 `c32939bccb65f3b8c43a9f9add3d322d4ab0264a`。

**PowerShell 1 — GPU learner**。首次執行會建立新的續訓目錄。出現 `Press Enter to resume training` 時按 Enter，確認終端顯示 `Loaded previous checkpoint at step 105000` 和兩個 replay 目錄的 `Restored` 筆數。WSL 腳本會建立新的 W&B run。

```powershell
$src = 'hil_serl_data/runs/fixed20_5mm_001'
$dst = 'hil_serl_data/runs/fixed20_5mm_resume105k_001'
if (Test-Path $dst) { throw '請在兩個終端選用相同的新續訓目錄' }
New-Item -ItemType Directory -Path "$dst/checkpoints" -Force | Out-Null
Copy-Item -LiteralPath "$src/checkpoints/checkpoint_105000" -Destination "$dst/checkpoints" -Recurse -ErrorAction Stop
$gpuArgs = @(
    '--hil-repo', './outputs/hil-serl-upstream'
    '--hil-port', '6088', '--hil-batch-size', '16'
    '--hil-max-translation-mm-s', '37.5', '--hil-max-rotation-rad-s', '0.6'
    '--demo_path', './hil_serl_data/demos/fixed20_5mm_001.pkl'
    '--checkpoint_path', "$dst/checkpoints", '--hil-replay-from', "$src/actor_buffer"
)
wsl -d Ubuntu -u yamlearner --cd "$((Get-Location).Path)" -- bash ./run_hil_wsl_learner.sh @gpuArgs
```

**PowerShell 2 — Windows actor**。先啟動 learner，再執行下列指令。兩端使用相同的埠。PS2 切到類比模式後可接管，放開並回中即交回 policy。

```powershell
$dst = 'hil_serl_data/runs/fixed20_5mm_resume105k_001'
$actorArgs = @(
    '--hil-repo', './outputs/hil-serl-upstream', '--actor', '--debug'
    '--ip', '127.0.0.1', '--hil-port', '6088'
    '--hil-near-start', '--hil-reset-jitter', '--hil-wrist-resolution', '720p'
    '--hil-max-translation-mm-s', '37.5', '--hil-max-rotation-rad-s', '0.6'
    '--hil-output', "$dst/actor", '--checkpoint_path', "$dst/actor_buffer"
)
& .\outputs\hil_yam_runtime\Scripts\python.exe -u .\train_hil_yam.py @actorArgs
```
