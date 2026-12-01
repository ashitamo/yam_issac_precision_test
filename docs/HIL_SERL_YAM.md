# YAM peg-in-hole 的 HIL-SERL 復現

第一階段使用固定中心孔位 `r08_c08`、0.50 mm 單側徑向間隙、240 Hz servo、30 Hz policy。Reset 由既有 expert 夾取 peg 並搬到孔上方，進入對準階段時才開始記錄。Policy 維持閉夾，根據腕部 RGB 與本體狀態輸出 6 維 TCP 動作。稀疏成功獎勵使用模擬幾何，要求插入至少 30 mm、穩定 0.15 秒，並通過現有接觸檢查。示範使用既有收集器的速度設定，閉夾示範的指令深度設為 31.3 mm。第一階段採固定的 reset 起點。

## 示範

在 repo 根目錄、Isaac Lab 2.1 / Sim 4.5 環境執行。先跑一回合確認 reset、相機與成功判定。

```powershell
python -u .\collect_hil_yam.py --episodes 1 --output .\outputs\yam_scripted_smoke.pkl
python -u .\collect_hil_yam.py --human --episodes 1 --output .\outputs\yam_human_smoke.pkl
```

真人收集時先將 Isaac Sim 視窗切到前景。沒有接管輸入時，環境每步送零 TCP delta。訓練時放開接管鍵會把控制權交回 policy。

| 動作 | 鍵盤 | Xbox |
| --- | --- | --- |
| 按住接管 | Shift | LB |
| 基座 X、Y | W/S、A/D | 左搖桿 |
| 基座 Z | R/F | RT/LT |
| 基座 roll、pitch | I/K、J/L | 右搖桿 |
| 基座 yaw | U/O | 方向鍵左／右 |

兩種裝置可以在同一回合使用。先持有接管權的裝置優先，放開後可由另一個仍按住接管鍵的裝置立即接手。同一個控制步首次同時按下時，鍵盤優先。

## Actor 與 learner

使用官方上游 commit `c32939bccb65f3b8c43a9f9add3d322d4ab0264a`。準備相容的 Python 3.10 環境，安裝上游 `serl_launcher` 與其訓練依賴。Windows actor 同時需要本專案的 Isaac Lab 環境和 CPU JAX。可用獨立的 `venv --system-site-packages` 繼承已驗證的 Isaac Lab 安裝。上游程式使用 `jax.sharding.PositionalSharding`，JAX 採用上游的 0.4.35 版本。

```powershell
git clone https://github.com/rail-berkeley/hil-serl.git .\outputs\hil-serl-upstream
git -C .\outputs\hil-serl-upstream checkout c32939bccb65f3b8c43a9f9add3d322d4ab0264a
python -m venv --system-site-packages .\outputs\hil_yam_runtime
.\outputs\hil_yam_runtime\Scripts\python.exe -m pip install "numpy<2" "jax[cpu]==0.4.35" flax==0.10.2 optax==0.2.4 chex==0.1.88 distrax==0.1.5 tensorflow==2.18.1 tf-keras==2.18.0 gymnasium==0.29.1 absl-py natsort wandb einops imageio ml_collections "opencv-python<4.12" -e .\outputs\hil-serl-upstream\serl_launcher
.\outputs\hil_yam_runtime\Scripts\python.exe -u .\train_hil_yam.py --hil-repo .\outputs\hil-serl-upstream --learner --demo_path .\outputs\yam_human_smoke.pkl --checkpoint_path .\outputs\yam_run_001 --debug
```

在另一個終端啟動 actor，`--ip` 填 learner 的地址。

```powershell
.\outputs\hil_yam_runtime\Scripts\python.exe -u .\train_hil_yam.py --hil-repo .\outputs\hil-serl-upstream --actor --ip 127.0.0.1 --checkpoint_path .\outputs\yam_actor_buffer_001 --hil-output .\outputs\yam_actor_001 --debug
```

上游固定夾爪 SAC 與 learner 更新流程由官方程式執行。每步的裝置來源和實際動作寫入 actor 的 `actions.jsonl`，真人接管步也會送進上游 demo replay。保留 timeout 的 bootstrap mask 和終止當步的影像。使用 `--hil-no-intervention` 可跑同一設定的無人介入對照。使用新的 `--hil-output` 目錄可保留前一次 actor 記錄。

## 第一輪驗證

Windows 上的 Isaac Sim 4.5 通過一回合閉夾插入，輸出 156 筆 transition。最大徑向幾何超界約 0.0225 mm，低於 0.05 mm 門檻。以這批示範驗證腕部影像與本體狀態的 transition 對齊，並使用上游預訓練 ResNet-10 完成一次 CPU SAC 更新。Xbox 與鍵盤的控制權切換已有單元測試，實體裝置與長時間 online 訓練仍待驗證。
