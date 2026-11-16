# W&B、temp與失敗grid重收（2026-11-14）

## W&B已同步

專案：[yam-pick-insert](https://forge.coreweave.com/wandb/hsun91chen-national-yang-ming-chiao-tung-university/yam-pick-insert)。
六個重要V3訓練run已同步train/loss、val/loss、learning rate、gradient norm、epoch等數值，
並用雲端API讀回Train／Val歷史確認。沒有把離線loss當成rollout成功率，沒有上傳原始影像、資料集或權重。
W&B run finished表示這次曲線匯入完成，訓練實際狀態看summary.training_state與epochs_completed。
目前長程模型訓練仍停止，沒有因登入或同步自行重啟。

| 模型來源 | 雲端曲線 | 實際訓練狀態 |
|---|---|---|
| policy_pose_v3_c0p50_seed0_20261113_001/act | [開啟](https://forge.coreweave.com/wandb/hsun91chen-national-yang-ming-chiao-tung-university/yam-pick-insert/runs/366e2e656a2b) | completed，step 240200 |
| c0p50_seed0/dp | [開啟](https://forge.coreweave.com/wandb/hsun91chen-national-yang-ming-chiao-tung-university/yam-pick-insert/runs/36734b4a621b) | stopped，step 465946 |
| c1p00_seed0/act | [開啟](https://forge.coreweave.com/wandb/hsun91chen-national-yang-ming-chiao-tung-university/yam-pick-insert/runs/3fb2cd0e6d5b) | stopped，step 163505 |
| c0p50_seed0/act | [開啟](https://forge.coreweave.com/wandb/hsun91chen-national-yang-ming-chiao-tung-university/yam-pick-insert/runs/5af9a0ddf06e) | stopped，step 465957 |
| c1p00_seed0/dp | [開啟](https://forge.coreweave.com/wandb/hsun91chen-national-yang-ming-chiao-tung-university/yam-pick-insert/runs/837ccdbc67f9) | stopped，step 163500 |
| policy_pose_v3_c0p50_seed0_20261113_001/dp | [開啟](https://forge.coreweave.com/wandb/hsun91chen-national-yang-ming-chiao-tung-university/yam-pick-insert/runs/d9337f7fb7b7) | completed，step 240200 |

## 隔離SDK與登入

Isaac bundled W&B為0.12.21，只接受舊40字元key。已另裝0.31.0到/workspace/yam_wandb_runtime，
支援目前登入使用的完整新格式key，不改Isaac的Python套件。
使用新版指令：

```bash
./tools/setup_wandb.sh             # 只有重建環境時需要
./tools/wandb.sh login --relogin  # 不要截短key，不把key貼到對話或repo
```

新版SDK回傳的專案在Forge/CoreWeave網域，以SDK實際網址為準。
舊 `./tools/python_lab21.sh -m wandb` 仍可能呼叫Isaac內建舊版，請用wandb.sh。

## 歷史／即時曲線

一次同步目前重要run：

```bash
./tools/python_lab21.sh tools/wandb_metrics.py --mode online
```

訓練恢復後，指定某個run持續追蹤（每個run獨立程序）：

```bash
./tools/python_lab21.sh tools/wandb_metrics.py --mode online --watch \
  --run_dirs outputs/multiclearance_pose_v3_20261113_001/c0p50_seed0/act
```

這是外部JSONL observer，不改train_policy或model code，所以checkpoint來源驗證不受影響。
使用global_step自訂X軸、W&B內部step計事件，保留同一optimizer step上的train／val／epoch summary。
同步狀態與URL在outputs/wandb/bridges；重複完整同步會依內容hash跳過，續訓後可接續同run ID。
廣泛掃描所有未來run並自動外傳的背景程序被自動審核拒絕，因此沒有啟動；改用手動指定run的watch。

## temp與outputs

- temp/smoke：smoke與integration產物。
- temp/deferred：已取代或暫緩的舊版測試／pilot／rollout。
- temp/test_logs：單元測試、安裝、工具操作log。
- temp/benchmarks：未採用候選與microbenchmark。
- outputs：重要V3模型、正式排程、重要驗證、重收對照表、W&B、唯一歷史稽核。

已移動52項約11.82GiB，沒有刪除；可逆路徑對照為outputs/artifact_relocations_20261114.json。
重要訓練資料與checkpoint路徑保持不變；歷史JSON量測保留原文，文件已更新到新路徑。

## 失敗grid選擇性重收

原七筆失敗皆已有新來源成功回合：

- 1.00mm：r02_c05，本次補收成功。
- 0.25mm：r13_c01、r15_c01，沿用先前V4成功重收。
- 0.10mm：r05_c00、r05_c05、r16_c00、r03_c02，沿用先前V4成功重收。

全部檢查V2結構、source、timestamps、原成功標籤，均完成約32mm深度並通過最終穩定判定。
原七筆episode_success=false完全保留，未重收其他位置。
替換表：outputs/recollections_failed_grids_20261114_001/replacement_manifest.json。
原成功資料與V4新回合的source／接受標準不同，替換表是顯式版本化curation，不是覆寫舊manifest；
未將其默默混入舊訓練。後續新訓練需以明確的混合來源dataset版本及新stats建立run。
尚未完成的位置（0.25mm1點、0.10mm197點）不是失敗重收範圍，本次沒有啟動全網格或續訓。
