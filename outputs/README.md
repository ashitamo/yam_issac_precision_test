# 重要執行結果

這裡保留正式／重要模型結果、驗證、失敗重收、資料清理稽核與W&B曲線。
Smoke／integration／暫緩實驗與一般測試log改放../temp，不刪除。

| 路徑 | 用途 |
|---|---|
| multiclearance_pose_v3_20261113_001/ | 四公差排程、完整資料模型checkpoint／metrics／續訓資訊 |
| policy_pose_v3_c0p50_seed0_20261113_001/ | 已完成100epochs的V3小批ACT／DP，重要基線 |
| recollections_failed_grids_20261114_001/ | 七個失敗grid的成功新回合替換表與重收紀錄 |
| wandb/ | 已上雲的曲線、本地橋接狀態與雲端驗證 |
| reports/ | 最新驗證、失敗分析、驗收策略與重要測試通過報告 |
| absolute_tcp_v2/ | 四公差回播驗證與凍結來源 |
| splits_loader_v1/ | 資料分割與loader驗證 |
| ubuntu_validation_20261112/ | Isaac Lab 2.1相容性的重要歷史驗證 |
| collection_logs/、launch_logs/ | 正式收錄／模型啟動與恢復紀錄 |
| archives/ | 已刪歷史HDF5之前保留的唯一摘要／設定與清理稽核 |
| stop_for_container_restart_20261114.json | 已安全停止的checkpoint驗證 |
| resume_after_container_restart_20261114.json | 精確續訓命令與資料位置 |
| artifact_relocations_20261114.json | 本次移動的舊→新路徑對照 |

歷史JSON裡保留當時原始路徑；若檔案已移動，依relocations查新位置。不要為整理覆寫原始量測或checkpoint。
