# V2 收錄程序

使用者已授權開始收資料。目前先收 0.50 mm，GPU 0 收錄，GPU 1 做官方 policy 工程驗證。

- campaign：`data/c0p50_checkerboard_20261113_001`
- 監控：campaign 的 `status.json`；永久 checkpoint 為 `collection.json`。
- 發布索引：`dataset_c0p50/manifest.json`，只將完整、稽核過的 episodes 提供 loader。
- 順序：先交錯收固定 rollout Train 16 + Val 16，再擴至 17×17 全 289。
- 第一批 32 點必須全成功才擴收；task failure 保留、不重標、不用重跑結果覆蓋。
- 每最多 4 個位置另開全新 Isaac 程序，避免已知同程序 reset 差異。
- producer、collector、loader、split 來源與 assets 已 hash 鎖定，收錄期間不更改。
- 保留至少 20GB 磁碟空間，啟動 batch 前另檢查最差批次大小。

停止：建立 campaign 下 `STOP_REQUESTED`，supervisor 通知 worker 收尾。
續收使用 `collect_dataset.py --data_dir CAMPAIGN --clearance_mm 0.5 --resume`。
非正常中斷時須先確認 lock owner 與 worker 都已不存在，核對 active batch 的完整 episodes 並發布已完成項目，
再封存 stale lock。不能只刪 lock 就重跑，也不刪除 partial 檔案。

本次 container 中斷時，前 20 筆皆成功（Train 10／Val 10）；active batch_005_attempt_00
只有 4 個 `.partial.hdf5`、summary 無完整 episode，全部保留。確認舊 PID 已不存在後封存 lock，
使用原始凍結來源 `--resume` 啟動新 attempt，跳過前 20 筆已完成位置。
恢復 log：`outputs/collection_logs/collection_c0p50_20261113_001_resume_001.log`。

此文件中的 20 筆為恢復當時快照；即時數量請讀 status.json。

最新完成快照：32 回合、31 成功（Train 15／Val 16）、1 失敗 r16_c00；
state=pilot_failed，未擴至289。失敗標記 expert_controller_failed，不代表已定位物理原因。
2026-11-13 清理只影響較早歷史試跑，本 campaign 全部保留；明細見 data/README.md。


## 使用者授權擴收（2026-11-13）

使用者要求快速診斷後，若無法立即解決，直接收完 17×17，再回頭檢查失敗。
已使用 `--resume --continue_after_pilot_failure --device cuda:0` 在背景續收剩餘257點。
`pilot_gate` 仍為 failed，`continue_after_pilot_failure=true` 記錄明確繼續指令；不改標成功，
不重跑已完成32點來掩蓋失敗，也不刪除 partial 檔。
只修改 supervisor 的擴收政策；9個 producer、物理、expert、loader、split 與 assets 不變。
原始凍結 snapshot 保留；supervisor 版本鏈保存於 campaign/supervisor_revisions/，
續收只允許驗證過的 supervisor 單檔差異，不接受 producer 變更混入。
此次 supervisor 修改有4個單元測試，含 failed／pending gate 與 producer 變更拒絕測試。
log：`outputs/collection_logs/collection_c0p50_20261113_001_fullgrid_001.log`。

快速診斷 `outputs/reports/expert_r16_c00_diagnostic_20261113.json`：
夾取成功，align 階段 peg 相對夾爪位移達2.0008557mm，超過原2mm門檻；未進入插入。
這是停止條件及滑移跡象，不是已定位根因。未改 PD、夾力、接觸或判定門檻。


## 警告版與中央初姿態新來源（2026-11-13）

依使用者最新要求，2mm相對位移改為warning-only；舊來源收錄停在112回合。
新版本使用固定網格中央上方14cm朝下初姿態，RGB-D改LZF無損壓縮，
4位置真實試收4/4通過後，已啟動 `data/c0p50_warning_center_checkerboard_20261113_001` 全新17×17。
GPU0維持4環境；GPU1 ACT／DP持續使用固定舊資料。監控預設已轉向新campaign。
舊producer hash不同，不能直接--resume舊campaign或混稱同版正式訓練資料。
實測、限制與報告見 [COLLECTION_PERFORMANCE_V2](COLLECTION_PERFORMANCE_V2.md)。


最新四公差排程已啟動：0.50mm289/289全成功並以完整Train145／Val144訓練，
GPU0依序收1.00／0.25／0.10mm，GPU1依序跑各公差ACT＋DP seed0／100epochs。
主管狀態在outputs/multiclearance_pose_v3_20261113_001/status.json，詳見 [排程說明](MULTICLEARANCE_PIPELINE_V1.md)。


2026-11-14使用者最新驗收決策：全程50µm幾何超界改品質警告，任務成功與品質分開；
對位採有效間隙自適應寬鬆門檻（一般100µm／0.2°，0.10mm約46µm／0.088°）。
最終孔內、插入深度、開爪、落底／穩定仍保留。長程訓練與收錄維持停止，舊資料不改標。
已用新來源獨立小量驗證，規格與結果見 [TASK_ACCEPTANCE_WARNING_V4](TASK_ACCEPTANCE_WARNING_V4.md)。
注意舊collection producer hash已不同，不可直接以新來源resume舊campaign混入同版。


2026-11-14已按使用者要求啟動198位置選擇性補收：0.25mm1點＋0.10mm197點；
前七個失敗點的成功重收保留，其他成功位置不重跑。GPU0補完0.25後與GPU1一起收0.10，
新失敗另存並最多嘗試3次，模型訓練未恢復。狀態為outputs/collection_completion_v4_20261114_001/status.json。
詳細覆蓋／版本／監控見 [COLLECTION_COMPLETION_V4](COLLECTION_COMPLETION_V4.md)。
