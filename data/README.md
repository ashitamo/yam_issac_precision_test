# V2 資料目錄

目前保留：

- `c0p50_checkerboard_20261113_001/`：目前 0.50 mm 交錯網格 campaign。32 回合、31 成功、1 失敗（r16_c00），pilot gate 未通過，未擴收。狀態以 campaign/status.json 為準。
- `absolute_v2_c1p00_final_006/`、`absolute_v2_c0p50_process_001/`、`absolute_v2_c0p25_final_006/`、`absolute_v2_c0p10_final_006/`：四公差最終 V2 驗證原始資料。

2026-11-13 經使用者確認，已移除 32 個早期調參／診斷試跑目錄的 114 個 HDF5，釋放約 24.3 GiB。
摘要、manifest、設定、診斷已先複製並驗證 SHA256，保留於
`outputs/archives/data_cleanup_20261113_001/historical_runs/`；明細為同目錄的 `cleanup_manifest.json`。
封存摘要不是原始錄影備份，已刪除 HDF5 無法由摘要還原。舊文件引用這些 data 路徑屬歷史紀錄。

本次新收錄的成功、失敗與中斷 partial 檔全部保留。訓練 loader 排除原始 task failure 及不完整回合。
使用新目錄收新版本資料，不覆寫既有 label／summary。詳見 ../docs/COLLECTION_V1.md 與 ../docs/TRAINING_V1.md。


最新：`c0p50_warning_center_checkerboard_20261113_001/` 為目前執行中的新版本17×17，
使用2mm warning-only、中央初姿態與LZF；試收 `c0p50_warning_center_pilot_20261113_001/` 四回合全通過。
舊 `c0p50_checkerboard_20261113_001` 已停止在112回合（111成功／1失敗），全部保留。
不同producer來源不混成同一訓練版本。效能報告在 ../docs/COLLECTION_PERFORMANCE_V2.md。

0.50mm warning_center全網格已289/289成功；其他公差正在主管排程依序收錄，
名稱分別為c1p00、c0p25、c0p10_warning_center_checkerboard_20261113_001。
即時總狀態見../outputs/multiclearance_pose_v3_20261113_001/status.json。


2026-11-14已按使用者要求啟動198位置選擇性補收：0.25mm1點＋0.10mm197點；
前七個失敗點的成功重收保留，其他成功位置不重跑。GPU0補完0.25後與GPU1一起收0.10，
新失敗另存並最多嘗試3次，模型訓練未恢復。狀態為outputs/collection_completion_v4_20261114_001/status.json。
詳細覆蓋／版本／監控見 [COLLECTION_COMPLETION_V4](../docs/COLLECTION_COMPLETION_V4.md)。
