# 四公差收錄與完整資料訓練排程

2026-11-13使用者授權將其他公差收錄與訓練跑下去。
0.50mm新版本全網格已289/289成功；先前Train15／Val16的V3小批ACT／DP均完成100epochs，
這次另外建立完整資料run，不覆寫小批checkpoint，也不把小批結果當完整資料實驗。

## 已啟動

主管程序：`tools/run_clearance_campaigns.py`。
總狀態：`outputs/multiclearance_pose_v3_20261113_001/status.json`。

| 公差 | 收錄資料 | 初始狀態 |
|---|---|---|
| 0.50mm | `data/c0p50_warning_center_checkerboard_20261113_001` | 289成功，已稽核Train145／Val144，完整資料ACT／DP訓練中 |
| 1.00mm | `data/c1p00_warning_center_checkerboard_20261113_001` | 收錄中 |
| 0.25mm | `data/c0p25_warning_center_checkerboard_20261113_001` | 排隊 |
| 0.10mm | `data/c0p10_warning_center_checkerboard_20261113_001` | 排隊 |

GPU0每批4環境、每批全新程序，依序收1.00→0.25→0.10，各289位置。
延用中央14cm初姿態、2mm warning-only、480Hz／192/4、原對位與插入幾何門檻。
0.50mm既有檔案為LZF；其餘三組明確使用gzip level1降低原始資料占用，均為無損，
不改像素、資料型別、解析度或policy影像前處理。壓縮設定保存於各campaign。
資料實際位於專案獨立檔案系統，啟動時可用約1TB；不能拿父目錄/workspace的overlay容量當專案容量。
主管與collector設30GB安全水位，低空間會請目前工作保存停止，不刪資料。

GPU1每次同時訓練同一公差的官方ACT＋DP，公差之間排隊。
每模型seed0、100epochs、batch4、RGB320×180、history2、實測TCP/rotation6D state10與action10。
目前完整0.50mm資料為Train88315個時間步、Val87198個時間步，遠大於先前小批；耗時也會更長。
這次共排8個模型run（4公差×2模型），沒有宣稱已執行3seeds。
各公差run：`outputs/multiclearance_pose_v3_20261113_001/c{公差標籤}_seed0/{act,dp}`。

## 稽核與失敗標籤

每個campaign收錄完成後，重新檢查V2結構、時鐘、source、runtime與grid索引。
成功位置完整Train145／Val144時，以預設完整覆蓋檢查訓練，不帶allow_partial。
若部分expert失敗，原始標籤與資料保留；僅成功示範進loader，保存missing_grid_ids，
以allow_partial明確標記partial_pilot，不能宣稱完整成功覆蓋。
若Train／Val任一為空或稽核失敗，標blocked_audit並保留原因，不自動拿Train冒充Val。
每個訓練run資料集合固定，不隨其他campaign收錄而增加。
原始producer／assets hash在主管與各collector中凍結；不能中途改expert後繼續冒充同版本。

## 監控、停止與恢復

原指令 `./tools/python_lab21.sh tools/monitor_jobs.py --watch` 已自動顯示四公差排程，
並切到當前收錄campaign與當前訓練公差，無需手動改路徑。
建立主管目錄的STOP_REQUESTED會轉送目前收錄與訓練，保存後停止啟動新工作。
主管若非正常退出，可在確認舊主管已不存在後加--resume接回仍存活且命令匹配的child；
已中斷的收錄／訓練不會被默默重跑或改標，需依各自checkpoint與來源核對再處理。

## 舊評估資源清理

舊ACT兩點評估已保存completed結果，卻卡在模擬器關閉階段超過六小時。
已驗證PID／命令後停止該worker及舊preview主管，保留結果與shutdown_hang_before_cleanup.json；
舊DP preview標deferred，避免繼續占GPU0。這不是新V3正式rollout結果。
目前完整32點與全289 learned-policy評估仍未執行，不能用離線loss代替成功率。


## 最新：使用者要求跨公差並行（2026-11-13）

主管改成 `tools/run_clearance_campaigns_parallel.py`，同一份status.json保持路徑不變。
僅終止舊主管本身，原1.00mm collector與0.50mm ACT/DP manager的PID／進度保留，
接手前狀態保存於sequential_status_before_parallel.json。

- GPU0：1.00mm四環境＋0.25mm四環境，兩個獨立Isaac程序。
- GPU1：0.10mm四環境＋目前完整0.50mm ACT/DP，合計12個收錄環境。
- AppLauncher依device設定physics_gpu及active_gpu，0.10mm的物理與渲染均使用GPU1。
- 各clearance之內device保持固定；位置、物理、控制頻率、producer、影像及成功門檻不變。
- 每個新4環境模擬器啟動前要求該卡至少12500MiB free，並預扣10000MiB處理啟動時間差。
- 資料完成且稽核通過後，允許不同公差的ACT/DP pair也並行，最多四組pair；
  每加一組要求GPU1至少8500MiB free，預扣5500MiB，保留顯存餘裕。
- GPU1原本運算已接近100%，因此單模型速度可能下降；並行啟動不保證總吞吐等比例增加。
- STOP_REQUESTED會傳給所有活躍collectors與所有訓練pairs；30GB磁碟保留仍有效。
- 新主管接回既有工作時會驗證PID命令與工作目錄，避免PID重用誤認其他程序。

監控同時顯示三組收錄與各組模型epoch／step。舊版序列排程描述保留作歷史，以上為目前模式。
若需要在主管退出後接回，用新parallel主管同一output_dir；不要另開舊serial主管與它競爭status檔。
