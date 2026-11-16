# Ubuntu Isaac Lab 2.1 原生驗證（2026-11-12）

本報告區分相容工程驗證與研究資料驗收。所有資料／log 使用新目錄；未啟動全網格，未續寫 Windows campaign。
本機環境、重建與依賴限制見 [UBUNTU_LAB21_RUNTIME.md](UBUNTU_LAB21_RUNTIME.md)。

## 已落實的修正

1. Standalone Sim 沒有 `isaacsim` pip distribution metadata。版本檢查與資料 provenance 改為缺少 metadata 時讀原生 `isaacsim.core.version.get_version()`；不捏造套件版本，也不跳過版本／driver 檢查。
2. Kit FastFinder 曾混載 overlay SciPy 1.15.3 與內建 1.10.1。啟動器在 Kit 前預載一致科學套件；不修改原 extension 二進位檔、不停用 Isaac namespace 載入。
3. `close_simulation` 原先先 stop，會進入 Lab 2.1 的 STOP callback 無限 render 迴圈。現在先透過原生 `clear_instance()` 解除該訂閱，再 stop／close。已用原生程序正常退出驗證。
4. 對齊使用顯式最短軸旋轉，避免單向量估計出現不必要 yaw；保留 XYZW／WXYZ 邊界。
5. 新分支數值基線為 TGS **64/4**，場景 velocity iterations 上限也設為 4，避免來源 USD 的 16 次覆蓋上限。插入速度改為 **10 mm/s**。原 64/16、20 mm/s 的數據屬舊設定；不可混當同條件資料。
6. 落底穩定速度改為 **50 ms XYZ 位置 envelope / 時間**，仍要求 ≤5 mm/s 且穩定滿 100 ms。原生速度完整留在 HDF5，結果另記兩種量測。失敗樣本末段約 3.3 秒的 30 Hz 位置樣本完全不變，但 raw speed 最高約 10.6 mm/s，證據在 `outputs/ubuntu_validation_20261112/settling_speed_audit.json`。這是穩定量測定義變更，不宣稱與 main 瞬時 solver velocity 完全等效。
7. 相機 row identity 新增獨立顏色／深度測試；標記只存在該診斷場景，不進資料收錄。
8. 精度 subset 改走正式 collector 同一套 `CartesianYamEnv`／native DLS；新增 clearance、grid、physics profile 選項。舊 joint-space 結果保留為不同控制路徑證據。
9. 回播新增 env_id 完整性防護與初始誤差／首次分歧／最大分歧時間點紀錄；按原 HDF5 相機 physics steps 重現 render／forward 時序。原 `batch_entries` 本來已按 row 保存，排序是防護，並非已證實的原始錯誤。

維持：每軸 10 Nm、3 rad/s、arm PD 400/40、每指 1.5 N、gripper 1000/17、原質量與摩擦、0.050 mm 徑向／底部幾何門檻、30 mm 最終插入深度。未改成焊接 peg 或無碰撞任務。

## 基本 gate 證據

根目錄：`outputs/ubuntu_validation_20261112/`。

| Gate | 證據與結果 |
| --- | --- |
| CPU 契約 | `cpu_final_001.log`：66 tests 通過 |
| USD／關節／STL audit | `assets.log`、`validation/asset_audit.json`：通過，無 unresolved references |
| GPU0 四環境 reset | `reset_final_001/result.json`：通過 |
| GPU1 四環境 reset | `gpu1_reset_002/result.json`：通過並正常退出 |
| 原生 Jacobian／DLS | `cartesian_final_001/cartesian_result.json`：中心與遠角通過（該輪尚使用 raw 落底速度） |
| Headless RGB-D | `camera_001/rgb.png`：640×360 非黑圖；depth 360×640；GUI 未驗證 |
| 原生相機 row identity | `camera_mapping_005/result.json`：四列紅／綠／藍／黃及約 0.125 m 深度全部通過 |

早期 `camera_mapping_001`～`004` 是診斷工具的 marker 放置／Fabric 初始化問題；`002` 另發生同卡額外程序顯存不足。保留 log，不當成正式相機通過證據。

## 尚未採用的候選

- 低速休眠設定、較大關爪 preload、插入積分／比例姿態修正、末段 taper、PD800、5 mm/s、PGS 等比較均留在 outputs 及差異 patch 中。
- PD800 在單一 240 Hz 兩點測試通過，但半步長／強求解仍有約 0.06–0.12 mm 超界，沒有採為預設。
- PGS 對照出現關爪失敗，沒有採用。
- 所有失敗仍保留原失敗標籤；沒有以回播或新版量測改寫先前 HDF5。

## 小批資料與最終狀態

最終小批結果會依下列 summary 的實際布林值判讀，不能以程序 exit code 或「完成動作」代替。
目前尚未宣稱 0.10 mm 數值收斂、289 點成功率或無人值守全 campaign 已通過。

| 公差 | 原始任務 | 同程序回播 | 全新程序回播 | 結論 |
| --- | ---: | ---: | ---: | --- |
| 1.00 mm | 4/4 | 4/4 | 未另跑 | 小批通過 |
| 0.50 mm | 4/4 | 4/4 | 未另跑 | 小批通過 |
| 0.25 mm | 4/4 | 2/4 | 4/4 | 需以獨立程序驗證回播；原 summary=false 不改寫 |
| 0.10 mm | 3/4 | 3/4 | 未另跑 | 未通過，r16_c16 插入逾時 |

各列使用相同四孔位：r08_c08、r00_c00、r00_c16、r16_c16。
資料分別為 `data/ubuntu_c1p00_render_matched_001`、`ubuntu_c0p50_render_matched_001`、
`ubuntu_c0p25_render_matched_001`、`ubuntu_c0p10_render_matched_001`。
所有 16 份 HDF5 的 T/T+1、時間與影像 frame 結構稽核通過；失敗任務仍保持 false。
彙總：`outputs/ubuntu_validation_20261112/four_clearance_summary.json`。

0.25 mm 獨立回播證據：`fresh_replay_c0p25_001/result.json`，來源指紋完全一致，初始 TCP 差 0，
四列最大 TCP 差 0～0.574 µm；未改寫原資料。這個對照顯示同程序 reset／暖狀態會影響回播；
尚未宣稱已消除 PhysX 內部暖狀態。新工具 `test_replay_dataset.py` 可按 batch 唯讀重播。

1.00／0.50 mm 同程序回播最大整軌跡 TCP 差分別約 1.324／2.512 mm，低於既有 3 mm 門檻。
這不是最終插入 XY 誤差，也不表示系統具有毫米級的插入誤差；幾何超界仍以 0.050 mm 判斷。

## 0.10 mm 最終數值 gate

`precision_cartesian_final_001/subset_summary.json` 為最終保留控制程式的完整對照，state=completed、all_passed=false。

| 數值設定 | 中心 | 遠角 | 最大徑向超界（中心／遠角） |
| --- | --- | --- | --- |
| 240 Hz、64/4 | 通過 | contact_violation | 0.00017／0.12793 mm |
| 480 Hz、64/4 | 通過 | contact_violation | 0.02066／0.09663 mm |
| 240 Hz、128/4 | 通過 | 通過 | 0.00016／0.00029 mm |

深度與 pre-insertion XY 的跨 profile 差異通過原收斂比較，**但接觸 gate 並未全部通過**，所以不能認證 0.10 mm。
額外 192/4 兩點也通過；128/4 的半步長卻在遠角 align 停留約 21.2 µm（門檻 20 µm）。
因此沒有只挑一組成功設定就把預設升為 128/4 或宣稱已收斂。
原生 sleep-state 探針回報 awake；sleep threshold=0 的對照未改善該停滯，不能將它確診為休眠問題。

目前的阻塞是窄公差下手指—peg 接觸與遠角微小位姿追蹤的數值可靠性。
下一步應固定該失敗案例，量測接觸 impulse、相對接觸點速度及摩擦／位置投影行為，
再選定可共同通過的數值設定。不可放寬 0.050 mm 幾何門檻、重標失敗，或直接展開正式全網格。

## 完成界限

- 已完成本機可用執行入口、CPU／原生基本 gate、相機 row identity、四公差小批與回播診斷。
- 已修正 standalone 版本讀取、科學套件混載、STOP callback 關閉卡住、最短軸旋轉與落底穩定量測。
- **仍未完成所有任務驗收**：0.10 mm 數值 gate 未通過，同程序 reset 回播仍有狀態敏感性。
- 整個既有映像的 pip check 尚非全綠，GUI 未驗證，未收 289 點、未建立 train/test split、未訓練 ACT／DP。
