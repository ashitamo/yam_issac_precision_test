# 四公差回播與失敗位置重收（2026-11-16）

目標：原coverage清單四公差各289筆，共1156筆。在新採用的CPU16物理環境重播
原始絕對TCP動作，只重收回播失敗的grid，再以新程序回播新資料。
原檔案、原成功標籤與原coverage清單不改寫。

## 完成結果

1156/1156通過CPU16指定批次情境的任務回播驗證。原檔大小與mtime全數未變。

| 公差 | 保留原資料 | 重收並通過fresh replay | 最終 |
|---|---:|---:|---:|
| 1.00 mm | 249 | 40 | 289/289 |
| 0.50 mm | 239 | 50 | 289/289 |
| 0.25 mm | 209 | 80 | 289/289 |
| 0.10 mm | 177 | 112 | 289/289 |

只替換282個位置，保留874筆原資料。重收過程保留6次expert失敗與10次新資料回播失敗，
經工程修正後最終全通過，沒有改寫這些原始失敗結果。
4個worker，實際最高448個模擬環境同時運作；campaign含重收／修正／再驗證約59.1分鐘，
前置32／64／128批次測試另計。147項測試通過。

最終索引：`outputs/replay_repair_20261116_001/coverage_manifest.json`；
精簡報告：`outputs/reports/replay_repair_20261116.json`；
逐grid來源表：同reports目錄`replay_repair_20261116_grid_results.csv`。
通過代表插入任務成功，並非不同batch／backend軌跡逐值相等。
最終選用的新資料回播中，全軌跡最大TCP差約69.6µm、peg位置差約0.643mm，
各grid的峰值與最終深度／姿態保存在原回播結果，不以成功率掩蓋軌跡差異。

## 入口與即時狀態

```bash
./tools/python_lab21.sh tools/replay_repair_status.py
```

- 工作狀態：`outputs/replay_repair_20261116_001/status.json`
- 原始唯讀清單：同目錄`inventory.json`
- 僅列已通過來源：同目錄`coverage_manifest.json`
- 原回播／新資料回播結果：同目錄`replays/job_*/status.json`
- 重收RGB-D資料：`data/replay_repair_20261116_001/job_*/episodes/`

這份coverage是明確的混合來源索引，並非舊單一來源訓練manifest；
不繞過既有loader的來源／物理契約檢查。

## 並行與時間

單個新程序批次實測（無影像重存）：CPU32約60.7秒／32筆、CPU64約92.7秒／64筆、
CPU128約169.2秒／128筆。不同同時負載與最長episode會影響結果，
不是同一條軌跡的嚴格比例比較。GPU16／64環境約111秒／64筆，僅作對照，
不混入CPU16的通過結果。

依32核心CPU與顯存實測餘裕，增加為4個工作程序；每個回播批次最多128環境。
各程序獨立執行，渲染按worker slot分配到兩張GPU。
重收上限增加至64環境（16已通過，32與64批次依實際失敗數執行），由GPU0或GPU1渲染，物理仍CPU16；修補資料優先做新程序回播。
視剩餘的最長episode與失敗數更新ETA，status的ETA只計原資料回播（假設所有worker slots投入回播），
不包含尚未知數量的重收、再次回播及工程修正時間。

## 判定與來源

- 物理480Hz、servo240Hz、policy30Hz、solver16；其他設定依原檔metadata。
- 不同來源設定先分組，避免把不同初始姿態／控制設定混在同一場景。
- 每列在**原記錄結束的精確物理步**擷取任務狀態，沒有任意延長動作以改判成功。
- 完成插入、孔內幾何、深度與穩定判定沿用既有任務；歷史幾何超界仍僅警告。
- 固定指令回播不需要重新輸出RGB-D，相機外觀不參與碰撞；每次物理更新與任務檢查保留。
- 比較初始位姿、逐步TCP／peg差異，保存來源檔大小／mtime與評估程式指紋。
- 這是跨runtime相容性驗證，不能稱為原GPU192來源的同版本回播證書。

每個case經過`replay_pending`→`verified_original`或`recollect_pending`。
只有expert新資料成功且新程序回播也成功，才成為`verified_replacement`。
若expert或新資料回播仍失敗，分別保留`needs_expert_fix`／`needs_replay_fix`，
不把失敗當成功，不盲目重試去隱藏問題。

## 中止與續跑

在工作目錄建立`STOP_REQUESTED`，工作程序會保留已完成結果。
移除該標記、確認舊supervisor已退出後，以相同目錄續跑：

```bash
./tools/python_lab21.sh tools/replay_repair_campaign.py \
  --output_dir outputs/replay_repair_20261116_001 \
  --batch_envs 128 --collection_envs 64 --workers 4 --resume
```

已完成的結果保留；仍存活的工作程序由PID續接。非正常退出若留下未完成的worker，
會明確報錯，不將缺檔或程序錯誤記成任務失敗。需要修改物理／expert時，
先讓舊工作完成或停止，再以新來源指紋執行修正批次；不得冒稱同版本結果。

## 遇到的expert失敗與修正

0.10／0.25 mm有少數peg已落底，但開爪後停在孔壁邊界：幾何包絡在亞微米尺度
跨越保守孔半徑，無法連續通過穩定判定。另有原先成功的新示範，在不同批次列數回播
時因微小接觸差異出現同類問題。所有失敗HDF5與回播結果保留。

新增明確選用的`--expert_profile centered_insert_v1`：插入中加入有界XY置中
（每次最多5µm、累計最多0.3mm），開爪前保留有效間隙75%的包絡餘裕；
指令深度30.5→31.8mm，減少最後放開落底的距離。歷史nominal策略仍可明確選用。
成功深度30mm、最終孔內幾何、穩定時間、物理／servo頻率、PD與力矩限制皆不改。
先在temp單點驗證expert及fresh replay，再只用於需要工程修正的位置。

可以用明確case清單與診斷原因續接修正，已通過的case會被拒絕重收：

```bash
./tools/python_lab21.sh tools/replay_repair_campaign.py \
  --output_dir outputs/replay_repair_20261116_001 \
  --batch_envs 128 --collection_envs 64 --workers 4 --resume \
  --repair_cases 0.10/r10_c16 --repair_profile centered_insert_v1 \
  --repair_reason '已定位的孔壁邊界問題；先通過單點驗證'
```

這個指令必須在舊supervisor退出後執行；仍在工作的獨立worker可續接。
完整但包含任務失敗的收錄批次，會分別保留成功及失敗列，不視為缺檔／基礎設施錯誤。
