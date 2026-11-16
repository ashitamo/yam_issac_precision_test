# Absolute TCP V2／reset 小批驗證

**正式驗收流程：fresh-process reset。** `validate_absolute_tcp.py`等待收錄程序完整退出，
再建立全新程序作TCP回播；parent不開Kit。既有完整episodes可用`--existing`唯讀驗證。
同程序官方reset是另外的診斷條件，0.10mm仍有失敗，不能聲稱已完全修好。

## 正式小批結果

四種公差使用相同9個核心來源指紋、共同480Hz／192/4／5mm/s設定。
每種公差4個位置、各1回合，原始16/16成功，獨立TCP回播16/16成功。
以下位置與姿態差為回播與原始觀測在相同物理時間的最大值。

| 公差 | 原始任務 | 完整process reset後TCP回播 | 最大位置／姿態差 | 獨立驗收結果 |
|---|---:|---:|---|---|
| 1.00mm | 4/4 | 4/4 | 0m／0rad | [result](../outputs/absolute_tcp_v2/process_c1p00_001/result.json) |
| 0.50mm | 4/4 | 4/4 | 0m／0rad | [result](../outputs/absolute_tcp_v2/process_c0p50_001/result.json) |
| 0.25mm | 4/4 | 4/4 | 0m／0rad | [result](../outputs/absolute_tcp_v2/process_c0p25_001/result.json) |
| 0.10mm | 4/4 | 4/4 | 0m／0rad | [result](../outputs/absolute_tcp_v2/process_c0p10_001/result.json) |

總表：[process_suite_final.json](../outputs/absolute_tcp_v2/process_suite_final.json)。
原始資料分別為 `data/absolute_v2_c1p00_final_006`、`data/absolute_v2_c0p50_process_001`、
`data/absolute_v2_c0p25_final_006`、`data/absolute_v2_c0p10_final_006`。
0.50mm驗證了「新收錄→收錄程序退出→新程序回播」的完整入口；其他三種使用`--existing`唯讀驗收。

**同程序診斷另列：** 同一最終核心版本的1.00／0.25mm為4/4，0.10mm為3/4；
0.50mm的最終正式資料未另跑同程序診斷，先前10mm/s版本為4/4。
0.10mm原collection_summary的`passed=false`仍保留；上表獨立驗收不是改寫該summary。

環境：Ubuntu22.04.5、RTX4090×2、driver550.144.03、Isaac Sim4.5.0、Isaac Lab2.1.0。
使用 `tools/python_lab21.sh` 與工作區隔離套件，沒有更動系統驅動或舊 campaign。
這是四個位置的小批測試，尚非289點全網格認證；沒有啟動 ACT／DP 訓練。

## 本次修改

1. 整批 reset 使用官方 `SimulationContext.reset(soft=False)`，重新初始化物理 views，
   再恢復 robot／peg、控制目標、effort、IK、任務及相機狀態。
   **修正原本遺漏的floating articulation root pose／velocity**：default root state加env origin，不能因world fixed joint而略過。
   `state` 路徑保留供局部 reset 與對照，也會恢復該列root。
2. 主要動作改為8維 BASE 絕對 TCP pose／XYZW quaternion／總開口。
   accepted pose 與實際 commanded pose 以 float32 位元相等檢查；重播 accepted action 不會再次改動 quaternion 最後一位。
3. 新 HDF5 schema 保存 requested／accepted targets，以及每個 servo tick 實際原生8關節目標、6軸 FF與drive預算。
   TCP回播走原IK；joint回播按原servo時間重播完整輸入，不以measured joint angles代替commands。
4. 共同數值設定為TGS192/4，插入5mm/s，開口10mm/s漸進卸載。
   物理480Hz、servo240Hz；scene與peg啟用CCD，以處理放開後落底的短暫離散碰撞穿透。
   Peg sleep／stabilization thresholds為0，避免微小對位時物件休眠。
   插入→開爪的轉換要求深度≥30mm並使用相同50µm接觸預算；最終孔內落底、穩定與整段幾何歷史驗收不變。
   PD仍為arm400/40、finger1000/17；重力補償啟用、總馬達預算10Nm、每指1.5N。
   質量、摩擦、插入深度≥30mm、50µm幾何門檻不變；落底仍要求放開並穩定。

詳細定義見 [action contract](CARTESIAN_ACTION_CONTRACT.md) 與 [V2 schema](DATASET_SCHEMA_V2.md)。

## 測試協定

每種公差同時測 `r08_c08`、`r00_c00`、`r00_c16`、`r16_c16`，每列1回合。
30Hz policy、240Hz servo、480Hz physics，逐回合保留 RGB-D、state、command及terminal證據。
正式流程收錄後完整結束程序，再以全新程序回播accepted absolute TCP actions。
另保留同程序官方simulation reset回播作診斷，其失敗不改寫。
回播必須實際任務成功、符合原幾何門檻，並且最大TCP位置差≤3mm；原始任務本身也必須成功。
另以獨立程序執行暖機→官方reset→native joint／FF／drive limits回播，直接核對每類輸入及TCP差異。

來源指紋涵蓋9個控制／記錄核心檔案；來源不符時回播工具拒絕認證。
相機render／forward按來源物理步時間重現，不推進物理時間；terminal中途子步以對應時間比較。
舊HDF5、manifest、summary與原始失敗標記全部保留。

## 候選與失敗紀錄

- `data/absolute_v2_c0p50_simreset_001`：128/4原始3/4、回播4/4，原始有開爪階段幾何超界。
- `data/absolute_v2_c0p10_simreset_001`：128/4原始4/4、回播4/4。
- `data/absolute_v2_c0p50_192_001`：192/4原始4/4、回播3/4；僅提高迭代仍有開爪階段超界。
- `data/absolute_v2_c0p10_192_001`：192/4原始4/4、回播4/4。
- `data/absolute_v2_c0p50_192_ramp_001`、`data/absolute_v2_c0p10_192_ramp_001`：
  加入漸進開爪後各自原始4/4、回播4/4。這些是探索候選，之後的最終資料使用固定來源指紋重跑。
- 固定來源、float32 quaternion輸入保持位元一致後的240Hz候選 `absolute_v2_*_final_001`：
  1.00／0.25mm各原始4/4、回播4/4；0.50mm原始3/4、回播3/4，0.10mm原始3/4、回播4/4。
  0.50mm遠角有瞬間底部穿透322µm；0.10mm遠角在插入早期徑向超界51µm。
  因此240Hz＋漸進開爪仍不夠，保留失敗結果，後續候選增加到480Hz並啟用CCD。
- `absolute_v2_c0p50_final_002`／`absolute_v2_c0p10_final_002`：480Hz＋CCD各原始3/4。
  前者因僅約6µm的徑向超界卡在嚴格零超界的開爪前判斷，後者一列微小對位超時，TCP持續修正時peg位姿長時間不變。
  原始檔完整保留，因原始已未通過，後續回播以STOP_REQUESTED停止，沒有聲稱其回播通過。
  後續候選關閉peg休眠，並讓階段切換使用既有接觸預算；未更改最終成功標準。
- `absolute_v2_c0p50_final_003`：上述修正後原始4/4、回播4/4。
  `absolute_v2_c0p10_final_003`仍原始3/4，一列微小對位超時，其回播停止並保留原始結果。
  後續將expert平移誤差修正gain從0.2改為1.0，每次最多100µm，旋轉gain仍為0.2；
  這是reference修正，arm PD與成功門檻不變。
- `absolute_v2_c0p25_final_004`原始4/4、同程序TCP回播4/4；`absolute_v2_c0p10_final_004`原始4/4、同程序TCP回播3/4。
  後者獨立全新程序TCP回播4/4、最大位置差皆0；獨立程序內先暖機再官方reset後，完整joint／FF／drive limits回播也是4/4、各輸入及TCP位置差皆0。
  `test_replay_dataset.py`新增重新產生之servo inputs差異診斷；同程序TCP在早期已有微小joint／FF差異，遠角插入後放大。

## Reset遺漏的定位

`test_reset_inputs.py`保持相同joint state，比較第一次初始化與移動後官方reset。
補root reset之前：q差0、TCP quaternion最大差5.96e-8、Jacobian最大差3.73e-9、gravity差0。
補root pose／velocity reset後：q、root、TCP pose、Jacobian、gravity各欄差異全0。
證據在 `outputs/absolute_tcp_v2/reset_inputs_001` 與 `reset_inputs_root_001`。
曾測試增加2個物理暖機步，未消除差異，已移除，不作為最終流程。
`absolute_v2_c0p50_final_005`補root reset後原始4/4、回播4/4；0.10mm的同版本原始4/4、回播3/4，
仍有接觸超界。因此root修正消除短測試的初始狀態差異，不代表完整接觸流程已必然重現；
後續共同插入速度降為5mm/s，減少30Hz setpoint每次下降的幅度。
`absolute_v2_c1p00_final_006`、`absolute_v2_c0p25_final_006`同程序收錄與回播均4/4；
`absolute_v2_c0p10_final_006`原始4/4、同程序回播3/4，一列未完成。
因此正式精密驗收採完整process reset，將全新程序和同程序條件分開報告，
不靠繼續調參宣稱同程序重現已解決。新入口會檢查原始episode標籤、完整結構、來源指紋與獨立回播結果；
原始任務失敗不可能被獨立回播重標為成功。

## 資料與CPU檢查

- 最終版本0.10mm[原生joint回播](../outputs/absolute_tcp_v2/joint_fresh_c0p10_final006_001/result.json)：4/4；arm targets、finger targets、FF、drive limits、TCP位置及姿態差全0。
- [資料稽核](../outputs/absolute_tcp_v2/dataset_audit_final.json)：16個完整HDF5皆為V2、8維absolute actions、T+1 observations；accepted TCP與command逐位一致。
- 每筆servo原生8關節目標、6軸FF及drive limits齊全、有限，`abs(FF)+drive_limit≤10Nm`；四組來源指紋相同並符合目前程式。
- 原始16回合expert逐物理步幾何診斷的最大徑向超界約1.31µm、底部穿透約1.65µm，均小於50µm門檻。
- [CPU測試](../outputs/absolute_tcp_v2/cpu_final_009.log)：80個通過，涵蓋absolute輸入、quaternion冪等、root reset、兩層控制輸入、dataset與process驗收條件。
- `summarize`拒絕把joint／同程序回播當成fresh TCP驗收；原始失敗標籤、缺列／錯列或來源不符皆不能通過。

## 固定來源與執行入口

完整來源／資產／文件快照：`outputs/absolute_tcp_v2/source_snapshot_final_001`，
`snapshot_manifest.json`列出逐檔SHA256與9個核心來源指紋；資料及驗收結果仍在原data／outputs目錄。
這份快照不包含外部Isaac Sim安裝或Lab完整原始碼，重建runtime請依 [runtime說明](UBUNTU_LAB21_RUNTIME.md)。

```bash
./tools/python_lab21.sh -u validate_absolute_tcp.py --device cuda:0 \
  --clearance_mm 0.10 --data_dir data/new_absolute_c0p10 \
  --output_dir outputs/new_absolute_c0p10
```

此入口僅處理一個固定孔位batch，預設4列；每次使用新的data／output路徑。
唯讀驗證現有完整batch時加`--existing`，仍需新的output_dir。

240Hz V2九個核心來源存於 `outputs/absolute_tcp_v2/source_core_240hz_001`，
480Hz＋CCD候選存於 `source_core_480_ccd_001`；兩者逐檔SHA256皆核對原資料metadata。

這支持開爪瞬間的接觸擾動是部分失敗來源，不能據此將所有舊0.10mm插入逾時歸因為同一原因。
絕對TCP消除了delta依賴量測狀態而改變setpoint的機制；不能單憑改格式宣稱物理必然一致。
目前同時調整了reset、動作格式、求解迭代與開爪流程，不能把所有任務成功改善全部歸功於reset。
已定位目前reset缺少root狀態恢復，沒有證據將其進一步稱為PhysX某個特定cache bug。

## 後續界線

小批成功後仍需全網格／多seed驗證、正式資料分割、ACT／DP V2 loader、訓練與rollout。
僅驗證headless Vulkan；本機無DISPLAY。系統映像的無關選配套件依賴仍非整體pip check乾淨狀態，
核心runtime與測試使用隔離overlay，詳見 [runtime](UBUNTU_LAB21_RUNTIME.md)。
