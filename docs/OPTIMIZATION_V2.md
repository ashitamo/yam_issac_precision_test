# 模擬、訓練與單點 rollout 實測（2026-11-16）

本輪使用官方 Git ACT／DP 與現有資料，不重收、不覆寫舊結果。所有暫存測試在
`temp/optimization_v2_20261116/`；精簡結果在 `outputs/reports/optimization_v2_20261116.json`。
先前內容已提交 `0201932`，validation budget 已提交 `8b0a6b6`。

## 1. 低迭代模擬

新增明確 profile：`reference_gpu192`、`fast_cpu16`、`fast_cpu32`。
新快速訓練配置的 rollout 使用 CPU16；保留原收錄的 GPU192 設定與來源驗證。
物理480 Hz、servo240 Hz、policy30 Hz、PD與重力補償不變。

中央0.50 mm、相機開啟、單 expert：

| 設定 | 成功 | 回合 wall time |
|---|---|---:|
| 舊 GPU192 | 是 | 149.20 s |
| GPU16 | 是 | 58.19 s |
| GPU32 | 是 | 58.13 s |
| CPU16 | 是 | 21.83 s |
| CPU32 | 是 | 21.89 s |

CPU16 約6.8倍，19.38秒模擬需21.83秒，接近即時、尚未快於即時。
這是不同數值環境的任務層比較，不宣稱與GPU192軌跡逐值相同。
CPU16另測0.50邊角、0.10中央與邊角，expert均成功。
0.25與1.00中央也已通過（23.88／23.40秒）；四公差中央均通過小測。

fast profile 也可略過未使用的 servo trace 與關節診斷，非 observer 物理子步只取得任務必要觀測。
所有子步的成功、幾何與逾時檢查保留，收錄預設仍保留完整 trace。
同一CPU16中央expert，精簡前後582筆邊界動作／TCP／joint／peg完全相同；
wall 21.83→22.44 s，沒有證明額外提速，不將這項算入速度收益。

中央舊資料在CPU16絕對TCP回播成功。邊角r16_c00固定TCP回播失敗，
改播原生joint target＋FF＋drive limits仍失敗，但CPU16閉迴路expert成功。
因此不能只歸因IK，也不能認定CPU引擎錯誤；舊開迴路軌跡對握持／接觸差異敏感。
新工具 `check_backend_replay.py --command_mode joint` 明確標為跨環境診斷，
不放寬正式資料回播的來源hash驗證。既有資料可繼續訓練，CPU16全面相容性尚未證實。

## 2. learned rollout：尚未修好成功率

只測中央r08_c08，沒有289點評估。初始渲染與記錄影像差約0.18/255，
離線同一記錄觀測的第一步XYZ誤差中位數：ACT約0.95mm、DP約0.11mm；
沒有證據顯示全域單位／座標轉換錯誤。小量微調與額外單點100epochs後仍未插入。
單點 Train／Val 仍遵守原交錯分割，僅診斷，不能當正式訓練成果。

延長單點微調後 ACT 能夾起，但停在peg上方，未完成搬運；DP能夾起搬運，
之後偏離孔位。同模型GPU16的15秒診斷中，DP也駛向錯誤位置（約x=.172、y=.166），
與CPU16相似，因此不能只歸因CPU backend；ACT在GPU16也未能維持握持。
這些15秒截斷診斷不作正式成功率。ACT前5秒旋轉state曾達約14個標準差，是需優先定位的分布偏移，
尚不能證明它就是唯一根因。DP前5秒normalized state仍約±1.23，不能套用同一解釋。
固定真實記錄影像／位置與diffusion亂數，只改輸入姿態0.01°，第一步位置最大改變
ACT4.32mm／DP1.93mm；0.05°時DP可達6.29mm。這直接證實輸入姿態敏感性，
但不等於已找到所有閉迴路失敗原因。可用`audit_policy_sensitivity.py`重現。
離線低誤差不代表閉迴路成功，不使用expert代跑或真值作模型輸入。

新增 `audit_policy_recording.py` 與 `evaluate_policy.py --diagnostic_reference`：
記錄初始影像、逐步TCP、動作、peg與normalized state；reference只作診斷，不進模型。
`--policy_device`／`--render_device` 可讓CPU物理配GPU推論與渲染。

自動rollout支援v2請求的1–4點明確子集；新快速配置僅中央1點，兩模型均H=8。
單點queue已實際跑完；ACT H=8的60秒模擬耗54.43秒（1.10倍即時），仍未插入。
舊v1開發32點請求仍保留。結果的總點數、Train／Val分母及W&B按實際子集計算。

追加的診斷試驗：只在單點Train觀測加同一history共享的0.01°姿態擾動，
Val、影像、動作標籤與正規化統計不變，沿用官方訓練再1000updates。
同一離線敏感性測試下降到ACT1.15mm／DP1.10mm，但兩者60秒單點rollout仍失敗，
ACT握持表現更差，DP仍有握持與路徑偏離。**不升格為正式配置**。
可用`train_onepoint_diagnostic.py --state_rotation_jitter_deg .01`重現，預設仍0。
這輪改善模擬／訓練速度與診斷能力，沒有解決learned insertion成功率；
下一步應隔離觀測正規化與閉迴路分布偏移，不能用更多epochs或更高solver數代替驗證。

## 3. batch與精度

新增 `act_pose_v4_fast.json`／`dp_pose_v4_fast.json`：batch64、TF32，
RGB180×320、觀測2、action horizon16、TCP rotation6D與Train-only正規化不變。
沒有新增生產影像快取或修改workers。`--initialize_from` 提供新run權重初始化，
沿用原Train-only normalizer，重建optimizer；與resume分開，保留來源檢查。

compute-only benchmark使用同一1024個真實樣本、含反傳／AdamW／DP EMA：

| 模型 | B8 FP32 samples/s | B64 TF32 samples/s | 比值 |
|---|---:|---:|---:|
| ACT | 280 | 840 | 3.0× |
| DP | 320 | 776 | 2.4× |

**完整資料管線的等量11700樣本比較**：ACT 67.77→50.00秒、DP63.17→48.31秒，
實際約1.36×／1.31×。包含相同資料讀取及validation；不同batch的更新次數不同，
不能據此聲稱等量資料後學習品質相同，也不能把compute-only比值當全訓練提速。
TF32同權重動作最大XYZ差約20–22µm；不是精度零損失證明。
BF16測得約277µm ACT／732µm DP差異，即使FP32輸出頭仍偏大，因此快速配置選TF32。

## 4. validation ≤5%

見 `VALIDATION_BUDGET_V1.md`。累計wall time預算5%、固定分層512個windows、
每20epochs提出全量驗證、完整結果與subset各自記錄及選checkpoint。
短訓練實測validation約0.4–1.3%。預算不足時會延後全量驗證，
`final_validation_pending=true` 明確保留，不能宣稱已完成全量validation。

## 重現入口

```bash
./tools/python_lab21.sh tools/benchmark_single_expert.py --headless --device cpu \
  --runtime_profile fast_cpu16 --cameras --output_dir temp/my_cpu16_probe
./tools/python_lab21.sh evaluate_policy.py --headless --device cpu \
  --runtime_profile fast_cpu16 --policy_device cuda:0 --render_device cuda:0 \
  --checkpoint /path/to/checkpoint.pt --grid_ids r08_c08 \
  --scope cpu_backend_probe --output_dir temp/my_policy_probe
./tools/python_lab21.sh -m unittest discover -s unit_test -p 'unittest_*.py'
```

驗證：140項CPU單元／整合測試通過，另有上述原生Isaac單點測試。
