# 實驗設定與進度｜2026-12-01

目前使用 Isaac Lab 2.1／Isaac Sim 4.5。新版示範從已夾住 peg 的姿態開始，依序搬運、對位、插入及放開。

| 項目 | 目前設定 |
|---|---|
| 示範覆蓋 | 1.0、0.5、0.25、0.1 mm 各 289 個點 |
| 訓練網格 | 從 17×17 取偶數列與欄形成 9×9，交錯分為 41 個訓練點和 40 個驗證點 |
| 300 epoch 實驗 | 各公差獨立訓練 DP，batch size 8，seed 0，輸入包含真實孔位和 peg 位姿 |
| 評估排程 | 每 15 epochs 跑完整驗證集與 81 點 rollout。每回合上限 12 秒，固定錄 5 個 seen 與 4 個 unseen 點 |
| 0.1 mm 收集 | CPU16，插入時使用 XY 閉迴路置中，下降參考深度 31.8 mm。放開後仍檢查孔內幾何、落底及穩定性 |

0.1 mm 的正式收集索引在工作區的
`data/direct_grid300_full_margin_c0p10_20261201/dataset_c0p10/collection_manifest.json`。
已核對 289 個不同點位的成功標記、HDF5 完整標記以及觀測與動作長度。
其中 287 點以 10 mm/s 插入，`r12_c16` 與 `r13_c16` 以 3 mm/s 補收。
索引記錄每筆軌跡的插入速度。舊的排程狀態保留補收前的 287 點紀錄。
0.1 mm 的 300 epoch 訓練尚未接上此合併索引。

資料、模型權重及 W&B 產物保留在工作區。較緊公差使用的錄製入口位於
[`tools/expert_repair/`](../tools/expert_repair/)。

## 歷史稽核｜2026-11-16

**只供確認設定，尚未啟動重訓。**「舊模型」指目前看影片的 epoch100；「fast 配置」已存在但不是該模型的訓練設定。
完整 checkpoint 參數／收錄 metadata 見[機讀稽核](../outputs/reports/experiment_setup_audit_20261116.json)。

## 1. 論文、官方程式與本專案的差異

| 項目 | 論文／官方 | 舊模型實際使用 |
|---|---|---|
| ACT obs | 當前1個時間點；4台相機是多視角 | 同一手腕相機的2個時間點；自訂歷史輸入與時間編碼 |
| DP obs | CNN版多數任務2個時間點；Block Push為3 | 2個時間點 |
| ACT action | 從現在起的未來序列 | 從現在起16步 |
| DP horizon | 常用16步；obs=2時由index1開始取可執行action | 16步全部從現在開始；adapter刻意改過對齊 |
| ACT temporal ensembling | 原論文有 | 目前未使用；每chunk才重推 |
| Policy來源 | 官方Git | ACT `742c753`／DP `5ba07ac`＋[本地patch](../third_party/patches/)＋YAM adapter；不是原論文原樣復現 |

時間軸（t＝當前；每步33.3ms）：

```text
目前兩模型：obs[t−1,t] → action[t … t+15]；chunk4執行[t … t+3]。
官方DP常見：obs[t−1,t] → action[t−1 … t+14]；從index1的action[t]開始執行。
```

**舊版訓練與推論的對齊是自洽的，但不是官方定義；不能只替舊模型改推論offset。**
來源：[ACT §IV](https://arxiv.org/html/2304.13705v1#S4)、[DP附錄Table VI／F](https://diffusion-policy.cs.columbia.edu/diffusion_policy_2023.pdf#page=15)、[官方DP配置](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/config/train_diffusion_unet_image_workspace.yaml)。

## 2. 任務、環境與資料

| 項目 | 實際設定 |
|---|---|
| 任務／軟體 | YAM單臂、真實夾持peg→搬運→對位→插入→放開；Isaac Lab2.1／Sim4.5 |
| 幾何 | 孔名義Ø10mm、工件Ø32×32mm；peg長50mm、質量25g；四個徑向公差1／0.5／0.25／0.1mm，peg直徑8／9／9.5／9.8mm |
| 實際有效間隙 | STL最小孔半徑約4.992667mm；相應徑向間隙約0.9927／0.4927／0.2427／0.0927mm |
| 初始／grid | peg中心(0.30,−0.08,0.025)m；手臂在grid中央上方；孔中心grid為(0.265,0.065)m周圍200×200mm、17×17、間距12.5mm；不加位置擾動 |
| 頻率 | physics480Hz、IK／joint servo240Hz、RGB與policy action30Hz；一個action保持1/30秒，不代表已到位 |
| 物理版本 | 新版採`fast_cpu16`：CPU、TGS位置迭代16／速度迭代4、CCD開啟；collector baseline與policy rollout預設使用此版。原資料GPU192保留；底層裸配置／歷史回播不改寫 |
| Arm／gripper | Arm PD400／40、重力補償、總力矩預算10Nm；gripper PD1000／17、每指1.5N、速度上限0.02m/s；摩擦靜1.0／動0.8 |
| TCP控制 | BASE絕對目標；DLS IK damping0.005、關節命令限速0.75rad/s（fast）；不是笛卡兒阻抗控制 |
| Reset | 全批使用官方simulation reset並恢復資產／控制器；正式資料回播以新程序隔離 |
| 數量／split | 每公差289筆：棋盤Train145、Val144、中央Train；四公差共1156筆；各公差獨立訓練，不混成單一任務 |
| 最新資料 | CPU16回播全通過；874筆原檔＋282筆重收。[來源索引](../outputs/replay_repair_20261116_001/coverage_manifest.json)是混合版本；loader現可直接接收此JSON，逐筆驗證回播證據與批次metadata，保留各來源版本 |
| 舊模型資料 | 只訓練0.50mm原始資料；未使用此次重收資料。每位置暫定1筆，並未證明多樣性足夠 |
| Expert | lift約0.82s、hold約0.002s；nominal插入5mm/s、指令深30.5mm；16個修復位置用有界XY置中＋31.8mm，成功門檻不變 |

## 3. 模型輸入／輸出與訓練

| 項目 | ACT | DP |
|---|---|---|
| 共同輸入 | 手腕RGB＋實際TCP pose＋夾爪總開口；無過去action、深度、peg真值或孔位真值 | 同左 |
| 影像 | 原始640×360→bilinear320×180；[0,1]後ImageNet normalize；無crop／色彩增強 | 同左 |
| State／action | 每幀10維：XYZ3＋rotation6D6＋開口1；ACT串接兩幀成20維；旋轉取矩陣前兩列 | State保留[2,10]；action10維 |
| 原始動作與單位 | HDF5／simulator為8維：XYZ(m)＋quaternion XYZW＋總開口(m)；模型輸出反正規化、6D旋轉轉回quaternion | 同左 |
| obs／target | obs2；target16；stride1、不跨episode；邊界重複端點並mask | 同左 |
| 正規化 | Train-only逐維mean／std | Train-only逐維min／max→約[−1,1]；內部normalizer為identity，避免重複正規化 |
| 數值底限 | 尺度≤1e−8時改1；**尚未對接近固定的旋轉分量設合理物理尺度** | 同左 |
| 視覺骨幹 | ResNet18＋FrozenBN；**隨機初始化** | ResNet18＋GroupNorm；**隨機初始化** |
| 主幹 | 官方DETRVAE；hidden256、encoder／decoder各4層、8 heads、dropout0.1、latent32 | 官方image UNet；channels128／256／512、embedding256、global observation conditioning |
| Loss／生成 | 正規化action L1＋10×KL；推論z=0 | epsilon MSE；DDIM、訓練100 diffusion timesteps、推論10次去噪、clip_sample=true；不是模擬論文的100次DDPM推論 |
| Optimizer | AdamW、全參數lr1e−4、weight decay1e−4 | AdamW、全參數lr1e−4、weight decay1e−6 |
| LR／梯度／EMA | cosine、無warmup；clip norm1；無EMA | cosine、無warmup；clip norm1；固定EMA decay0.995 |
| 舊正式run | seed0、100epochs、batch8、workers2；1,104,000 updates；無梯度累積 | 同左 |
| 精度 | 舊模型FP32參數，舊TF32旗標未記錄；不能宣稱全面禁用TF32 | 同左 |
| 現有fast配置 | batch64＋明確TF32；其餘參見[ACT配置](../configs/act_pose_v4_fast.json) | batch64＋明確TF32；[DP配置](../configs/dp_pose_v4_fast.json) |

**此處epoch是遍歷所有滑動視窗，不能直接與官方ACT的epoch比較。**

資料另存peg真實pose／速度、孔中心、joint／effort／原生servo指令，**只供expert、評分與診斷，不進policy**。
HDF5舊`policy_observation_keys`仍列joint；實際V3 loader已改TCP，不能只看該舊欄位判斷模型輸入。

## 4. 驗證、rollout與成功判定

| 項目 | 實際／狀態 |
|---|---|
| Offline Val | 舊run每epoch全量；fast配置為固定512 windows、全量每20epochs提出，累計validation時間預算≤5%；不足時明確延後 |
| 存檔／rollout | 100epochs時每5epochs存檔、每10epochs提出rollout；最佳完整Val與subset checkpoint分開；JSONL／TensorBoard記錄，W&B由獨立工具同步 |
| 開發／最終評估 | 規劃開發16Train＋16Val，最終289點；目前依要求只跑1／3點診斷，不宣稱全網格模型成功率 |
| 近期手動rollout | CPU16、GPU1推論／渲染、chunk4（7.5Hz重推／30Hz執行）、timeout32s；fast配置檔仍是chunk8／中央1點，**尚未同步成新重訓方案** |
| 插入成功 | 曾抬起，孔內幾何通過且深度≥30mm；不等同完整task success |
| 完整任務成功 | 再要求開口≥59.5mm、落底tip高度誤差≤0.2mm、位置估計速度≤5mm/s，連續穩定0.1s |
| 品質警告 | 全程徑向／底部超界>50µm僅警告；最終孔內幾何仍是必要條件 |
| 已知結果 | 最近3點正式0/3，但r05_c06已達約32mm孔內深度，因未達開爪門檻仍逾時；資料回播全通過不代表模型rollout成功 |

## 5. 重訓前仍待確認／實作

- 已授權兩模型分兩張卡；最新指示為**暫不啟動**。16:01主機快照僅桌面程序；最後稽核GPU1另有PID2893915（約5.8GB／70%，container無法辨識擁有者）。ACT→0／DP→1僅規劃，啟動前須重查。
- obs尚未決定：遵循論文會是ACT1／DP2；若統一obs2，ACT必須標示為歷史擴充版。obs8@10Hz不是原論文設定，且不能與30Hz action直接套用同一時間索引。
- 混合來源loader已接上驗證索引；官方DP時間對齊、旋轉正規化修正、對位片段抽樣方案仍未實作／定案。
- 新run的horizon、chunk、batch、預算、種子、rollout GPU／排程及開爪成功條件，先確認並凍結；不沿用舊結果當新版證據。

## 6. 本輪建議（尚未重訓）

- 正規化：ACT保留mean/std、DP保留min/max；共同處理近乎固定的rotation6D分量，避免微小姿態變化被過度放大。旋轉identity／尺度下限尚待實作與檢查。
- obs：建議兩模型維持一致的2幀。升至4／8幀，影像編碼工作量約2／4倍；總訓練時間尚未實測，不能直接等比例估算。
- action chunk：建議4（30Hz下0.133秒）；預測horizon16與每次執行幾步分開設定。現有fast訓練配置仍為8，尚未套用此建議。

固定物理範圍正規化候選：XYZ用任務安全工作區的固定上下界；rotation6D各分量直接用天然範圍[−1,1]；開口用機械有效範圍。TCP位置不能直接套joint角度限值，也不能把XYZ包圍盒當作可達性保證。此方案尚未套用，仍需凍結位置邊界並檢查資料覆蓋；舊模型保留原normalizer。

已驗證資料讀取：`--data_dirs outputs/replay_repair_20261116_001/coverage_manifest.json`，另指定單一`--clearance_mm`。不能與其他資料目錄同時傳入，也不會自動掃入失敗／重試檔案。
