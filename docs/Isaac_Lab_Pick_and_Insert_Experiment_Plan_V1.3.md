# Isaac Lab Pick-and-Insert 實驗規劃 V1.3

> 2026-11-16：目前實際執行參數與官方設定差異，見[完整 setup（精簡版）](EXPERIMENT_SETUP_CURRENT.md)。本輪只確認設定，暫不啟動重訓；下方歷史進度不代表最新實作狀態。

> **研究主題（暫定）**：Investigating Precision Limitations, Overfitting, and Impedance Control in Imitation Learning for Peg-in-Hole Manipulation  
> **更新重點**：不同 Radial Clearance 對應**不同的 Demonstration Dataset 與獨立訓練的 Policy**；不做 Multi-Clearance Training。Peg 由 Gripper 實際夾取，而非固定於末端。
>
> **動作格式修訂**：第一版以 **Robot BASE frame 的絕對 TCP Pose + 絕對夾爪開口** 為主要 Policy／Dataset／Simulator Action。Simulator、expert、recorder與兩層回播已實作[V2契約](CARTESIAN_ACTION_CONTRACT.md)；共用ACT／DP loader與分割v1已完成，模型訓練pipeline仍待實作。既有delta HDF5不改寫。
>
> **2026-11-13分割決策**：Train145／Val144棋盤交錯、中央Train；development rollout各16；最後評估全289，非獨立holdout。清單與讀取介面見[SPLITS_AND_LOADER_V1.md](SPLITS_AND_LOADER_V1.md)。

## 1. 研究目的與問題

本研究以 NVIDIA Isaac Lab 的 **Pick-and-Insert** 任務，分析模仿學習（Imitation Learning, IL）在高精度操作上的性能，以及訓練過程與低階控制器對結果的影響。

| 編號 | Research Question | 核心比較 | 主要指標 |
|---|---|---|---|
| **RQ1** | **IL 是否存在 Precision Limitation？** | 不同 Radial Clearance 下，各自訓練的 ACT / Diffusion Policy | Task Success、Insertion Success、Pre-Insertion XY Error |
| **RQ2** | **Overfitting 的模型在 Seen Configuration 下是否有更好的精度？** | 同一資料集／訓練 Run 的不同 Checkpoints；Seen vs Unseen | Train/Val Loss、Seen/Unseen XY Error、Success |
| **RQ3** | **Cartesian Impedance Control 是否改善精密操作能力？** | 固定相同 Policy／初始條件，替換 Position 與 Cartesian Impedance Controller | Insertion Success、XY Error；必要時診斷 Contact Force |

**研究界線：**

- 不預設 IL 有固定的精度上限，也不預設 Overfitting 一定改善 Seen 精度。
- **成功插入 ≠ 插入前定位誤差已小於 Clearance**；接觸與順應性可能協助完成插入。
- RQ3 主要比較**接觸插入能力**，不預設 Impedance Control 會提高自由空間絕對定位精度。
- Checkpoint Selection / Validation Loss 分析是研究 RQ2 的工具，不是唯一研究主題。

## 2. 模擬環境與任務

| 項目 | 規劃 |
|---|---|
| Simulator | NVIDIA Isaac Lab / Isaac Sim |
| Robot | I2RT YAM（先確認資產、末端與可用控制介面） |
| Gripper | Parallel-Jaw Gripper（具體型號待確認） |
| Task | **Pick-and-Insert**：Approach Peg → Grasp → Lift → Move/Align → Insert |
| Workpiece | **圓柱體 Ø32 × 32 mm** |
| Hole | 中央 Through-Hole |
| Hole Diameter | **Ø10 mm（主要實驗）**；Ø16 mm（後續可選，不納入第一輪） |
| Peg | 圓柱，長 **50 mm**，直徑依 Clearance 決定 |
| Peg Attachment | **實際夾取**；不得固定焊接於 TCP |
| Peg Initial Pose | 固定、可重現 |
| Peg / Hole Orientation | 固定，不做姿態泛化 |
| Target Insertion Depth | **30 mm（暫定）** |
| Placement Error / Randomization | 第一版不加入 |
| Policy Observation | 第一版固定 Wrist RGB + q6（rad）+ 夾爪總開口（m）；Depth／TCP量測／速度／FF／Peg-Hole真值僅診斷，不輸入Policy |
| Policy Action | ACT／DP 共用 **絕對 TCP Pose（Robot BASE frame）+ 絕對夾爪總開口**；詳見 §2.1 |
| 第一輪 Low-Level Controller | **Position Control**：絕對 TCP 目標 → IK → 絕對 Joint Position Targets；實作與追蹤精度須驗證 |

**幾何與成功判定的最低要求：**

1. Peg 必須由 Gripper **實際抓起**，而非透過固定約束直接跟隨末端。
2. **Grasp Success**：Peg 已被夾持、抬離桌面，且未掉落。
3. **Insertion Success**：以模擬器 Ground-Truth Peg / Hole Geometry 驗證 Peg 真正進入 Hole 且插入深度 ≥ 30 mm；不能只看 TCP 下降距離。
4. **Task Success = Grasp Success 且 Insertion Success**。
5. **Pre-Insertion XY Error**：在預先定義的接近插入時刻，計算 Peg 軸線與 Hole 軸線在 Hole 入口平面的水平偏差（mm）。固定該測量時刻／條件，避免不同實驗使用不同的取樣點。

Gripper 夾持幾何只需要能穩定抓取、完成 30 mm 插入且不發生非預期干涉；**不把夾持位置或 Peg 外露長度當成主要研究指標**。

### 2.1 絕對動作契約與回播一致性

**第一版主方案為絕對 TCP；絕對 joint angle sequence 用於低階控制診斷。** ACT／DP、expert、資料收錄、模擬器入口與回播必須遵守同一份明確版本的 action contract。

| 項目 | 第一版定義 |
|---|---|
| TCP Action | `[x, y, z, qx, qy, qz, qw, opening]`：絕對位置、絕對姿態與絕對夾爪總開口 |
| 座標系 | 各環境機械臂的 **BASE frame**；不包含平行環境的 world origin 平移 |
| 單位 | 位置／開口為 m；姿態為正規化 XYZW quaternion；關節角為 rad |
| TCP 定義 | 固定同一個 TCP frame 與 gripper-to-TCP transform，寫入 metadata |
| 模擬器語意 | 輸入 pose 就是絕對 setpoint；不得再與當下量測 pose 相加或做 delta 累積 |
| 下層控制 | 每個 policy tick 接受一次絕對 TCP setpoint；servo 可依即時狀態重新求 IK／追蹤，但不得把同一 action 重複積分 |
| 低階診斷紀錄 | 每個 servo tick 實際送出的絕對 arm joint targets、夾爪 targets、時間戳，以及使用的 feedforward effort 等輸入 |

若模型內部使用其他姿態表示，須透過固定、可測試的轉換還原上述絕對姿態；記錄表示法、正規化與 quaternion 符號一致化規則。安全限制須明確拒絕或記錄處理結果，分別保存 requested target、實際 accepted／issued target 與 measured state，不能把量測結果冒充 action。

**兩層回播分開驗證：**

1. **絕對 TCP action replay（主要驗收）**：按原 policy 時間戳播放實際接受的絕對 TCP pose／開口，走相同 IK 與控制器。可保證輸入 setpoint 序列一致；IK 結果與物理軌跡是否一致仍需量測。
2. **絕對 joint-command replay（控制層診斷）**：按原 servo 時間戳播放實際發出的絕對關節目標及夾爪目標，略過重新求 IK；若原控制使用 feedforward effort，也須按原序列重現。這用來隔離 IK／Cartesian adapter 與物理接觸的差異，不取代主要 TCP action 驗收。

回播必須核對 robot／peg 初始 pose 與 velocity（robot包含root及joints；world fixed joint不代表可以略過floating root state）、controller buffers、actuator／solver 設定、控制頻率、render／forward 時序及來源版本。以全新 simulator 程序作為可重現性的基線，再另外驗證同程序 reset 能否達到相同允收條件。

**目前實作選擇：** 正式精密資料驗收以 `validate_absolute_tcp.py` 的fresh-process reset為主；
每個收錄batch及其回播使用獨立程序，完整重建CUDA／PhysX／USD／camera／controller。
同程序官方reset保留作對照，目前0.10mm尚未全通過，不把該失敗重標為成功。

**絕對動作消除了「量測狀態不同，因此相同 delta 產生不同絕對目標」的問題；它不自動保證物理軌跡相同。** 即使關節命令相同，接觸／摩擦求解、未重設的內部狀態或數值差異仍可能影響結果。輸入一致性與輸出重現性要分別檢查，不要求以放寬成功門檻換取通過。

**格式遷移要求：** 新格式使用新的 schema／action version 與 data_dir；舊 delta-action dataset 保留原標記。若以原始當時量測 pose 與 action 組合出絕對目標，須驗證與當時實際 issued target 一致；若原 HDF5 已保存實際 issued target，優先核對並使用該紀錄。不能只更改欄位名稱或 metadata 就宣稱舊資料已變成新格式。

## 3. Workspace 與 Grid

| 項目 | 規劃 |
|---|---|
| Workspace | **200 × 200 mm**（Hole Center 的 XY 範圍） |
| Grid | **17 × 17**（289 個位置） |
| Center-to-Center Spacing | **12.5 mm**；含區域兩端點：200/(17−1) |
| Train / Val 基本配置 | **Checkerboard Interleaved**，`(row+col)%2=0`為Train；中央`r08_c08`為Train |
| Train Positions | 145 |
| Val Positions | 144；先前草圖稱Test的棋盤位置，現在定義為Val |
| XY Perturbation | 不加入；每次使用精確的 Grid Coordinates |
| 前置驗證 | 先進行 YAM Reachability、Grasp / Insertion Expert 成功率檢查 |

對所有 Clearances，**使用同一份 Grid 位置清單及相同 Train/Validation/Evaluation Split**，避免空間配置成為混淆因素。

### 3.1 資料分割原則（2026-11-13 決策，固定v1）

- **Train**：全部145個偶數棋盤位置；各位置的所有frames／episodes都只能進Train。
- **Offline Val**：全部144個奇數棋盤位置，以這些位置的expert demonstrations計算Validation Loss；不再從145個Train位置切25點。
- **Train development rollout**：從Train位置池固定16點，近似4×4均勻覆蓋，用於衡量已訓練位置表現。
- **Val development rollout**：從Val位置池另外固定16點，近似4×4均勻覆蓋；兩組合計每checkpoint 32回合。
- **全網格最終評估**：全部17×17＝289點，包含Train、Val與開發rollout位置。先固定checkpoint與比較規則，再跑完整網格，分別報告Train145／Val144／All289。

唯一位置依據為 [`splits/checkerboard_v1/manifest.json`](../splits/checkerboard_v1/manifest.json)，另提供Train、Val、兩組rollout及final_all的角色清單；四公差、ACT／DP、所有seeds共用相同ID。
Rollout以4×4理想anchor為基礎，各自在對應棋盤位置池選最近且不重複的16點，距離相同時依row、col決定；沒有用示範成功率挑位置。
位置圖見 [grid_split.png](../splits/checkerboard_v1/grid_split.png)。v1固定後若需改位置，另建新版本，不修改既有清單。

**評估定義：** Val未參與optimizer更新，但其離線loss與16點rollout可參與checkpoint選擇，兩者位置重疊是此設計的一部分。
最終289點評估不是獨立未見holdout，不能將其稱作獨立Test泛化；若看完結果繼續調參，該輪屬於開發評估。
Checkerboard主要檢驗 **Spatial Interpolation**，不宣稱Workspace外的Extrapolation。

### 3.2 ACT／DP共用資料入口

`dataset_v2.AbsoluteTcpDataset`以位置manifest分Train／Val；同一位置不跨集合，不做frame-level隨機切分。
每個dataset只接受單一公差與同一收錄來源版本，預設要求完整145／144位置；小批須明確開啟partial模式並回報缺少位置。
兩種模型共用RGB／state／8維absolute TCP資料與時間對齊規則，observation/action horizon可配置；邊界使用padding與mask，不跨episode或讀取未來觀測。
Normalization只由Train有效frames擬合，再供Val沿用；不包含padding或terminal observation。細節見 [SPLITS_AND_LOADER_V1.md](SPLITS_AND_LOADER_V1.md)。

## 4. RQ1 — 不同 Clearance 使用獨立 Dataset 與獨立訓練

**固定 Ø10 mm Hole**，藉由改變 Peg Diameter 設定 Radial Clearance：

\[
\text{Radial Clearance}=\frac{D_{\mathrm{hole}}-D_{\mathrm{peg}}}{2}
\]

| Radial Clearance | Hole Diameter | Peg Diameter | 獨立 Demonstration Dataset | 每 Seed 的模型 |
|---|---|---|---|---|
| **1.00 mm** | Ø10.00 mm | **Ø8.00 mm** | `dataset_c1p00` | ACT、DP |
| **0.50 mm** | Ø10.00 mm | **Ø9.00 mm** | `dataset_c0p50` | ACT、DP |
| **0.25 mm** | Ø10.00 mm | **Ø9.50 mm** | `dataset_c0p25` | ACT、DP |
| **0.10 mm** | Ø10.00 mm | **Ø9.80 mm** | `dataset_c0p10` | ACT、DP |

### 4.1 明確的訓練原則

1. **四種 Clearance 各自收集 Scripted Expert Demonstrations。**
2. **每一份 Dataset 都獨立訓練 ACT 與 Diffusion Policy。**
3. **不將四種 Clearance 混合成單一 Multi-Clearance Dataset。**
4. **不把只在一種 Peg Diameter 訓練的 Policy，直接測另一種 Peg Diameter，當成 RQ1 的主要結果。**
5. 各 Dataset 對應**同一組 Grid IDs、資料量、收集程序與訓練流程**；Peg Diameter / Clearance 為刻意改變的任務條件。
6. 每一種 Clearance 都先以 Scripted Expert 驗證成功率與接觸求解穩定性；尤其 **0.10 mm** 必須確認物理步長、接觸精度與求解器設定足夠可靠。

因此正式設計為：

\[
4\ \text{Clearances}\times2\ \text{Policies}\times3\ \text{Training Seeds}
=\boxed{24\ \text{Training Runs}}
\]

這是正式實驗的**目標數量**，不是一開始就全部執行。先從 **0.50 mm** 完成 Pilot。

### 4.2 RQ1 的主要評估

- Task Success Rate
- Insertion Success Rate（須清楚標記分母：全部 Rollouts 或僅成功 Grasp 的 Rollouts）
- Pre-Insertion XY Error（mm）

**解讀限制：** 不同 Clearance 同時代表不同 Peg Diameter、各自的資料與獨立訓練的模型。本研究比較的是 **在各自對應訓練條件下，IL 面對更嚴格插入需求的操作表現**，而非聲稱純粹改變 Clearance 的單一因果效果。

## 5. RQ2 — Overfitting 與 Seen Precision

### 5.1 要檢驗的假設

> 隨訓練進展，IL 對已訓練 Grid Positions 的操作精度，可能在 Validation Loss 不再改善甚至上升後繼續提升；這個趨勢不一定發生於 Unseen Positions。

不預設假設成立。**Validation Loss 上升不是 Overfitting 的唯一判準**；須結合 Training Loss、Train/Val Gap、Seen/Unseen Rollout 指標分析。

### 5.2 訓練與 Checkpoint Schedule

| 項目 | 暫定設定 |
|---|---|
| Policies | ACT、Diffusion Policy |
| 每 Clearance 的 Dataset | 獨立一份，兩種 IL 使用相同資料 |
| Training Budget | **100 Epochs**（Pilot 後檢查是否充分） |
| Actual Optimizer Steps | 依 DataLoader / Batch Size / Gradient Accumulation 紀錄 |
| Seeds | **3**（正式實驗；Pilot 各先跑 1） |
| Train / Validation Loss | 每 Epoch 記錄 |
| Checkpoint Save | 每 **5%** Training Progress（5%、10%……100%） |
| Rollout Evaluation | 每 **10%** Training Progress（10%、20%……100%） |
| 定期 Rollout Positions | 固定 **16 Train + 16 Val**，共32回合；所有Checkpoints使用同一份v1名單 |

**百分比優先於固定 Step 數：**

\[
S_{\mathrm{total}}=\text{100 Epochs 的實際 Optimizer Steps}
\]

\[
S_{\mathrm{eval},k}\approx \frac{k}{10}S_{\mathrm{total}},\quad k=1,\ldots,10
\]

目前 100 Epochs，因此每 10 Epochs Rollout 一次；實際還需記錄對應 Optimizer Step。不同 Policy 的同一百分比不代表相同收斂程度。

### 5.3 核心評估與分析

| 指標 | 分析目的 |
|---|---|
| Training Loss | 擬合程度 |
| Validation Loss | 離線泛化指標 |
| Held-out Action Error（可選） | 跨檢查點的動作預測誤差；需固定採樣／推論設定 |
| Seen Pre-Insertion XY Error | 已訓練位置的精度是否改善 |
| Unseen Pre-Insertion XY Error | 未訓練位置是否同步改善 |
| Seen / Unseen Task Success | 精度差異是否轉化成任務結果 |

**主要比較方式：** 在**同一 Clearance、同一 Policy、同一 Seed** 中，分析 Checkpoint 變化；之後再彙整各 Seeds。ACT 和 DP 的原始 Training Loss 定義不同，不直接比較其絕對數值。

**必做圖表：**

1. Training / Validation Loss vs Training Progress。
2. Seen / Unseen Pre-Insertion XY Error vs Training Progress。
3. Seen / Unseen Task Success vs Training Progress。
4. 預先選定的最佳Validation-Loss、Late、Best Development-Rollout Checkpoint，在**全網格289點最終評估**上的比較；相同checkpoint可去重。

**評估解讀：** 定期Val rollout是Development Evaluation。最終全網格也包含這些位置，須明確列出重疊與Train／Val子組，不宣稱為獨立holdout。

## 6. RQ3 — Position Control vs Cartesian Impedance Control

在已完成 RQ1/RQ2 的模型上，選擇少數代表性 Checkpoints，比較兩種控制器，不重新展開全部 Checkpoints 的完整矩陣。

| 控制條件 | Position Control | Cartesian Impedance Control |
|---|---|---|
| Policy Weights | 相同 | 相同 |
| Policy Observation / Action | 相同；絕對 TCP Pose + 絕對夾爪開口 | 相同；絕對 TCP Pose + 絕對夾爪開口 |
| Peg/Hole Geometry | 相同 | 相同 |
| Initial Conditions | 相同 | 相同 |
| Free-Space Tracking | 先調校／驗證 | 先調校／驗證 |
| Contact Handling | Position Tracking | Cartesian Stiffness/Damping / Compliance |

主要觀察 Task Success、Insertion Success 和 Pre-Insertion XY Error。**若出現插入差異但對位誤差相近**，可再補 Contact Force、Tracking Error 作機制診斷。

**必要前置條件：** 確認 YAM 的 Isaac Lab 資產與 Actuator 模型支援所需的 Torque / Effort Command；若無法實作真正的 Cartesian Impedance，不能僅把 Position PD 改名稱當成阻抗控制。

**解讀注意：** Controller 切換可能改變 Closed-Loop State Distribution，不能直接把全部改善歸因於「定位能力提高」。

RQ3 固定的是 Policy 的絕對 TCP 動作語意與推論流程，兩種控制器可產生不同的關節／effort 命令。絕對 joint-command replay 屬於 Position Control 的診斷工具，不用來替代 RQ3 的 Policy rollout。

## 7. Scripted Expert 與資料收集

### 7.1 任務流程

1. Reset Robot / Peg / Workpiece 至指定 Grid Position。
2. Approach Peg。
3. Close Gripper / Grasp。
4. Lift Peg。
5. Move to Hole / Align。
6. Insert 至目標深度。
7. 以 Ground Truth 判定成功；儲存 Observation、Action、Robot State、Episode Metadata。

### 7.2 資料收集要求

- Expert 可以使用 Ground-Truth Peg/Hole Pose 產生動作，但 **Policy Observation 不應包含 Expert 專用的 Ground-Truth Hole Pose**。
- 同一 Grid Position、同一初始狀態、同一 Deterministic Scripted Expert 下，不要重複製作完全相同的示範充數。
- 不同Clearances **各建獨立Dataset**，Train／Val／rollout／final位置ID一律使用同一份v1清單。
- 收集到的 Demonstrations 需標記 `clearance_mm`、`peg_diameter_mm`、`grid_id`、`episode_success`、`seed`、`initial_state`。
- 新收錄以 §2.1 絕對 TCP action 為主；同步保存 requested／issued TCP targets、servo 絕對 joint targets、控制輸入、量測狀態與各自時間戳。ACT／DP loader 必須核對 schema 與 action version，禁止默默混合 absolute 與 delta 標籤。
- 驗證絕對 TCP replay 與低階 joint-command replay，分別報告 setpoint 一致性、追蹤誤差、實際任務成功與接觸幾何。獨立回播結果不能覆寫原始任務失敗標籤。
- **暫定每位置1筆**：每公差145筆Train＋144筆Val，共289筆；145筆訓練示範是否足夠尚未證實。若Pilot失敗，先檢查示範、動作／觀測與多樣性，再決定是否擴充。

## 8. 實驗執行順序與預算

### Phase 0 — Environment & Expert Validation

- 完成 YAM / Gripper / Ø32 Workpiece / Peg-Hole 幾何。
- 實作 Pick-and-Insert Scripted Expert。
- 驗證 Reachability、成功判定與 0.50 mm Clearance 的接觸穩定性。
- 完成絕對 TCP action contract 的程式／schema 遷移，核對 Simulator 實際收到的目標，通過兩層回播與 reset 對照。

### Phase 1 — 0.50 mm Pilot

- 只建立 `dataset_c0p50`。
- ACT、DP **各訓練 1 Seed**，驗證 100 Epochs、Checkpoint Schedule 與 Rollout Pipeline。
- 確認能在 Seen / Unseen Positions 取得有意義、非全零或全滿分的評估訊號。

### Phase 2 — RQ1 + RQ2 正式實驗

- 建立四個獨立 Dataset；各自訓練 ACT、DP，各 3 Seeds。
- 每 5% Save，每 10% Rollout。
- 依 Clearance 分析精度限制及訓練過程表現。

**若所有24個Runs都採用10次Checkpoint Rollout、每次32個Positions：**

\[
24\times10\times32=7{,}680\ \text{Rollouts}
\]

此數字僅為**定期評估**，不含Expert、Pilot、epoch0基線、全網格最終評估及RQ3。
若每run只評估1個固定checkpoint，24×289＝6,936個最終回合；若比較3個不同checkpoint，最多20,808個，重複checkpoint可去重。

### Phase 3 — RQ3 Controller Comparison

- 選擇少數代表性 Clearance 與 Checkpoints。
- 固定 Policy 和 Episode Initial States，比較 Position 與 Cartesian Impedance。
- 視結果決定是否需要診斷 Contact Force / Tracking Error。

### Phase 4 — 結果分析

- 梳理 RQ1：各自訓練下的 Clearance–Success / Error 關係。
- 梳理 RQ2：Train/Val Loss、Seen/Unseen Precision 與 Checkpoint 關係。
- 梳理 RQ3：Controller 對插入成功率與定位誤差的不同影響。
- 報告限制：Sim-to-Real、圓柱對稱性、單一任務、Dataset Size、物理接觸精度。

## 9. TODO Checklist

### A. Isaac Lab 環境

- [ ] 確認 YAM Robot USD、Joint Limits、Actuator 與 Gripper 控制能力。
- [ ] 建立 Ø32 × 32 mm 圓柱 Workpiece、Ø10 mm 中央通孔。
- [ ] 建立四種 Peg Diameter（Ø8.0 / Ø9.0 / Ø9.5 / Ø9.8 mm），Peg Length 50 mm。
- [ ] 定義 Peg Tip、Hole Top Plane、Insertion Depth 及 Success 判定。
- [ ] 實作 Grasp / Lift / Insert，確認不會因 Gripper / Workpiece 非預期干涉而失敗。
- [ ] 建立 200 × 200 mm、17 × 17 Grid，檢查所有候選位置的 Reachability。
- [ ] 驗證 Contact Solver／Physics Time Step，優先完成 0.50 mm，再驗證 0.10 mm。

### B. Expert & Dataset

- [ ] 完成 Pick-and-Insert Scripted Expert。
- [ ] 確認 Expert 在 0.50 mm 下穩定成功。
- [x] 固定第一版Wrist RGB＋q6＋總開口；診斷／privileged欄位不進Policy。
- [x] 決定主要 Policy Action：BASE frame 絕對 TCP Pose + 絕對夾爪總開口（規劃決策完成）。
- [x] 實作絕對 TCP simulator／expert／recorder 共用契約與 V2 schema。
- [x] 實作ACT／DP共用V2 loader：核對版本、frame、時間、split，提供horizon／padding／mask與Train-only normalization；模型training pipeline仍待實作。
- [x] 保存每個servo tick的絕對joint targets／FF／drive limits，完成兩層回播與reset對照；正式fresh-process小批四公差通過，同程序0.10mm仍3/4，詳見[驗證報告](ABSOLUTE_TCP_V2_VALIDATION.md)。
- [x] 固定v1 Train145／Val144／development16＋16／final全289的位置manifests，附位置圖。
- [ ] 收集 `dataset_c0p50`，輸出 HDF5（或模型所需格式）。
- [ ] 檢查影像、Robot State、Action Timestamp 與成功標記。
- [ ] Pilot 通過後，建立 `dataset_c1p00`、`dataset_c0p25`、`dataset_c0p10`。

### C. Training & Evaluation

- [ ] ACT Training Pipeline：1-Seed Pilot。
- [ ] DP Training Pipeline：1-Seed Pilot。
- [ ] 確認 100 Epochs / Dataset Size 足以產生有意義的 Learning Curve。
- [ ] 每 5% Save Checkpoint、每 10% Rollout 的排程與 Logging。
- [ ] 計算 Pre-Insertion XY Error、Grasp / Insertion / Task Success。
- [x] 固定16 Train＋16 Val development位置ID；模型rollout runner仍待實作。
- [x] 確立全網格289點最終評估定義，明列Train／Val／development重疊；不稱獨立holdout。
- [ ] 正式執行 4 Clearances × 2 Policies × 3 Seeds。

### D. Analysis & Controller

- [ ] RQ1：比較各 Clearance 的 Task Success、Insertion Success、XY Error。
- [ ] RQ2：繪製 Train/Val Loss 與 Seen/Unseen Precision 的 Checkpoint Curves。
- [ ] RQ2：檢查是否真正出現可支持 Overfitting 的 Train/Val 分歧。
- [ ] RQ2：分析預先選定Best Val Loss／Late／Best Development Rollout的全網格最終評估，分列Train／Val／All。
- [ ] 確認 Cartesian Impedance Controller 的實際 Torque/Effort 支援與調校。
- [ ] RQ3：固定 Policy Checkpoints 比較 Position / Cartesian Impedance。
- [ ] 必要時補充 Contact Force、Tracking Error、Failure Type 診斷。
- [ ] 整理研究限制、主要結論與後續改善方法。

## 10. 已確定 vs 尚待驗證

| 類型 | 項目 |
|---|---|
| **已決定** | 三個 RQs；Pick-and-Insert；圓柱 Workpiece Ø32 × 32 mm；Ø10 Hole 為主；四個 Clearance 各自建立 Dataset 並獨立訓練；200 × 200 mm、17 × 17 Grid；不加入 Placement Error；主要 Action 為 BASE frame 絕對 TCP Pose + 絕對夾爪開口，另保存 servo 絕對 joint targets 作診斷；100 Epochs 作為初始預算；每 5% Save、每 10% Rollout |
| **初步暫定** | Peg Initial Pose；Target Insertion Depth30mm；Position Controller實作細節；3 Seeds；模型horizons與架構超參數 |
| **分割與輸入已固定v1** | Train145／Val144交錯，中央Train；development各16；最終全289；Wrist RGB＋q6＋開口；8維BASE absolute TCP，共用loader |
| **需先驗證** | YAM Gripper／Torque Control可行性；0.10mm全網格可靠性；145筆Train示範與100 Epochs是否足夠；模型rollout與全網格評估runner |
| **目前不做** | Multi-Clearance Training；額外 Placement Error；Orientation Generalization；Cross-Embodiment；將 Ø16 Hole 納入第一輪 |

---

**執行原則：** 先做 **Ø10 Hole、0.50 mm Radial Clearance、Position Control 的完整 Pilot**，再擴充不同 Clearances，並使用同一批訓練所得 Checkpoints 同時回答 RQ1 與 RQ2；最後挑選少數代表性模型進行 RQ3 Controller Comparison。


### 官方 policy 實作與啟動收錄（2026-11-13）

依使用者指定，ACT／DP 必須以官方 Git 原始碼修改；禁止以自行重寫模型作為正式實驗基線。
固定 commit、適配範圍、訓練入口及差異見 [TRAINING_V1](TRAINING_V1.md)。
ACT 保留官方單幀觀測，DP 使用兩幀；兩者共用 RGB／q6／開口與 8 維絕對 TCP 目標，
此觀測歷史差異須記錄於結果，不能宣稱架構或超參數完全一致。
0.50mm 先收固定32點並要求全部成功，再擴至289；收錄狀態見 [COLLECTION_V1](COLLECTION_V1.md)。
目前僅完成訓練程式工程驗證；100 epochs、3 seeds、其餘公差與 closed-loop rollout runner 仍未完成。


最新學習介面V3：依使用者要求，ACT／DP均為320×180、history2、實測TCP pose10輸入與rotation6D動作10輸出；
舊run已保存停止，新GPU1雙模型run為outputs/policy_pose_v3_c0p50_seed0_20261113_001。
規格與驗證見 [POLICY_INTERFACE_V3](POLICY_INTERFACE_V3.md)；較早joint-state／ACT單幀描述屬舊版本紀錄。


2026-11-14使用者最新驗收決策：全程50µm幾何超界改品質警告，任務成功與品質分開；
對位採有效間隙自適應寬鬆門檻（一般100µm／0.2°，0.10mm約46µm／0.088°）。
最終孔內、插入深度、開爪、落底／穩定仍保留。長程訓練與收錄維持停止，舊資料不改標。
已用新來源獨立小量驗證，規格與結果見 [TASK_ACCEPTANCE_WARNING_V4](TASK_ACCEPTANCE_WARNING_V4.md)。
注意舊collection producer hash已不同，不可直接以新來源resume舊campaign混入同版。
