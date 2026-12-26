# Stage 1（7D 10 Hz 可動孔位）Off-Policy 保守 Critic 比較

## 1. 實驗目的

在相同的凍結離線資料（階段 1：孔位 ±15 mm、Peg ±5 mm 隨機化、7 維開閉爪、10 Hz Cartesian 阻抗）上，比較原版 **TD（Baseline）** 與三種無需額外網路的保守 Critic 訓練方法——**CQL**、**Cal-QL**、**APL**——哪一種能最快學會自主插入與放手，並分析各組的 Q 值尺度與後期梯度穩定性。

## 2. 實驗方式

四組皆沿用相同的 7 維 Hybrid SAC 架構（`SACAgentHybridSingleArm`，預訓練 ResNet-10），僅替換連續手臂的 `critic_loss_fn`，夾爪 `grasp_critic_loss_fn` 維持原版 DQN TD loss。對每個狀態 $s$ 抽 $N=4$ 個均勻隨機動作 $a_{\text{rand}} \sim U[-1,1]^6$ 與 $N=4$ 個當前 policy 動作 $a_\pi \sim \pi(\cdot|s)$，共 $2N=8$ 個 OOD 動作（以單次 3D action batch 計算）。

| 組別 | 方法 | Critic Loss 設計 | 核心差異 |
| --- | --- | --- | --- |
| **TD** | 原版 SAC | $\mathcal{L}_{\text{TD}}$ | 無保守正則項（基準組） |
| **CQL** | CQL (2020) | $\mathcal{L}_{\text{TD}} + \alpha_{\text{cql}}\,\mathbb{E}\big[\text{lse}(Q_{\text{rand}}, Q_\pi) - \log(2N) - Q(s, a_{\text{data}})\big]$ | 均等壓低 OOD 動作 Q 值並推高資料動作 Q 值 |
| **Cal-QL** | Cal-QL (2023) | 同 CQL，但將 $Q_\pi$ 替換為 $\tilde{Q}_\pi = \max\big(Q(s, a_\pi),\, G_{\text{MC}}(s)\big)$ | 以蒙地卡羅回報 $G_{\text{MC}}(s)$ 作為下界，防止 Q 過度壓成負值 |
| **APL** | APL (2023) | 同 CQL，但依資料來源加權：$w_{\text{demo}}=1.0$、$w_{\text{online}}=0.25$ | 對高品質示範／介入維持完整保守對齊，對含失敗探索的 online 降權 |

其中 $\text{lse}(\cdot)$ 為沿 $2N$ 個 OOD 動作取 `logsumexp`，固定 $\alpha_{\text{cql}} = 0.2$。實作見 [compare_hil_conservative.py](../../compare_hil_conservative.py) 與 [run_hil_wsl_conservative.sh](../../run_hil_wsl_conservative.sh)。

## 3. 實驗 Setup

- **資料集**：階段 1 的凍結資料（`stage1_hole15_peg5_10hz_001.pkl` 15 回合初始示範，加上 `stage1_hole15_10hz_001` 與 `stage1_hole15_10hz_resume30k_001` 兩段完整落盤的 `actor_buffer`）。去除結尾未結束回合後，共 **`online = 13,963` 筆**、**`demo + 真人介入 = 4,648` 筆**，合計 18,611 筆 7 維 10 Hz transition（動作單位 `tcp_speed_v2/12.5/0.2/10Hz`）。
- **訓練**：Seed 42、$\gamma = 0.97$、batch size 16（8 online + 8 demo）、總步數 **50,000 steps**、每 5,000 步存檔、WSL2 RTX 3060 GPU 執行（平均 `~29–31 it/s`，每組約 27–29 分鐘）。註：`TD` 組曾因系統重啟於 step 15,000 自動從 `checkpoint_15000` 無縫續跑至 50,000 步。
- **評估**：Windows 端同步開啟 headless `--hil-evaluation-actor`（無任何真人介入，孔位 ±15 mm、Peg ±5 mm、`--hil-impedance --hil-near-start --hil-firm-grip --hil-solver-profile reference`），每 50 個 learner step 接收最新權重並回報完整回合結果。

## 4. 實驗結果

### 4.1 學習速度與自主成功率

| 指標 | TD (Baseline) | CQL (2020) | Cal-QL (2023) | **APL (2023)** |
| --- | ---: | ---: | ---: | ---: |
| **首次自主成功步數** | 39,722 | 4,626 | **2,450** | 2,500 |
| **首次連續兩次自主成功** | 未達成 | 11,162 | 12,072 | **4,208** |
| **首次滑動 20 回合 ≥ 50%** | 未達成 | 21,740 | 22,150 | **19,989** |
| **首次滑動 20 回合 ≥ 75%** | 未達成 | 33,244 | 28,900 | **25,011** |
| **最高滑動 20 自主成功率** | 15%（46.9k） | 80%（41.1k） | 80%（30.9k） | **90%（30.9k）** |
| **最長自主連勝** | 1 | 8 | 7 | **18 連勝** |
| **末段 20 回合成功率（50k）** | 15%（3/20） | 75%（15/20） | 40%（8/20） | **80%（16/20）** |
| **末段失敗構成** | 10 timeout / 7 premature | 4 timeout / 1 premature | 3 timeout / 9 premature | 2 timeout / 2 premature |
| **末段成功平均步數** | 80.3 | 86.6 | **73.0** | 83.1 |

### 4.2 Critic 數值動態與後期穩定性（30k–50k 區間）

| 方法 | 50k `Q_data` | 30k–50k `Q_data` 範圍（標準差） | 30k–50k `td_loss` 平均 / 尖峰 | 30k–50k `critic_u` 平均 / 尖峰 | 50k `actor/grad_norm` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TD** | +0.379 | 穩定正值 | `0.0005`（50k） | `0.0047`（50k） | `0.007` |
| **Cal-QL** | **+0.230** | **`+0.07 ~ +0.40`（`std=0.06`）** | **`0.018` / `0.085`** | **`0.056` / `0.106`** | **`1.01`** |
| **CQL** | −4.937 | `−5.85 ~ −2.26`（`std=0.73`） | `0.369` / `2.804` | `0.192` / `0.327` | `3.87` |
| **APL** | −4.300 | `−5.39 ~ −1.46`（`std=0.72`） | `0.290` / **`3.087`** | `0.150` / `0.285` | **`10.08`** |

## 5. 實驗分析與關鍵發現

1. **保守 Critic 對純離線學習是決定性關鍵**：
   - 原版 TD 雖然 `td_loss`（0.00048）與 `critic_u`（0.0047）帳面最平滑，但缺乏對 OOD 動作的懲罰，Actor 往資料外的高估動作漂移，直到 step 39,722 才勉強成功 1 次，末段僅 15%。
   - 三種保守方法都在 **2,450–4,626 步** 內就出現首次自主成功，並全數衝上 **80%–90%** 峰值成功率。
2. **APL 學習最快、峰值與末段成功率皆最高**：
   - 僅 **4,208 步**就達成連續成功、**25,011 步**突破 75%、**30,900 步**達到 **90%（18 連勝）**，末段維持 **80%**。
   - 原因是 HIL-SERL 的凍結資料混合了高品質 `demo/介入` 與大量失敗的 `online` 探索，APL 透過來源加權避免把失敗 rollout 的動作盲目推高。
3. **為何後期 APL（與 CQL）會出現劇烈梯度震盪？**
   - **缺乏 Q 值下界造成負值漂移**：固定 $\alpha_{\text{cql}}=0.2$ 在 10k 步之後持續把 Q 壓成負值（原本 `[0, 1]` 獎勵卻漂到 `−1.5 ~ −5.8`，標準差 `0.72` 是 Cal-QL `0.06` 的 **12 倍**）。Q 曲面變深變陡後，Actor 經 $\nabla_\theta(-Q(s,\pi_\theta(s)))$ 回傳的梯度直接放大。
   - **來源不對稱權重放大跨狀態落差**：APL 對 `demo (1.0)` 與 `online (0.25)` 施力不同，在無下界約束下與 Bellman bootstrapping 交互作用，導致單批 `td_loss` 尖峰達 **`3.087`**、50k 時 `actor/grad_norm` 衝至 **`10.08`**。
   - 雖然同一狀態內的**相對排序**（`q_gap ≈ +0.28`）仍維持正確而保有 80%–90% 成功率，但若續訓更久或接 Online Fine-tuning，這種高梯度震盪存在發散風險。
4. **Cal-QL 的優勢與限制**：
   - 透過 $G_{\text{MC}}(s)$ 下界校準，Cal-QL 成功把 `Q_data` 鎖在 `[+0.07, +0.40]`、`td_loss` 比 CQL 低一個數量級、`actor/grad_norm` 穩在 `1.01`，是最健康且最適合接 Online Fine-tuning 的 Critic 狀態。
   - 但在純離線超過 35k 步後出現過擬合（`premature_release` 增至 9/20），若純離線使用應在 **30k 步（`checkpoint_30000`，當時 80%）**提早停止。

## 6. 後續改進建議

1. **結合 APL + Cal-QL（最推薦）**：在 APL 的來源權重（`demo=1.0, online=0.25`）上加入 Cal-QL 的 `jnp.maximum(q_pi, mc)` 下界校準，同時取得 APL 的學習速度／90% 表現與 Cal-QL 的正值穩定梯度。
2. **Lagrange 自動調整 $\alpha_{\text{cql}}$（`target_action_gap`）**：當 `q_gap` 達標（例如 `≥ 0.1`）時自動調降 $\alpha_{\text{cql}}$，避免後期無止境把 Q 往下壓。
3. **加入 Gradient Clipping**（如 `optax.clip_by_global_norm(1.0)`）：抑制單批 TD 尖峰造成的權重劇烈跳動。

## 7. 檔案位置與 W&B 紀錄

下列結果位於本機 `hil_serl_data/analysis/stage1_conservative_v1/`（被 Git 忽略）：

| 項目 | 位置 / 連結 |
| --- | --- |
| 四組對照圖 | `hil_serl_data/analysis/stage1_conservative_v1/comparison_4way.png` |
| 彙整數據 JSON | `hil_serl_data/analysis/stage1_conservative_v1/comparison_summary.json` |
| 各組 Checkpoints 與 JSONL | `hil_serl_data/analysis/stage1_conservative_v1/{TD,CQL,CALQL,APL}/seed_42/` |
| W&B — TD | https://forge.coreweave.com/wandb/hsun91chen-national-yang-ming-chiao-tung-university/hil-serl/runs/stage1-conservative-TD_20261226_102834 |
| W&B — CQL | https://forge.coreweave.com/wandb/hsun91chen-national-yang-ming-chiao-tung-university/hil-serl/runs/stage1-conservative-CQL_20261224_132525 |
| W&B — Cal-QL | https://forge.coreweave.com/wandb/hsun91chen-national-yang-ming-chiao-tung-university/hil-serl/runs/stage1-conservative-CALQL_20261226_104935 |
| W&B — APL | https://forge.coreweave.com/wandb/hsun91chen-national-yang-ming-chiao-tung-university/hil-serl/runs/stage1-conservative-APL_20261226_111906 |
