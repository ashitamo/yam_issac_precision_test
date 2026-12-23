# YAM peg-in-hole 實機移植

## 移植基準

使用 `fixed20_release_5mm_10hz_004/checkpoints/checkpoint_130000`。它在 Isaac Sim 的原版 YAM Cartesian 阻抗設定下，以 seed 42–51 自主插入與放手成功 10/10。起點為已夾住 peg、尖端約在孔口上方 20 mm，XY 在半徑 2 mm 內隨機偏移，模擬徑向間隙為 0.50 mm。實機尚未驗證。

## 要帶走的檔案

| 檔案 | 用途 |
| --- | --- |
| 完整專案工作目錄或包含目前本機變更的原始碼快照 | 基礎 Git commit 為 `a3164b8`。10 Hz、七維開爪與後續控制變更包含未提交檔案，單靠這個 commit 無法重建。 |
| `hil_serl_data/runs/fixed20_release_5mm_10hz_004/checkpoints/checkpoint_130000/` | 完整複製 Orbax 目錄及所有子檔。用相同 HIL-SERL 模型結構建立 agent 後載入。 |
| `outputs/hil-serl-upstream/` | HIL-SERL 上游基準 `c32939bccb65f3b8c43a9f9add3d322d4ab0264a`。如果本機上游有修改，一併複製。 |
| `hil_serl_data/demos/fixed20_release_5mm_10hz_003.pkl` | 10 個七維成功示範，供重訓或觀測比對。 |
| `hil_serl_data/analysis/release_impedance_original_20261207_211123/` | 10 回合模擬對照紀錄，供驗證動作與成功判定。 |

如果 agent 初始化會載入預訓練 ResNet，先把 `~/.serl/resnet10_params.pkl` 放到新電腦使用者的同一路徑。保存原機上的 JAX、jaxlib、Flax 和 Orbax 版本，方便在新機上重建能讀取 checkpoint 的環境。移植推論只需要 actor 和硬體介面。

## Policy 介面

| 項目 | 固定設定 |
| --- | --- |
| 模型 | HIL-SERL 單臂七維 hybrid SAC，預訓練 ResNet-10，只有腕部相機 |
| 動作選擇 | 手臂用 SAC 抽樣（`argmax=False`），夾爪用獨立 Q 網路的 argmax |
| 決策頻率 | 10 Hz，每 100 ms 一次。實機記錄觀測時間、送出指令的時間和週期抖動 |
| `state` | float32，shape `(1,20)`。依序是 6 個關節角 rad、6 個關節角速度 rad/s、TCP XYZ m、TCP 四元數 XYZW、夾爪開度 m |
| `wrist` | uint8 RGB，shape `(1,128,128,3)`。模擬原圖 1280×720，取中央正方形，再用雙線性縮成 128×128。保留 RGB 順序，並核對腕相機安裝方向、視野和 TCP 在畫面中的位置 |
| `action` | 7 維。前三維是基座 XYZ 平移，接下來三維是基座旋轉向量，第七維 −1 關爪、0 維持、+1 開爪 |

平移與旋轉各自把三軸輸入 clip 到 `[-1,1]`。對每組向量 \(u\)，方向沿 \(u\)，大小為 \(\max_i |u_i|\) 乘以該組滿幅。10 Hz 每步滿幅為 **1.25 mm 平移、0.02 rad 旋轉**，對應 **12.5 mm/s、0.2 rad/s**。零向量對應零增量。旋轉在基座座標左乘 \(R^*=\exp(\Delta r)R\)。比對時請用原始碼 `map_arm` 與 `compose_target`。

訓練基準為 seed 42、γ 0.97、batch size 16。這份 checkpoint 訓練時尚未加入後來的 −0.02 夾爪切換懲罰。

## 模擬手臂控制參考

本次採 `original` 阻抗設定，policy 為 10 Hz，模擬底層為 240 Hz。目標跨 policy 步保留，平移目標相對實際 TCP 每軸限在 ±10 mm，旋轉誤差向量長度限在 0.12 rad。阻抗用 TCP 誤差及速度求 wrench，經 \(J^\top\) 轉為關節扭矩，再加重力補償。

| TCP 軸 | 剛性 | 阻尼 | wrench 上限 |
| --- | ---: | ---: | ---: |
| X、Y | 450 N/m | 22 N·s/m | ±6 N／軸 |
| Z | 1300 N/m | 34 N·s/m | ±12 N |
| Rx、Ry | 14 N·m/rad | 0.75 N·m·s/rad | ±2 N·m／軸 |
| Rz | 10 N·m/rad | 0.6 N·m·s/rad | ±2 N·m |

模擬另設關節位置剛性 0、關節阻尼 0.8 N·m·s/rad、模擬關節馬達上限 10 N·m。上述數值用於重現模擬。若實機用 YAM joint-space 阻抗，需透過實機的 TCP 到關節目標介面接入，並依實機驅動器與機械限制驗證關節增益、扭矩與停止條件。Cartesian 增益和關節增益的單位及作用空間不同。

## 新電腦驗收順序

1. **離線載入權重。** 用一筆示範 observation 確認 state、影像和模型輸出 shape 正確。若兩機比較數值，固定 JAX 抽樣 seed。
2. **實機唯讀測試。** 核對六個關節順序、TCP 工具偏移、基座軸向、相機方向和實際開度單位。記錄模型會發出的七維指令，先驗證 XYZ 正負方向與旋轉。
3. **空中與閉爪測試。** 分別驗證手臂指令與夾爪行為，先用固定閉爪確認接近、對孔和插入。以實機控制器提供的速度、力矩限制和停止機制核對，每步記錄目標與實測 TCP。
4. **開爪驗證。** 模擬規則是開爪前 peg tip 的 XY 在孔口圓內，且深度至少 5 mm。放手後尖端仍在此範圍，peg 速度 ≤5 mm/s 持續 0.1 秒。提早開爪是失敗，回合時限 20 秒。實機先驗證 peg 與孔的位置量測，或以操作員標註結果；放手後的 peg 位置不再跟隨 TCP。

每回合至少保存起點、原始 action、送往控制器的目標、實際 TCP、夾爪開度、首次開爪時間、結果和人工介入紀錄。來源實作位於 `hil_yam_env.py`、`env_yam.py`、`env_task.py` 與 `train_hil_yam.py`。
