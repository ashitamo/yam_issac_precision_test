# YAM peg-in-hole 的 HIL-SERL 復現

## 快速開始 · 用已收好的真人示範訓練

在專案根目錄開兩個 PowerShell 視窗。先執行 learner，再執行 actor。以下使用你已收好的 `yam_human_jitter_001.pkl`、七維可開閉夾爪模式，以及訓練時的隨機預夾起點。

兩個視窗的 `$run` 和 `$port` 必須相同。每次開新訓練時，選一個尚未使用的 `$run`，例如把 `005` 改成 `006`。

### 視窗 1 · 啟動 learner

複製整個區塊。看到 `Filling up replay buffer` 後，保留這個視窗，再開 actor。

```powershell
conda activate env_yam21
$run = '.\hil_serl_data\runs\hil_human_training_005'
$port = 5688
$trainArgs = @(
    '--hil-repo', '.\outputs\hil-serl-upstream'
    '--learner', '--hil-learned-gripper', '--debug'
    '--hil-port', "$port"
    '--hil-batch-size', '16'
    '--demo_path', '.\hil_serl_data\demos\yam_human_jitter_001.pkl'
    '--checkpoint_path', "$run\checkpoints"
)
& .\outputs\hil_yam_runtime\Scripts\python.exe -u .\train_hil_yam.py @trainArgs
```

### 選用 RTX 3060 · 在 WSL2 啟動 learner

在專案根目錄的 PowerShell 執行。Ubuntu 內的 `yamlearner` 使用者需要先執行 `setup_hil_wsl.sh` 建立 GPU 環境。JAX 使用 CUDA 更新模型，上游相依的 TensorFlow 使用 CPU 版。選一個新 run，並在兩個終端使用相同的 run 路徑和連接埠。Learner 的 W&B 登入要在 WSL 裡做一次，可使用 `/home/yamlearner/hil-yam-gpu/bin/wandb login`。只要做本機測試時可加 `--debug`。

```powershell
$run = 'hil_serl_data/runs/hil_wsl_gpu_001'
$port = 5788
$gpuArgs = @(
    '--hil-repo', './outputs/hil-serl-upstream'
    '--hil-learned-gripper'
    '--hil-port', "$port", '--hil-batch-size', '16'
    '--demo_path', './hil_serl_data/demos/yam_human_jitter_001.pkl'
    '--checkpoint_path', "$run/checkpoints"
)
wsl -d Ubuntu -u yamlearner --cd "$((Get-Location).Path)" -- bash ./run_hil_wsl_learner.sh @gpuArgs
```

看到 `[HIL] JAX backend: gpu` 和 `Filling up replay buffer` 後，依下一節啟動 Windows actor，將 `$run` 和 `$port` 改成上面相同的值。Actor 的 IP 使用 `127.0.0.1`，會使用 `$port` 和下一個埠做權重同步。

若 GPU run 中斷，可選新的 run 和空閒連接埠，並在 learner 指令加上 `--hil-replay-from ./hil_serl_data/runs/hil_wsl_gpu_001/actor_buffer --hil-checkpoint-period 100`。Learner 會重新讀入已落盤的 online replay 和真人介入資料。能否接續模型權重取決於 `--checkpoint_path` 是否有模型 checkpoint。新 run 的 actor 使用新的 `actor_buffer` 路徑。

接續已有模型的目錄時，看到 `Press Enter to resume training` 按 Enter。WSL 啟動腳本預設停用 cuDNN 卷積演算法自動調校。若要重現這次恢復測試，使用 batch size 8、每 100 步存檔，先關閉 Isaac Sim 並從已保存的 replay 續跑。

### 視窗 2 · 開啟 Isaac Sim actor

```powershell
conda activate env_yam21
$run = '.\hil_serl_data\runs\hil_human_training_005'
$port = 5688
$trainArgs = @(
    '--hil-repo', '.\outputs\hil-serl-upstream'
    '--actor', '--hil-learned-gripper', '--hil-reset-jitter', '--debug'
    '--ip', '127.0.0.1'
    '--hil-port', "$port"
    '--hil-output', "$run\actor"
    '--checkpoint_path', "$run\actor_buffer"
)
& .\outputs\hil_yam_runtime\Scripts\python.exe -u .\train_hil_yam.py @trainArgs
```

點一下 Isaac Sim 視窗。預設從孔口的基座 +Y 側斜看，操作方向依機器人基座座標。移動輸入切換為 Human，放開按鍵、搖桿回中後，下一控制步自動交回 Policy。CV2 腕部畫面的 Controller 顯示該步的操控者。**YAM Training Controls** 裡有 **Reset episode** 和 **Pause / Resume**。

**YAM Wrist Monitor** 顯示腕部相機影像、最近一批的平均 Q 值與 loss、線上／示範 replay slot 數，以及這次 actor 的成功、失敗和手動重置回合數。兩個程序的 checkpoint 路徑應位於同一個 `$run` 下，讓 actor 讀得到 learner 的指標。若只想看 Isaac Sim 視窗，actor 可加 `--hil-no-wrist-monitor`。

Actor 預設以 1280×720 渲染腕部 RGB。可用 `--hil-wrist-resolution hd`（640×360）或 `--hil-wrist-resolution legacy`（256×144）降低解析度。原本的 `--hil-hd-wrist` 等同選擇 `hd`。CV2 預設顯示完整影像。Actor 可用 `--hil-wrist-crop 0.8`，示範收集可用 `--wrist-crop 0.8`，讓模型取中央方形畫面的 80%，並在 actor 的 CV2 顯示這個裁切範圍。真人收集可用 `--wrist-resolution 720p` 選擇相同渲染設定。模型輸入仍是中央裁切後的 128×128 RGB 與 20 維本體狀態，渲染解析度不同會影響縮圖後的像素。比較舊 checkpoint 時先沿用原本的渲染設定。畫面上的 `Live actor Q` 約每半秒更新一次，使用 actor 當前權重、動作前的觀測與實際執行的動作（含接管）。`Batch Q` 仍是 learner 從 replay 抽樣算出的平均值。

互動 actor 預設 `--hil-control-hz 15`，限制實際每秒控制步數。真人 Z 軸輸入倍率 `--hil-human-speed` 預設為 1。模擬以每秒 30 個 policy 步推進。

### 使用相同的真人與 policy 動作單位

六維固定夾爪 actor 預設採用較強的物理夾持：每指驅動力上限 12 N、剛性 12000 N/m、指尖靜／動摩擦係數 4／3。要重現舊版六維接觸行為，actor 加 `--no-hil-firm-grip`；收集器對應參數為 `--no-firm-grip`。可開爪的七維模式沿用原設定，若要測同一組夾持可加 `--hil-firm-grip`。

六維 action 的前三維控制平移，後三維控制旋轉。每組保留方向，以組內最大的分量絕對值決定速度比例。預設滿幅為 37.5 mm/s 和 0.6 rad/s。30 Hz 下，X 輸入 0.5 時每步移動 0.625 mm；X、Y 同時輸入 1 時，合成位移為 1.25 mm。Replay 保存實際採用的正規化 action。Learner、actor 和評估須使用同一組速度參數，收集器使用相同名稱去掉 `hil-` 前綴。

```powershell
'--hil-max-translation-mm-s', '37.5', '--hil-max-rotation-rad-s', '0.6'
```

這輪六維 learner 使用 `hil_serl_data/demos/demo_20261203_170607_speed_v2.pkl`，搭配新的 run、checkpoint 和 replay 目錄。轉換舊示範時，若原本的位移或轉角超過新速度可表示的範圍，程式會回報錯誤。

### 只評估手臂或測試放手落入

下面的 BC 診斷會用前八回合的放手前示範學習手臂指令，保留最後兩回合做離線驗證，再跑種子 42–51 的閉爪測試與只開爪對照。輸出目錄需使用新名稱。結果逐回合寫在 `results.jsonl`。閉爪測試以有效插入深度評分，七維自動成功另需開爪與穩定落底。

```powershell
& .\outputs\hil_yam_runtime\Scripts\python.exe -u .\evaluate_hil_bc.py .\hil_serl_data\demos\yam_human_orange_001_shared025.pkl .\hil_serl_data\analysis\bc_new_run
```

要替固定夾爪的六維 learner 準備舊示範，下面指令會在每回合的原始 XY 起點重播放手前的手臂動作，再保持閉爪最多 15 步。只有通過六維環境原生成功判定的回合才存進 `fixed_verified.pkl`。其他回合的最大有效深度保留在 `results.jsonl`。

```powershell
& .\outputs\hil_yam_runtime\Scripts\python.exe -u .\evaluate_hil_bc.py .\hil_serl_data\demos\yam_human_orange_001_shared025.pkl .\hil_serl_data\analysis\fixed_demo_check --verify-fixed-demos
```

在下方 checkpoint 評估指令加上 `--hil-eval-hold-gripper`，會全程下達閉爪指令，以 `inserted_25mm` 評估手臂。加上 `--hil-eval-near-start` 與 `--hil-reset-jitter` 可將起點降低 49.5 mm，工作區高度沿用原設定。另一組對照用 `--hil-eval-open-only`，將六維手臂指令設為零並持續開爪。這兩種夾爪對照各自使用新的輸出目錄。

### 評估指定 checkpoint

以下指令以固定種子 42–61 跑 20 次無真人接管的確定性評估，並在 `evaluation.jsonl` 記錄各回合的孔口、28 mm 插入、開爪和落底結果。重跑時換新的 `--hil-output`。

```powershell
conda activate env_yam21
$evalArgs = @(
    '--hil-repo', '.\outputs\hil-serl-upstream'
    '--actor', '--hil-learned-gripper', '--hil-reset-jitter', '--hil-headless', '--debug'
    '--hil-eval-checkpoint', '.\hil_serl_data\runs\hil_human_training_004\checkpoints\checkpoint_5000'
    '--eval_n_trajs', '20', '--seed', '42'
    '--hil-output', '.\hil_serl_data\analysis\hil_eval_5000_repeat'
)
& .\outputs\hil_yam_runtime\Scripts\python.exe -u .\train_hil_yam.py @evalArgs
```

七維模式直接執行 policy 的夾爪指令。真人接管仍可用 `5` 或 Xbox 的 `LB+A` 開爪。Replay 記錄實際執行的夾爪動作。

七維模式的自動成功要求依序完成夾持插入、開爪及穩定落底。送出開爪指令時，peg 須位於孔內、插入至少 25 mm，且 peg 中心相對 TCP 的位移與預夾基準相差至多 2 mm。這是夾持的幾何近似。提早開爪仍會立即執行；從高處落入孔中不會取得自動成功獎勵。`Mark success` 仍是人工標記。

| 常見狀況 | 處理方式 |
| --- | --- |
| `Address in use` | 兩個視窗改用同一個空閒的 `$port`，例如 `5788`，廣播會使用下一個埠 `5789`。 |
| 要重開 actor 並接回原本 learner | 關掉上一個 actor，再用相同指令開 actor。若紀錄已存在，會自動建立新 session 目錄，並從 learner 的最新 replay 序號接續傳送。 |
| Learner 顯示 `Filling up replay buffer` | 確認 actor 已啟動。Actor 在回合結束後傳送資料，達到門檻後 learner 才開始更新。 |

### 看 learner 訓練曲線

若使用 Weights & Biases，首次先登入 W&B，再從 **learner** 的 `$trainArgs` 移除 `--debug`，即可在專案 `hil-serl` 的頁面看 Q、loss 與回合統計。保留 `--debug` 時，腕部監看視窗仍顯示本機最新快照，訓練曲線不會上傳。Learner 每 10 個更新迭代記錄一組指標。

## 環境設定

訓練 actor 和示範收集預設啟用 TCP 工作區。以每回合預夾完成時的 TCP 姿態為中心，基座座標 X/Y 各 ±25 mm，Z 可下降 110 mm 或上升 15 mm。相對預夾姿態的旋轉向量各軸限制在 ±0.12 rad，每步旋轉上限為 0.06 rad。要重跑舊版動作設定，actor 加 `--no-hil-workspace`，收集程式加 `--no-workspace`。

啟動時會印出 JAX backend 和裝置。測試 GPU learner 時加 `--hil-require-gpu`，如果 JAX 只看到 CPU，程式會在訓練開始前退出。`--hil-device` 控制 Isaac Sim 的物理運算裝置。

第一階段使用固定中心孔位 `r08_c08` 與 0.50 mm 單側徑向間隙。Reset 將關節、夾爪及 peg 放回同一組已錄下的預夾姿態，短暫穩定接觸後就能操作。視窗預設從斜側方近看 peg 與孔口。Policy 維持閉夾，根據腕部 RGB 與本體狀態輸出 6 維 TCP 動作。固定夾爪成功要求 peg 在孔內插入至少 5 mm，持續約 0.067 秒。閉夾示範的指令深度維持 31.3 mm。

預設 `fast` 參考 `compat/isaaclab-2.1` 的 CPU 低迭代設定，使用 CPU 物理、GPU 渲染、16/4 迭代與 60 Hz servo。物理維持 240 Hz，policy 和影像維持 30 Hz。腕部 RGB 會裁切並縮成 128×128 的 policy 輸入。快速模式的閉夾穩定判定以 33 ms 的 peg 位置差估速，沿用 5 mm/s 門檻；開爪落底仍使用原判定。要對照較高的求解設定，收集指令可加 `--solver-profile reference --device cuda:0`，訓練 actor 可加 `--hil-solver-profile reference --hil-device cuda:0`。

## 收集示範

在 repo 根目錄執行。以下區塊用 scripted expert 自動收集一回合六維示範。

```powershell
conda activate env_yam21
python -u .\collect_hil_yam.py --episodes 1 --output .\hil_serl_data\demos\yam_scripted_smoke.pkl
```

真人收集可另外開一個 PowerShell，執行以下區塊。若輸出檔已存在，請換新檔名。

```powershell
conda activate env_yam21
python -u .\collect_hil_yam.py --human --reset-jitter --episodes 10 --output .\hil_serl_data\demos\yam_human_jitter_002.pkl
```

加 `--reset-jitter` 後，每次 reset 都會在半徑 2 mm 的圓內抽樣 XY 偏移，讓已夾住的 peg 和 TCP 一起移動。孔位、高度與預夾方向保持固定。預設關閉，也可指定 `--no-reset-jitter`。收集時可加 `--seed 42` 重現同一串偏移，每筆資料會存下 `infos.reset_xy_offset_m`。Actor 對應參數為 `--hil-reset-jitter` 和 `--no-hil-reset-jitter`。

先將 Isaac Sim 視窗切到前景。訓練時操作鍵盤、Xbox 或 PS2 自動接管，放開按鍵且搖桿回中時，下一控制步自動交回 policy。

| 動作 | 鍵盤 | Xbox |
| --- | --- | --- |
| 接管（真人收集、六維／七維 actor） | 直接按對應按鍵 | 直接操作搖桿、扳機或方向鍵 |
| 基座 X、Y | `8 / 2`、`4 / 6` | 左搖桿 |
| 基座 Z | `9 / 3` | RT/LT |
| 基座 roll、pitch | `7 / 1`、`/ *` | 右搖桿 |
| 基座 yaw | `- +` | 方向鍵左／右 |
| 真人示範開／閉爪 | `5 / 0` | A／B |

鍵盤可使用上排數字，或開啟 Num Lock 後使用數字鍵盤。上排 pitch 用 `T/Y`，yaw 用 `G/H`。單軸從 0.04 起步，持續按住約 0.8 秒增至滿幅，放開即停止，直接反向時先減速。

PS2 接收器 `2563:0575` 的左搖桿控制 X/Y，右搖桿控制 roll/pitch，HID 按鈕 5/7 升降，方向帽右/左控制 yaw，可開爪模式的按鈕 1/2 開／閉。搖桿中央有 15% 死區。啟動 actor 前插好手把，可在專案根目錄先測 30 秒：

```powershell
& .\outputs\hil_yam_runtime\Scripts\python.exe .\hil_ps2.py --seconds 30
```

真人示範每回合有 20 秒模擬時間。插到底後，開爪並等待 peg 穩定落底。每次成功會立即更新輸出檔，達到 `--episodes` 指定的成功回合數才關閉視窗。

真人示範使用最終落底判定。插入過程的最大徑向超界、底部穿透以及兩指位移差都留在 `infos`，方便分析碰邊後的修正。Scripted expert 和一般 policy 評估仍以歷史幾何門檻驗收。HIL 場景使用 PhysX 1:1 mimic constraint 連接兩個夾指。

啟動收集時加 `--impedance` 開啟 TCP 阻抗控制，加 `--no-impedance` 明確關閉。預設使用原本的差分 IK 位置控制。阻抗模式使用 240 Hz servo，動作更新有界的 TCP 平衡點。X/Y 剛性低於 Z，控制器限制每軸命令力與力矩，並保留重力補償和關節力矩上限。訓練 actor 使用 `--hil-impedance` 或 `--no-hil-impedance`。每筆資料在 `infos.arm_control` 記錄控制模式。

- **Reset episode** 隨時可以重置到預夾起點。成功或失敗後也用這個按鈕開始下一次。已存的成功回合會保留。
- **Pause / Resume** 暫停或繼續物理與回合計時。暫停時可以轉動視角，並使用 Reset episode。暫停中重置後仍需按 Resume 才開始計時。

真人示範包含第七維夾爪動作，供日後可開閉夾爪的 policy 使用。下方固定夾爪 learner 使用六維 scripted 示範。

## 首次安裝與六維訓練

已有 `outputs\hil_yam_runtime` 和 `outputs\hil-serl-upstream` 的使用者，可直接使用最上方的快速開始。以下是首次安裝及六維 scripted expert 的訓練指令。

如果本機已有 learner 正在使用 5588／5589，兩個新程序都可加 `--hil-port 5688`，讓請求和廣播分別使用 5688／5689。新 actor 使用全新的 `--hil-output` 目錄，以保留舊的 `actions.jsonl`。

真人示範使用 `--hil-learned-gripper` 啟動 learner 和 actor，讓第七維控制閉爪、保持或開爪。Actor 加 `--hil-reset-jitter` 可沿用隨機起點。位置控制示範使用預設位置控制，雙方省略 `--hil-impedance`。使用全新的 checkpoint 目錄。

使用官方上游 commit `c32939bccb65f3b8c43a9f9add3d322d4ab0264a`。準備相容的 Python 3.10 環境，安裝上游 `serl_launcher` 與其訓練依賴。Windows actor 同時需要本專案的 Isaac Lab 環境和 CPU JAX。可用獨立的 `venv --system-site-packages` 繼承已驗證的 Isaac Lab 安裝。上游程式使用 `jax.sharding.PositionalSharding`，JAX 採用上游的 0.4.35 版本。

```powershell
conda activate env_yam21
git clone https://github.com/rail-berkeley/hil-serl.git .\outputs\hil-serl-upstream
git -C .\outputs\hil-serl-upstream checkout c32939bccb65f3b8c43a9f9add3d322d4ab0264a
python -m venv --system-site-packages .\outputs\hil_yam_runtime
.\outputs\hil_yam_runtime\Scripts\python.exe -m pip install "numpy<2" "jax[cpu]==0.4.35" flax==0.10.2 optax==0.2.4 chex==0.1.88 distrax==0.1.5 tensorflow==2.18.1 tf-keras==2.18.0 gymnasium==0.29.1 absl-py natsort wandb einops imageio ml_collections "opencv-python<4.12" -e .\outputs\hil-serl-upstream\serl_launcher
```

要跑六維閉夾訓練時，先收好一回合 scripted expert，再在第一個視窗啟動 learner。

```powershell
.\outputs\hil_yam_runtime\Scripts\python.exe -u .\train_hil_yam.py --hil-repo .\outputs\hil-serl-upstream --learner --demo_path .\hil_serl_data\demos\yam_scripted_smoke.pkl --checkpoint_path .\hil_serl_data\runs\yam_run_001 --debug
```

看到 `Filling up replay buffer` 後，在第二個視窗啟動 actor。

```powershell
.\outputs\hil_yam_runtime\Scripts\python.exe -u .\train_hil_yam.py --hil-repo .\outputs\hil-serl-upstream --actor --ip 127.0.0.1 --checkpoint_path .\hil_serl_data\runs\yam_actor_buffer_001 --hil-output .\hil_serl_data\runs\yam_actor_001 --debug
```

上游固定夾爪 SAC 與 learner 更新流程由官方程式執行。每步的裝置來源和實際動作寫入 actor 的 `actions.jsonl`，真人接管步也會送進上游 demo replay。保留 timeout 的 bootstrap mask 和終止當步的影像。使用 `--hil-no-intervention` 可跑同一設定的無人介入對照。使用新的 `--hil-output` 目錄可保留前一次 actor 記錄。

## 驗證

在 CPU PhysX 同一條 0.65 mm 偏心測試路徑上，位置模式與阻抗模式各測一回合，兩者都在放手後成功落底。兩指在開爪測試中的最大關節位移差低於 0.002 mm。接觸報告未取得可用的 peg–孔件衝量，尚無峰值接觸力比較。

快速設定直接預夾後連續通過兩回合 scripted expert，共 258 筆 transition。Isaac Sim 啟動後，兩次 reset 分別耗時 0.32 秒及 0.13 秒。

Windows 上的 Isaac Sim 4.5 通過一回合閉夾插入，輸出 156 筆 transition。最大徑向幾何超界約 0.0225 mm，低於 0.05 mm 門檻。以這批示範驗證腕部影像與本體狀態的 transition 對齊，並使用上游預訓練 ResNet-10 完成一次 CPU SAC 更新。Xbox 與鍵盤的控制權切換已有單元測試，實體裝置與長時間 online 訓練仍待驗證。
