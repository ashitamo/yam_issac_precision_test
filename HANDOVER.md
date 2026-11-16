# YAM Pick-and-Insert 交接

**目前暫不啟動重訓；先確認[完整 setup（精簡版）](docs/EXPERIMENT_SETUP_CURRENT.md)。**

更新：2026-11-13。目標機：Ubuntu22.04、RTX4090×2。
**最新授權：並行架設官方 Git ACT／DP 訓練及開始收資料。0.50 mm 收錄已啟動，container 中斷後續收；模型僅短訓練驗證，未完成正式 100 epochs。**
日常指令保留在 [README](README.md)；本文件說明版本、設計、資料與風險。

## 2026-11-16 全量回播／重收完成（最新）

- 目前指定CPU16批次情境，四公差各289/289、共1156/1156通過任務回播。原資料保留874筆，只替換282個失敗位置；原HDF5／標籤及失敗歷史皆保留。
- 最新已驗證來源索引：`outputs/replay_repair_20261116_001/coverage_manifest.json`；新RGB-D資料在`data/replay_repair_20261116_001/`。這是明確混合來源索引，舊單來源loader的檢查不會自動繞過。
- 低公差放開後孔壁邊界問題，新增明確`centered_insert_v1`expert修正：有界插入置中、開爪前保留中心餘裕、31.8mm指令深度；成功條件／物理／PD不改。所有需要修正的位置均已再收及fresh replay通過。
- 4個工作程序、回播128／重收64上限，實際最高448環境同時工作。campaign約59分鐘；147項測試通過，全部worker已退出。
- learned-policy rollout尚未重新訓練／評估，不能把本輪資料回播成功當成模型成功。詳見[報告](docs/REPLAY_REPAIR_CAMPAIGN_V1.md)。

## 2026-11-16 優先接手狀態

- 既有四公差資料均289/289 accepted；舊ACT／DP 0.50 mm百epoch訓練已完成。下方11/13文字為歷史。
- `0201932`為本輪前的內容commit，`8b0a6b6`為validation時間預算commit。
- 新增`configs/{act,dp}_pose_v4_fast.json`：batch64／TF32、validation≤5%預算、CPU16單中央點rollout。模型仍官方Git checkout，未改成自製policy。
- CPU16四公差中央expert與0.10／0.50邊角小測成功。中央舊TCP回播成功，0.50邊角TCP／native joint回播仍失敗。未要求重收資料，未放寬正式來源hash驗證。
- 單點learned rollout仍未插入成功；追加單點擬合也未解決，禁止將低loss、expert成功或診斷截斷當模型成功。
- 全資料的新百epoch訓練尚未重啟；這輪只有明確標示的temp短訓練、診斷及單點queue驗證，未跑289點。
- 詳見[完整實測](docs/OPTIMIZATION_V2.md)，精簡報告在`outputs/reports/optimization_v2_20261116.json`。

## Absolute TCP V2（目前優先資訊）

- 正式精密驗收使用 `validate_absolute_tcp.py`：收錄程序退出→全新程序TCP回播。這是完整process reset；同程序0.10mm仍有失敗，另外保留診斷，不宣稱已修成完全重現。
- 四公差各原始4/4、fresh TCP回播4/4，這批位置／姿態差皆0；原始16筆V2資料與核心來源指紋已稽核。CPU80測試通過。
- 主要入口 `CartesianYamEnv` 接受 BASE xyz／XYZW quaternion／總開口共8維；V1 delta 僅由 `DeltaCartesianYamEnv` 明確解讀。
- 預設整批 reset 呼叫官方 `SimulationContext.reset(soft=False)`，再恢復資產（包括floating articulation的root pose／velocity）、控制器、任務與相機狀態；局部 reset 需明確選 `state`。
- 新收錄為 V2 HDF5，包含 accepted／requested TCP、實際 servo 原生8關節 targets、FF與drive limits；回播拒絕來源 fingerprint 不一致。
- 共同設定改為 TGS192/4、插入5mm/s、開口10mm/s漸進卸載。Arm PD400/40、重力補償、10Nm總預算、每指1.5N及50µm接觸門檻保留。
- 物理480Hz、servo240Hz；scene與peg啟用CCD，處理放開後落底的短暫離散碰撞穿透。
- Peg關閉sleep／stabilization；插入→開爪使用既有50µm接觸預算與≥30mm深度，最終成功門檻不變。
- [新版驗證報告](docs/ABSOLUTE_TCP_V2_VALIDATION.md)、[動作契約](docs/CARTESIAN_ACTION_CONTRACT.md)、[資料格式](docs/DATASET_SCHEMA_V2.md)。共用 loader 與官方 Git ACT／DP 訓練入口已完成；正式訓練與289點 learned-policy 驗證仍待後續。

## 分割與loader（2026-11-13新增，優先於下方歷史狀態）

- `splits/checkerboard_v1/manifest.json`：Train145／Val144，中央Train；development各16，全網格final289；四公差共用。
- `dataset_v2.AbsoluteTcpDataset`：按grid分割、V2／clock／control完整性檢查；ACT／DP共用可配置windows與padding masks，僅RGB／q6／開口進policy。
- `Normalizer`僅由Train有效frames擬合，供Val沿用；預設要求全位置覆蓋，小批須明確allow_partial。
- 支援worker episodes與campaign cases，明確解析published引用；不掃入重試、pending或原始失敗作示範。
- 舊 frozen 小批4個位置皆Train；新 0.50mm campaign 已包含 Train／Val，恢復當下20/20成功（10／10）。即時狀態見 campaign/status.json。
- 使用方式與位置圖見[分割／loader說明](docs/SPLITS_AND_LOADER_V1.md)。原HDF5／manifest仍保留unassigned，以外部v1清單讀取分割。

## 舊 delta 版 Ubuntu 接手驗證（歷史保留）

已按本次使用者授權執行小批驗證，**未恢復舊 campaign 或啟動全網格**。
Ubuntu 550／4090×2 已完成啟動、reset、Jacobian、相機與雙程序小批；
1.00／0.50 mm 四環境原始回合與回播通過，0.25 mm 原始回合與全新程序回播通過。
0.10 mm 四環境僅 3/4 原始成功，遠角插入逾時，尚不可正式擴收。

基線改為 TGS 64/4（velocity 上限 4）、10 mm/s 插入；arm PD 仍 400/40，
力矩、夾爪力量、質量、摩擦與 0.050 mm 幾何門檻不變。
落底穩定使用 50 ms 位置 envelope rate，原生速度保留；同程序 reset 回播仍有暖狀態敏感性。

詳細證據、未採用候選與限制見 [Ubuntu 驗證報告](docs/UBUNTU_LAB21_VALIDATION.md)；
本機以 `./tools/python_lab21.sh` 執行，見 [runtime 說明](docs/UBUNTU_LAB21_RUNTIME.md)。
下方 Windows 與 main 記錄保留為歷史，不代表新版設定已全面認證。


## 0. Isaac Lab 2.1 相容分支（本分支優先資訊）

- Branch：`compat/isaaclab-2.1`；main 原版起點 `d23468318ef8c2f5cd17e460b666eb45be0c1a96` 未修改。
- 目標：Ubuntu 22.04.5、550.144.03、RTX 4090；**不保證這個 driver 組合已驗證**，不更動驅動。
- 固定版本：Python 3.10、Isaac Sim 4.5.0、Isaac Lab **v2.1.0**，官方 tag commit
  `21f7136325136ca3f6ca4e0a8125edffe5c24f7e`；Torch 2.5.1/cu121。
- 安裝指令見 README。不要在現有 Python 3.12 環境覆蓋安裝，不用容器繞過 host driver 限制。
- 本機已另建 Windows `env_yam21`；62 個 CPU 測試通過，另完成下述原生測試。Ubuntu 仍未實測。
- 後文原有 104 回合資料、效能數字、0.10 mm 接觸驗證均是 **main 歷史證據**，未移植認證。
- 舊版資料不覆寫；本次已授權的新 V2 campaign 可經來源與完整性核對後 --resume，保留 partial／失敗檔。

### 實作差異與 review 重點

1. `env_yam.create_simulation` 集中建構舊版 `SimulationCfg(physx=PhysxCfg(...))`，
   並拒絕錯誤 Sim/Lab runtime；不再依賴 isaaclab_physx。
2. Articulation / RigidObject 使用 v2.1 原生 Torch tensor 與不帶 `_index` 的寫入 API。
3. 對外 observation、SciPy、action target、HDF5 繼續 XYZW；只有原生物理、
   spawn（含指尖接觸面）、CameraCfg 與 DifferentialIK 邊界轉 WXYZ。
   身體 pose 來自原生 FK，不新增另一套 runtime URDF FK。
4. Jacobian 使用 `root_physx_view.get_jacobians()`，檢查 fixed/floating 欄位，
   從 COM 平移到 TCP，再轉 BASE；以原生 FK 有限差分測試作為上機門檻。
5. `prepare_legacy_rigid_hierarchy` 在所有環境複製完成後，將巢狀 rigid bodies 的世界位姿
   bake 成 reset Xform stack，保留 joint/body 路徑、幾何局部座標與來源 USD。
   世界固定關節的空 body0 在 4.5 會套用 parent Xform，必須避免 env origin 套兩次；
   reset 測試已檢查 base 與 env origin 的誤差。相容版目前關閉 PhysX replication，
   保留同程序多環境但使用獨立 USD clones，尚未認證大量環境效能。
   同時把來源 `newton:selfCollisionEnabled=False` 明確映射到 PhysX articulation 屬性，
   否則 4.5 預設的 self-collision 會阻擋手指並破壞追蹤。
6. 重力補償使用 `get_gravity_compensation_forces()` 並檢查 0／6 個 root 欄位。
   保留 10 Nm 總力矩預算、夾爪 actuator、質量與摩擦設定；未宣稱動態等效。
6. 這次實驗未用到的 Sim 6 cuMotion／experimental RMPflow 類別從本分支移除，
   不提供同名假相容函式；CartesianYamEnv 繼續使用 Lab 原生 DLS IK。
7. 舊版無法沿用新版兩個求解器開關。分支明確設定
   `TGS_EXTERNAL_FORCES_EVERY_ITERATION=False`、`SOLVE_ARTICULATION_CONTACT_LAST=False`。
   若將不支援的選項設 True，建構時報錯，不靜默略過。所有公差需重新驗證。
8. profiler 改量 `engine.step_inclusive`，不再聲稱可分開量 simulate/fetch_results。
   相機保持每環境 RGB-D、30 Hz 記錄契約；需在 4.5 實測畫面與 row mapping。
9. GUI 不加 `--headless` 即可；2.1 不使用 `--viz kit`。

### 本機實測結果（2026-11-12，Windows 11／RTX 3060／driver 610.88）

原 Sim 6 conda 未修改；獨立安裝位於 `C:/Users/hsun91/.conda/envs/env_yam21`。
Lab source 為 `C:/Users/hsun91/Desktop/IsaacLab-2.1` 的 v2.1.0 tag。
安裝時修正 release tag 與 distribution version 不同的檢查，Pillow 改為 Lab 要求的 11.0.0。

| 測試 | 結果／證據 |
| --- | --- |
| Python 3.10、pip check、CPU 契約 | 62 tests 通過、相依無衝突 |
| 兩環境 reset／物理步進 | `outputs/lab21_windows_reset_004/result.json` 通過；base origin 最大誤差約 1.7 µm，其他 row 未被部分 reset 改動 |
| 原生 TCP Jacobian＋DLS 控制 | `outputs/lab21_windows_cartesian_002/cartesian_result.json` 通過；FK 有限差分差異位置約 0.000060 m/rad，角速度約 0.000211；動態 TCP 位置誤差約 0.0027 mm |
| Warp cu11 重驗 | 改裝 1.8.1+cu11 後，`outputs/lab21_windows_cartesian_cu11_001/cartesian_result.json` 的 Jacobian 與 DLS 測試仍通過，TCP 誤差約 0.0027 mm |
| 環境入口／相機 | Warp cu11 下 headless 120 步完成；另修正 OSQP 載入順序後，GUI 也完成 120 步，`outputs/lab21_gui_fixed_001/rgb.png`，RGB 360×640×3、depth 360×640 |
| 無碰撞診斷 | `outputs/lab21_windows_no_contacts_001` 僅供隔離原因，不可當正式任務成功 |
| 原始速度門檻測試 | `outputs/lab21_windows_full_task_001`／`data/lab21_windows_smoke_002`，close timeout；原生 finger 速度中位數約 1.60 mm/s，但位置差分僅約 0.015 mm/s |
| 修改穩定判斷後的收錄 | `data/lab21_windows_smoke_003`，完成夾取、搬運、插入與開爪落底；HDF5 結構與影像／時間戳稽核通過 |
| 上述回合正式驗收 | **失敗**：`terminal_reason=contact_violation`，最大徑向幾何超界約 0.231 mm > 0.050 mm；沒有調寬門檻或重標成功 |
| Action 回播 | 同一資料夾 summary：成功落底、`replay_passed=true`，TCP 與原紀錄最大差異約 0.251 mm；不能因此改寫原始回合的失敗標籤 |
| 批次／GPU／Linux | 尚未驗證 289 點、雙卡、Ubuntu 550 或多相機原生 row mapping |

`smoke_003/episodes/episode_000000.hdf5` 為 **389 actions／390 observations**，
RGB 為 360×640、含 depth 與 diagnostics；這是診斷用失敗回合，不是已驗收訓練資料。
同層 `episode_000000/rgb_initial.png`、`rgb_middle.png`、`rgb_terminal.png` 可預覽。
`smoke_001` 在 Vulkan 啟動崩潰，沒有 episode；`smoke_002` 保留完成的失敗回合，
已用 STOP_REQUESTED 中止無意義的失敗回播。不要把這些資料混入 main 的 campaign。
這些產物按 .gitignore 留在本機，沒有隨 branch 上傳。

關爪穩定判斷現在使用 **50 ms 位置 envelope 的位移／時間**，再要求穩定滿原定時間。
仍用 1 mm/s 門檻，但這是 settling rate，不等於單一 tick 的瞬時 solver 速度；
保留 aperture、載入力、姿態、lift／slip 及 0.05 mm 接觸門檻。raw velocity 仍完整記錄。
這是 expert 相容性行為變更，不應宣稱物理模型與 main 完全等效。

Windows 執行有相機的指令需加 `--kit_args="--/app/vulkan=false"`；
D3D12 可取得正常影像，原 Vulkan 路徑在 renderer 初始化 native crash。
首次 shader 編譯曾約兩分鐘；不是卡在 expert 等待。
GUI 另曾在 `wheeled_robots -> osqp -> qdldl` 原生匯入時 access violation。
OSQP 單獨匯入正常；在 Kit 前預載後，診斷與正常入口兩次 GUI 啟動均通過。
`run_environment.py` 僅在 Windows 預載 OSQP，沒有改動第三方二進位或停用擴充。
同時在 env_yam21 安裝 requests 2.34.2，解決 asset.browser 缺少依賴。
GUI 的 HDF5 版本警告仍待隔離，不應把此次 viewer 驗證當成 GUI 資料錄製驗證。
還有 **Kit shutdown 不退出** 的未解問題：報告／HDF5 關閉完成後，測試程序曾停在 native 關閉流程，
本次確認各程序屬於測試後才手動停止。已嘗試 stop physics／clear callbacks，但不能宣稱已解決。
因此尚不可承諾 supervisor 可無人值守跑完整 campaign。

### Warp 與 Ubuntu 550 驅動注意事項

舊 Lab 的 warp-lang 沒有上限；2026 的預設安裝拉到 1.19.0／CUDA 13.4，
這不適合直接帶到 550。完整 RGB-D smoke_003 是在該 Windows 套件版本下執行；
之後本機已改為官方 **Warp 1.8.1+cu11**，確認初始化與 CUDA array 配置成功、pip check 通過。
Ubuntu x86_64 對應 wheel 已固定在 README；不能直接複製 Windows wheel。
不要修改 Isaac Sim 隨附的 extension 二進位檔，也不要關閉 driver compatibility check。

官方依據：[Warp 1.19 README 的 driver 要求](https://github.com/NVIDIA/warp/blob/v1.19.0/README.md)、
[Warp 1.8.1 release／CUDA 11 wheel](https://github.com/NVIDIA/warp/releases/tag/v1.8.1)。
Ubuntu 550 上的實際 Warp／Kit／PhysX 啟動仍是待驗 gate。

### Ubuntu 上必須依序通過的 gate

從專案根目錄、啟用 env_yam21 執行；報告與資料一律新目錄。

```bash
python -m pip check
python -B -m unittest discover -s unit_test -p 'unittest_*.py' -q
python -B test_assets.py
python -u test_parallel_environments.py --headless --device cuda:0 --num_envs 2 --steps 24 --output_dir outputs/lab21_reset_001
python -u run_environment.py --device cuda:0 --max_steps 120 --camera_snapshot outputs/lab21_camera_001.png
python -u test_cartesian_adapter.py --headless --device cuda:0 --expert --output_dir outputs/lab21_cartesian_001
python -u record_expert_data.py --headless --device cuda:0 --num_envs 1 --grid_ids r08_c08 --clearance_mm 0.5 --data_dir data/lab21_smoke_001 --replay
```

確認 reports 成功、Jacobian probe 通過、相機非黑圖且時間戳遞增、實際落底／開爪及回播成立；
再測四環境與 0.10 mm 少量點（`test_precision_subset.py`），最後才跑正式全網格。
兩張 GPU 仍非自動分片；GPU 1 要獨立程序、獨立 data_dir。
若 import、資產 reference、shader、driver 或 native probe 失敗，停在該 gate 留下 log；
不能把 CPU tests 通過當成完整移植成功。

參考：[官方 v2.1.0 安裝](https://isaac-sim.github.io/IsaacLab/v2.1.0/source/setup/installation/pip_installation.html)；
[官方 v2.1.0 原始碼](https://github.com/isaac-sim/IsaacLab/tree/v2.1.0)。

## 1. 專案現況與範圍（main 歷史基線）

YAM 從桌上實際夾取白色 peg，lift、transfer、align、insert、release，
以原生物理狀態判斷落底，不把 peg 固定在末端。
工件為 assets/workpiece.stl，黑色靜態通孔碰撞；腕部理想 D405 產生 RGB-D。

已完成 scripted expert、共享環境、Cartesian adapter、並行 RGB-D／HDF5、
四種公差全網格排程、來源檢查與進度保存。55 個 CPU 單元測試曾通過。
未完成正式 Train/Validation/Evaluation manifests、ACT／DP loader／training、
雙卡全網格分片、跨系統續收移植與 Ubuntu 原生驗證。不要把工程測試標為 B 全完成。

## 2. 原機版本：先固定，不要同時升級

下列是 Windows 原機實際查得的 Python distribution 版本，不是 Linux lockfile，
也不保證同名同版 Linux wheel 都可直接下載：

| 元件 | 原機版本 |
| --- | --- |
| Python | 3.12 系列 |
| isaacsim | 6.0.1.0 |
| isaaclab | 6.1.14，editable source 安裝 |
| isaaclab_physx | 1.1.3 |
| torch | 2.10.0+cu128 |
| warp-lang | 1.13.0 |
| numpy／scipy | 2.3.1／1.17.0 |
| h5py／trimesh | 3.16.0／4.11.1 |

原 Isaac Lab checkout commit：

```text
c2e46a0139fc81b016d2eb8bf1d8d6b4c5a1587d
```

原機安裝位置是舊工作區 IsaacLab_isaac6/source/isaaclab，**不是本專案內
附帶了一套 Isaac Lab**。本地 git status 的已見修改在舊 scripts/yam 測試／腳本，
不要把整個 dirty checkout 當成乾淨 release。接手者應核對 core library diff。
以 commit 與實際 API 為準，不要猜目前 package 版本等於官網同名 release tag。

此節僅記錄 main 的原機版本；本分支 Ubuntu 安裝請依第 0 節與 README，不安裝 Sim 6。

## 3. 要搬哪些資料

必要：根目錄程式、assets/、unit_test/、README、HANDOVER、docs/。
驗證／資料追溯：data/、validation/、archive/ 與相關 outputs/，可另存資料碟，
但不要只搬 HDF5 而丟掉 campaign／manifest／metadata／log。
不必搬 __pycache__、Windows conda 環境或舊工作區其他 YAM 示範程式。
本專案資產路徑依 Path(__file__) 定位；Linux 檔名大小寫須一致，
USD 的外部 reference 是否完整，仍需新機資產測試確認。

相容分支已修改程式 API；不修改舊 checkpoint 或搬動已收資料。

## 4. 建議接手驗證順序

所有命令從專案根目錄，以已配置好的 Isaac Lab Python 執行。輸出用新目錄。

```bash
python -B -m unittest discover -s unit_test -p 'unittest_*.py' -q
python -u run_environment.py --headless --device cuda:0 --max_steps 24 \
  --output_dir outputs/ubuntu_smoke_001 --camera_snapshot outputs/ubuntu_smoke_001/rgb.png
python -u test_cartesian_adapter.py --headless --device cuda:0 --expert \
  --output_dir outputs/ubuntu_cartesian_001
python -u record_expert_data.py --headless --device cuda:0 --num_envs 4 \
  --grid_ids r08_c08 r00_c00 r00_c16 r16_c16 --clearance_mm 0.5 \
  --servo_hz 240 --solver_profile baseline --compression gzip \
  --data_dir data/ubuntu_baseline_001 --replay
```

然後用新的 data_dir 分別驗證 1.00／0.25／0.10 mm，不直接在新機重跑 1,156 回合。
看 stdout 是否正常退出、collection_summary.passed、每回合 manifest、PNG、
HDF5 時序與 replay gate。GUI 需桌面環境；SSH headless 不等於遠端 GUI 可直接打開。
先比較 4／8 環境再擴大，不假設 4090 比 3060 的速度等比例提高。

## 5. 雙 RTX 4090 的使用界限

目前固定孔位 collector 可選 --device cuda:0／cuda:1；AppLauncher 目前 source
會把 physics_gpu 與 active_gpu 指向該 device。仍應用 nvidia-smi 查證新機實際
physics／RTX 顯存配置，不假設 CUDA_VISIBLE_DEVICES 重新編號後的渲染選卡一定相同。
兩張卡不自動合併顯存；目前沒有 DDP 訓練或單一 collector 的多 GPU 分片。

兩終端、各一張卡的**待驗證小批配置**如下，位置與輸出目錄不同：

```bash
# 終端 A
python -u record_expert_data.py --headless --device cuda:0 --num_envs 2 \
  --grid_ids r08_c08 r00_c00 --compression gzip --data_dir data/gpu0_smoke_001 --replay
# 終端 B（先單獨測 GPU 1，確認後再同時跑）
python -u record_expert_data.py --headless --device cuda:1 --num_envs 2 \
  --grid_ids r00_c16 r16_c16 --compression gzip --data_dir data/gpu1_smoke_001 --replay
```

本機尚未驗證這兩程序在 Ubuntu 同時運作；需檢查 RTX 是否搶卡、RAM、CPU 與
NVMe 吞吐。不要宣稱此配置已完成雙卡全網格收集。
--all_grid supervisor 會硬編碼子程序 --device cuda:0，且不接受 --device；
不能直接把上面的 GPU 1 用法套到它。兩個 --all_grid 即使不同資料夾也會重複
整份網格，不是分片；同資料夾則有 lock／資料競爭風險，不要這樣啟動。
未實作自動跨機／跨 GPU 排程，之後需以不重疊 case ID 的 manifests 分片。

## 6. 程式閱讀順序

| 檔案 | 責任 |
| --- | --- |
| env_config.py | 物理、相機、網格、expert 與候選 solver 設定 |
| robot_yam.py | 本地 YAM 資產、碰撞、actuator／gravity FF、原生 TCP Jacobian |
| env_yam.py | ParallelYamScene → joint env → Cartesian adapter |
| env_expert.py | 單列 phase controller 與多列 expert；只讀共享 observation 的新路徑 |
| env_task.py | 成功／落底與共用幾何診斷 |
| env_dataset.py | 批次相機列對應、時間同步、分塊 HDF5 與 episode 驗證 |
| env_workspace_grid.py | 17×17 grid 與既有離線 FK／IK 篩查 |
| record_expert_data.py | 固定孔位 worker、audit／可選 replay，以及 --all_grid supervisor |
| env_profiling.py | 可選整體 step 計時，不改已安裝 Isaac Lab，不提供分開的 simulate／fetch 計時 |

run_environment 使用同一套場景，但是 joint-space viewer；不錄製 HDF5。
collector 使用 Cartesian adapter；不要把兩種 action 混用。
原生 runtime IK 是 Isaac Lab DifferentialIKController，expert／離線網格還有
舊 SciPy FK／IK，並非整套 expert 全 GPU 向量化。FrameView／Jacobian layouts
有目前版本特有之處，升級前需重跑 native probe。
test_*.py 為手動模擬驗證；unit_test/unittest_*.py 為 CPU 測試，無需逐支啟動。
舊 test_environment_A.py 含 Windows 特定程序檢查，不是 Ubuntu 主收集入口。

## 7. 控制、座標與物理契約

- SI：m、rad、s；pose quaternion XYZW，action 不是 Euler。
- 主要 Cartesian action：`[x,y,z,qx,qy,qz,qw,opening]`，BASE 絕對 pose＋總開口。
  accepted pose 直接作為 setpoint，與 measured state 分開。舊 V1 delta adapter 保留供歷史回播。
- policy／相機 30 Hz；物理 480 Hz；servo 240／120／60 Hz，預設 240。
  drive 每物理步作用，重力 FF／joint target 按 servo 更新並保持。
- V2 拒絕非有限值、非單位 quaternion、位置各軸超過±2m或開口越界；
  位置範圍是單位／輸入檢查，並非可達性保證。20mm／0.2rad增量限制只適用V1。
- TCP 在 gripper local [0,0,0.14472] m，姿態沿用 gripper，不是單指尖。
- arm 10 Nm／3 rad/s、Kp 400／Kd 40。PD 額度預留 gravity FF，不能簡單
  把額外重力 effort 加到已滿的 10 Nm drive 上。
- finger 每指 1.5 N／0.02 m/s、Kp 1000／Kd 17；開口是兩指總內側距離，
  joint7/8 為負值張開，不能把總開口直接當單指 command。
- baseline solver 64/16；low_iter_candidate 為 16/4，只允許 0.50 mm。
  正式跨-clearance 比較需固定共同驗證的數值設定，不混用 profile 當唯一變因。
- CPU backend 曾 lift 停滯，不推薦為加速方案。剛體／摩擦與感測模型不是實機標定。

環境目前以平移分隔、BASE 軸向一致，不是任意旋轉 base 都已驗證。
不自動 reset；先存 terminal snapshot，再明確 reset。終止於 servo tick 中途
時，影像與 measurement timestamp 必須是實際終止子步，不可標成之後的狀態。
成功包含 lift 歷史、開爪、孔內、深度至少 30 mm、接近桌面落底、速度與穩定時間；
歷史最大徑向／底部幾何診斷門檻為 0.050 mm，不等於 PhysX contact_offset
（20 µm）。不要為了 throughput 放寬成功標準。

## 8. Dataset 與全網格排程

公差指單側 radial clearance：(hole diameter - peg diameter)/2。
nominal hole 10 mm，四種 peg diameter 為 8／9／9.5／9.8 mm，長 50 mm、25 g。
STL 孔為多邊形，內切半徑約 4.992667 mm，effective clearance 略小於 nominal。
17×17、200×200mm、間距12.5mm；中心r08_c08。原geometry manifest仍為candidate標籤，正式角色以`splits/checkerboard_v1`為準。

HDF5 有 T actions／T+1 observations；RGB uint8、axial depth float32 m、
depth_valid mask。policy 白名單是 RGB、q6、總開口；privileged 真值僅給 expert，
不是因為被存檔就可當 policy input。相機為理想 pinhole D405，沒有 stereo／噪聲模型。
目前主要raw schema為`yam_absolute_tcp_rgbd_v2`，共用reader為`dataset_v2.py`；舊pilot_v1資料仍保持原格式，不當成V2輸入。

固定孔位 worker 使用 barrier reset；--all_grid 才分批新建場景換孔位，避免在
運行中移動靜態 collider。四種公差交錯、各 289 案，共 1,156 案。
全網格固定 baseline、240 Hz servo、gzip、每點一回合、不額外 replay。
完整 task failure 照樣歸檔，不反覆重跑到成功；只有未完成的基礎設施錯誤會重試。
連續三次沒有新完成回合會停；來源／資產改動、低空間或 stop marker 也會停。
磁碟保留 20 GB，啟動下一批另要求最壞情況 RGB-D 空間；不會刪舊資料騰空間。

worker manifest用episodes；campaign各dataset manifest用cases，含pending／success／task_failure。
新loader明確分流兩種格式，按campaign公開reference找worker檔案，不把cases當episodes或掃入重試資料夾。
保留所有失敗、partial、log，但不要當成成功 demonstration。
--replay 通過門檻為任務成功與最大 TCP 差 ≤3 mm，並非 bitwise deterministic，
也不能把全軌跡最大 TCP 差直接當最終插入誤差。

## 9. 已有資料、停止狀態與續收

2026-11-12 最後核對：

| 公差 mm | campaign 登記完成 | 已登記失敗 |
| --- | ---: | ---: |
| 1.00 | 28 | 0 |
| 0.50 | 28 | 0 |
| 0.25 | 24 | 0 |
| 0.10 | 24 | 0 |

路徑：data/full_grid_4clearance_20261112_01/。合計 104／1,156。
重開機中斷於 c0p25_batch_006，位置 r01_c07～r01_c10；該批另有 2 份完整
HDF5 與 2 份 partial，尚未核對入 canonical manifest，不把它們加進已完成數。
使用者已要求先不收，目前沒有重新啟動。status 的 running／PID／ETA 為舊值。

不要在新機直接 --resume 舊目錄：

1. campaign command 含 Windows 絕對路徑，資產指紋含 mtime，且有舊 RUNNING.lock。
2. 現有程式未實作跨平台 checkpoint 轉換，不可刪掉來源檢查來硬續。
3. 先備份並審核 104 案及中斷批次的 complete／成功／時間／metadata。
4. 對 complete 但尚未登記的案做對帳；partial 只保留，不補名為成功。
5. 由 canonical case IDs 建立 missing-case 清單，在 Ubuntu 新 campaign 收缺項，
   另記平台／driver／runtime provenance；目前「只跑此缺項清單」入口尚需實作。
6. 同機同路徑 resume 也要先確認舊 supervisor／worker 全退出，核對／備份 stale lock。

不要只根據檔案數、過期 running 標記或 manifest 的布林值宣稱整份資料已驗收。
目前所有 split=unassigned，還不能宣稱完成訓練集或把 candidate-seen 當已訓練位置。

## 10. 長時間執行與優先待辦

Ubuntu 長任務建議放在新開的 tmux session，另存 log；SSH 斷線不應當作停止方式。
不要讓同一 data_dir 有兩個 producer；不得在收集中修改程式／assets。
用 campaign 根目錄的 STOP_REQUESTED 停止，查程序與 log 確認退出；
重開機不會自動續收，本專案沒有 systemd／開機服務。
遷移驗證完成前，不要順手啟動全網格或改寫 Windows 原資料。

優先順序：Linux 相同版本 smoke → 四公差小批 → 第二張卡驗證 → 不重疊雙卡
分片與 missing-case 遷移 → 固定 Train/Validation/Evaluation manifests → 正式補收
與資料驗收 → loader／ACT／DP pilot。
現有 3060 測試時間不能直接套用到 4090×2，應重新量測含相機與寫檔的成功吞吐。
詳細舊測試見 docs/EXPERT_SPEED_VALIDATION.md、PRECISION_SUBSET_RESULT.md、
REPEATED_ROLLOUT_VALIDATION.md；版本舊的結果不自動代表新機驗收通過。

## 官方 policy 與現行收錄

參考 [TRAINING_V1](docs/TRAINING_V1.md) 與 [COLLECTION_V1](docs/COLLECTION_V1.md)。
官方 Git commit 固定於 third_party/policies.lock.json，修改以 patch 保存，入口不再使用自行實作模型。
GPU 0 收資料；GPU 1 驗證訓練。rollout_requests 尚為 pending_runner，不能算完成閉迴路評估。


## 背景訓練與全網格擴收已啟動（2026-11-13）

使用者明確要求 GPU 分工：GPU 1 官方 ACT → DP seed0 全尺寸100epoch pilot queue，
GPU 0 續收0.50mm 17×17。進度分別見：
`temp/deferred/policy_pilot_c0p50_seed0_20261113_001/status.json`、子目錄 act/status.json／dp/status.json，
以及 `data/c0p50_checkerboard_20261113_001/status.json`。
訓練固定31成功回合（Train15／Val16），不隨新收錄增加資料；DP初始為queued，ACT完成後自動啟動。
expert r16_c00 在 align 滑移超過2mm門檻而停，尚未定位物理根因；失敗不改標。
依新授權覆核 failed pilot 後允許擴收，但 gate 保留failed，續收命令必須帶
`--continue_after_pilot_failure`；supervisor-only版本鏈已有記錄，producer不變。
尚未完成100epochs或learned-policy閉迴路rollout runner，不將背景啟動視為實驗完成。


2026-11-13 後續使用者要求 DP 立即訓練，已由 `tools/manage_parallel_pilots.py`
接手 supervisor，GPU 1 改為 ACT 與 DP 並行。ACT 原程序與進度保留，DP 已開始更新；
GPU 0 持續收資料。既有 status.json 及 `tools/monitor_jobs.py --watch` 都可查看兩者。
舊排隊 supervisor 已僅終止其本身，避免 ACT 完成後再次啟動 DP；切換前狀態保留於
queue/sequential_status_before_parallel.json。兩模型仍使用固定 Train15／Val16、seed0、100epochs。


## 最新收錄來源切換：2mm警告／中央初姿態（2026-11-13）

舊campaign已停止在112回合，原資料保留。依使用者授權改2mm為警告，沒有放寬最終插入幾何門檻。
新配置中央TCP=[0.265,0.065,0.14]m朝下、LZF壓縮；原失敗同四位置驗證4/4、110個CPU測試通過。
GPU0新全網格收錄位於 `data/c0p50_warning_center_checkerboard_20261113_001`，仍4環境。
監控 tools/monitor_jobs.py 預設已更新；GPU1 ACT／DP並行訓練不受影響，仍固定原Train15／Val16。
新舊資料source fingerprint不同，不混入既有訓練或覆寫舊失敗紀錄。
效能改善實測及總耗時未加速的限制，見 docs/COLLECTION_PERFORMANCE_V2.md。


2026-11-13 已啟動真實learned-policy兩點小量rollout，非完整32點評估；狀態已加入監控。
實作、取樣定義與來源差異見 [ROLLOUT_PREVIEW_V1](docs/ROLLOUT_PREVIEW_V1.md)。


最新學習介面V3：依使用者要求，ACT／DP均為320×180、history2、實測TCP pose10輸入與rotation6D動作10輸出；
舊run已保存停止，新GPU1雙模型run為outputs/policy_pose_v3_c0p50_seed0_20261113_001。
規格與驗證見 [POLICY_INTERFACE_V3](docs/POLICY_INTERFACE_V3.md)；較早joint-state／ACT單幀描述屬舊版本紀錄。


最新四公差排程已啟動：0.50mm289/289全成功並以完整Train145／Val144訓練，
GPU0依序收1.00／0.25／0.10mm，GPU1依序跑各公差ACT＋DP seed0／100epochs。
主管狀態在outputs/multiclearance_pose_v3_20261113_001/status.json，詳見 [排程說明](docs/MULTICLEARANCE_PIPELINE_V1.md)。


最新資源模式：使用者要求顯存允許時跨公差並行，已由tools/run_clearance_campaigns_parallel.py接手。
GPU0同時1.00＋0.25mm各4環境，GPU1同時0.10mm四環境與0.50mm ACT/DP，總12收錄環境。
資料完成後其他訓練pairs也可在顯存門檻內並行；原PID／進度未重啟。
總狀態與原監控路徑不變；見docs/MULTICLEARANCE_PIPELINE_V1.md的最新並行段落。


2026-11-14使用者最新驗收決策：全程50µm幾何超界改品質警告，任務成功與品質分開；
對位採有效間隙自適應寬鬆門檻（一般100µm／0.2°，0.10mm約46µm／0.088°）。
最終孔內、插入深度、開爪、落底／穩定仍保留。長程訓練與收錄維持停止，舊資料不改標。
已用新來源獨立小量驗證，規格與結果見 [TASK_ACCEPTANCE_WARNING_V4](docs/TASK_ACCEPTANCE_WARNING_V4.md)。
注意舊collection producer hash已不同，不可直接以新來源resume舊campaign混入同版。


2026-11-14：W&B六個重要run已上雲並讀回驗證；smoke／暫緩產物移至temp，outputs保留重要結果。
原7個失敗grid均已有成功新回合，替換表獨立保存，沒有重收整張網格或改舊標籤。
目前長程訓練仍停止；詳細網址／操作見 [WANDB_AND_OUTPUTS](docs/WANDB_AND_OUTPUTS.md)。


2026-11-14已按使用者要求啟動198位置選擇性補收：0.25mm1點＋0.10mm197點；
前七個失敗點的成功重收保留，其他成功位置不重跑。GPU0補完0.25後與GPU1一起收0.10，
新失敗另存並最多嘗試3次，模型訓練未恢復。狀態為outputs/collection_completion_v4_20261114_001/status.json。
詳細覆蓋／版本／監控見 [COLLECTION_COMPLETION_V4](docs/COLLECTION_COMPLETION_V4.md)。

### 2026-11-14: real periodic learned-policy rollout

See [docs/POLICY_ROLLOUT_V4.md](docs/POLICY_ROLLOUT_V4.md). Batch8 ACT/DP configs now evaluate the fixed 16 Train + 16 Val positions every ten epochs, via fresh 4-env batches on GPU0 with GPU locking, memory admission, timeout/watchdog, immutable checkpoint validation and grouped W&B rollout curves. Actual ACT/DP 2-point 1-second smoke checks passed; these are not full32 success results. New 0.50mm batch8 training runs were launched on GPU1 under `outputs/batch8_rollout_v4_c0p50_seed0_20261114_001`. Collection completion supervisor remains active and producer sources were not changed. Old stopped weights deleted (90 files / 33.59GiB), preserving audit/metrics; old resume instructions requiring deleted checkpoints are obsolete.

Collection completion update: supervisor `outputs/collection_completion_v4_20261114_001/status.json` is now `completed`, 198/198 target positions newly accepted, zero failed attempts in this completion run. Coverage manifest has all four clearances at 289/289; this aggregates retained original successes and explicitly indexed replacement/completion episodes, not a claim that every original attempt succeeded.

### 2026-11-15: single-expert performance audit

See [docs/SINGLE_EXPERT_PERFORMANCE_V1.md](docs/SINGLE_EXPERT_PERFORMANCE_V1.md) and `outputs/reports/single_expert_performance_20261115.json`. Single centre expert with camera, GPU1 temporarily isolated from training:0.50mm19.244s simulated takes149.2s wall; native physics step~77% of total. Final conservative changes in `env_yam.py` combine action-validation synchronization, cache fixed hole coordinates, and hoist servo-loop invariants; all checks/physics/control/data definitions remain. Full original/final0.50 and0.10mm runs both succeed and1153 boundary action/TCP/joint/peg trace samples match bitwise;37 tests pass. Overall speed remains effectively unchanged (~0.12–0.13 real time), so do not claim the speed issue is solved. Host-cache, scene-query, thread and GPU-partition candidates were rejected/reverted. Isolated solver16/CPU alternatives are faster but numerically different and were not adopted. No datasets were recollected or rewritten. Tests and source snapshots remain under `temp/simulation_speed_20261115/`; ACT/DP training was resumed in place after controlled measurements.

### 2026-11-15: bounded CPU replay/model probe

See [docs/CPU_BACKEND_COMPATIBILITY_V1.md](docs/CPU_BACKEND_COMPATIBILITY_V1.md), `outputs/reports/cpu_backend_compatibility_20261115.json`. CPU recorded-TCP replay:7/8 success across4 clearances/4 unique positions; all central samples pass but0.50mm/r16_c00 loses the peg. The same episode succeeds in a one-env GPU control, so CPU is not promoted as a drop-in replacement. ACT/DP epoch080 actual CPU-physics rollouts were limited to ONE central position each (not289):60s simulated takes~103/~116s wall, both timeout. Model failures are not a matched GPU/CPU policy comparison. Rendering/inference run onGPU1 after an initialGPU0 VRAM initialization failure. No source recordings or labels were changed; no recollection. Strict replay utility unchanged. Existing training/formal GPU rollout continue. New evaluation options separate physics/policy/render devices and record phase timing; defaults keep formal GPU behavior. All raw probes remain under `temp/backend_compatibility_20261115_001`.

### 2026-11-15: concrete Train-position policy failure diagnosis

See `outputs/reports/policy_failure_r08c08_20261115.md` / `.json` / `.png`. Fixed r08_c08 Train centre,0.50mm, epoch040 ACT/DP,10 simulated seconds. Valid GPU1 traces: ACT lifts/transports but peg tilt0.685deg at7s; its targetXY drifts during descent and peg-axis error reaches1.848mm at8s (recorded expert0.026mm), then peg overturns. DP transfer targets drift toward a wrong workspace corner; axis error114mm at7s, then peg drops. Original expert TCP-action positive control progresses into insertion; maxTCP difference0.0859mm and maxpeg-centre difference0.2613mm from the recording, so not bitwise replay. Recorded-observation median alignment XY action error at epoch40 is~0.55mm for both models. DP80 offline improves to0.106mm, but no new closed-loop80 result is claimed. Normalizer/rotation6D roundtrip and TF32 probes do not explain the large runaway. Visibility audit conservatively finds6/145 Train workpiece AABBs out of view before transfer; centre is visible, so this is not a universal explanation. Failed GPU0 diagnostic attempts had CUDA/memory errors and were excluded;67 formal logs scanned clean. Temporary GPU0 rollout pause ended and original evaluation resumed. No production models/settings/thresholds changed and no data recollected. Raw probes under `temp/policy_failure_r08c08_20261115/`.

### 2026-11-16: checkpoint commit and validation budget

Current work was committed before new changes as `0201932` (no datasets/checkpoints/temp artifacts). New pose ACT/DP configs enable a5% cumulative measured validation-time budget: fixed512-window stratified Val monitoring, full requests every20 epochs/final subject to available credit and final reserve, separate subset/full losses and best checkpoints, budget ledger saved across resume. Batches are non-preemptible: unexpected overshoot is reported and repaid by skipping later validation; insufficient final budget is explicitly marked pending, never silently called complete. W&B exports distinct series and budget summaries. See [docs/VALIDATION_BUDGET_V1.md](docs/VALIDATION_BUDGET_V1.md). No new full training started, existing recordings/formal evaluation left intact. Future simulation experiments should prioritize low solver-iteration candidates per user direction; this change does not alter physics.
