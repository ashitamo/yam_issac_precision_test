# 官方 ACT／Diffusion Policy 整合

依使用者要求，模型使用 `git clone` 的官方原始碼，不使用自行重寫的模型。

| 模型 | 官方 repository | 固定 commit |
|---|---|---|
| ACT | https://github.com/tonyzhaozh/act | `742c753c0d4a5d87076c8f69e5628c79a8cc5488` |
| DP | https://github.com/real-stanford/diffusion_policy | `5ba07ac6661db573af695b419a7947ecb704690f` |

來源在 `third_party/act`、`third_party/diffusion_policy`，保留各自 Git history 與原始授權資訊。
主專案以 `third_party/policies.lock.json` 固定版本，以 `third_party/patches/*.patch` 保存修改。
checkout 本身忽略、不當成沒有追蹤內容的嵌套 Git repository 提交。

## 重建

```bash
./tools/python_lab21.sh tools/setup_policies.py
```

既有 checkout 的 HEAD 不符時會停止，不會覆寫修改。額外 Python 依賴安裝至
`/workspace/yam_policy_deps`，不升級 Isaac 的 torch／numpy。訓練仍使用現有
`tools/python_lab21.sh` 環境（torch、torchvision、diffusers 等）。

## 模型適配範圍

`policies/models.py` 只封裝官方模型和 YAM 介面；不包含自行實作的 Transformer、CVAE、UNet 或 diffusion sampler。

- ACT：直接使用官方 `detr.models.detr_vae.DETRVAE` 與官方 backbone／Transformer／encoder。
  官方寫死的 14 維改為 state 7 維、action 8 維；加入可關閉 pretrained 下載的開關。
  使用當前 RGB 和 state；loader 可供應歷史，但 ACT 只讀最後一個觀測，保留官方單幀設計。
  latent 維度沿用官方 32；推論走官方零 latent prior，沒有示範 action 輸入。
- DP：直接使用官方 `DiffusionUnetImagePolicy`、`MultiImageObsEncoder`、`ConditionalUnet1D`。
  使用 diffusers 的 cosine DDIM scheduler（epsilon loss、DDIM 推論），不是本地 sampler。
  RGB ResNet18 + 官方 GroupNorm 替換，兩個觀測步；chunk 長度需符合 UNet 下採樣倍率。
  官方 loss 增加 valid_mask，排除 padding；adapter 將 padding 值固定為末筆有效 action。
  共同 loader 已做 Train-only normalization，官方 normalizer 設為 identity 並凍結參數，避免重複正規化與訓練期間漂移。
  loader target 從當前 t 開始，因此取官方完整 `action_pred`，不使用原本 offset `To-1` 的切片。
- 共通：RGB + q6 + gripper opening 為觀測；目標為 BASE 絕對 TCP pose XYZW + opening 共 8 維。
  ACT 使用 Train standard normalization；DP 使用 Train minmax；不加入 GT peg／hole 狀態。
  推論反正規化後檢查有限值、單位 quaternion 與動作界限，保留 requested／accepted。

目前 config 使用隨機初始化 ResNet18，未下載 ImageNet 權重；可明確選 `imagenet`。
這是官方程式的任務適配版本，不宣稱與論文超參數和基準任務完全一致。
舊自行實作模型已撤出入口；舊 smoke 不作為官方模型驗證；其 checkpoint 已依使用者授權清理，診斷摘要保留於 outputs/archives/output_cleanup_20261113_001.json。

## 訓練與續訓

```bash
./tools/python_lab21.sh -u train_policy.py \
  --config configs/act_v2.json \
  --data_dirs data/c0p50_checkerboard_20261113_001/dataset_c0p50 \
  --output_dir outputs/act_c0p50_seed0 --clearance_mm 0.5 --device cuda:1
```

DP 改用 `configs/dp_v2.json` 和另一個 output_dir。正式預設要求 Train 145／Val 144 位置齊全。
小批測試才使用 `--allow_partial --smoke --max_steps 2`，實際縮小模型與影像且明確標記 smoke。
收錄中的 campaign 會持續增加資料；固定一次訓練的資料版本後才開始正式比較。
續訓帶 `--resume`，可增加 `--max_steps`；來源、資料簽章、設定任一改變就拒絕。
checkpoint 含官方來源與適配檔 SHA256、模型、optimizer、scheduler、EMA、RNG、epoch／batch cursor、Train stats。
資料增加後應建立新 run，不將 growing dataset 默默混入已開始的實驗。

每 run 輸出 `status.json`、`metrics.jsonl`、TensorBoard、normalization 與 checkpoints。
100 epochs，5% 存 checkpoint；10% 產生固定 16 Train +16 Val rollout request。
**目前 rollout request 為 pending_runner，尚未完成 learned policy 的閉迴路模擬器評估 runner。**
沒有以離線 loss 代替插入成功率，也尚未跑完 100 epochs／3 seeds／四公差。

## 已執行的工程驗證

`temp/smoke/train_official_act_smoke_003`、`temp/smoke/train_official_dp_smoke_003` 使用新收錄的
0.50 mm 真實資料（batch_000，Train 2／Val 2），GPU 1 短訓練與 checkpoint／續訓驗證。
這些是程式 smoke test，不是收斂或成功率證據。
CPU 測試另檢查輸出維度、梯度、padding、推論不讀 posterior、固定 validation noise 及中途續訓。
續訓權重以 1e-6 數值容差比較，不宣稱 bitwise 相同。

最終驗證報告：`temp/smoke/upstream_policy_validation_001.json`。105 個 CPU 測試通過；
官方 ACT／DP 各在 GPU 1 完成 2 步初訓＋續訓至第 4 步，並以真實 Val RGB/state 驗證
8 維 absolute TCP chunk 和單位 quaternion。早期 smoke_001／002 已清理 checkpoint，僅在清理明細保留診斷摘要，不作為最終驗證。


## 已啟動的全尺寸 pilot（2026-11-13）

使用者授權在 GPU 1 背景執行 ACT／DP 各 seed 0、100 epochs，使用正式 config、360×640 RGB，
不是 smoke 縮小配置。輸出位於 `temp/deferred/policy_pilot_c0p50_seed0_20261113_001/`。
`tools/run_policy_pilots.py` 依序執行 ACT → DP，避免兩模型同卡競爭顯存。
queue `status.json` 顯示 running／queued；各模型子目錄有訓練 status、metrics、TensorBoard 與 checkpoint。
31 筆成功示範固定為 Train 15／Val 16，`--allow_partial` 明確標記 partial_pilot。
資料來源固定為最初已完成的八個 worker batch；`data_snapshot.json` 保留 cases 與實際路徑，
`data_audit.json` 記錄覆蓋率。GPU 0 新收錄不會加入這次訓練，也不會改動正在使用的 batch。
訓練結果尚未完成，不代表全網格正式實驗；閉迴路 rollout requests 仍等待 runner。
停止整個 queue：建立 queue 目錄內的 `STOP_REQUESTED`，會傳遞至當前訓練並阻止後續 job 啟動。


2026-11-13 後續使用者要求 DP 立即訓練，已由 `tools/manage_parallel_pilots.py`
接手 supervisor，GPU 1 改為 ACT 與 DP 並行。ACT 原程序與進度保留，DP 已開始更新；
GPU 0 持續收資料。既有 status.json 及 `tools/monitor_jobs.py --watch` 都可查看兩者。
舊排隊 supervisor 已僅終止其本身，避免 ACT 完成後再次啟動 DP；切換前狀態保留於
queue/sequential_status_before_parallel.json。兩模型仍使用固定 Train15／Val16、seed0、100epochs。


2026-11-13 已啟動真實learned-policy兩點小量rollout，非完整32點評估；狀態已加入監控。
實作、取樣定義與來源差異見 [ROLLOUT_PREVIEW_V1](ROLLOUT_PREVIEW_V1.md)。


最新學習介面V3：依使用者要求，ACT／DP均為320×180、history2、實測TCP pose10輸入與rotation6D動作10輸出；
舊run已保存停止，新GPU1雙模型run為outputs/policy_pose_v3_c0p50_seed0_20261113_001。
規格與驗證見 [POLICY_INTERFACE_V3](POLICY_INTERFACE_V3.md)；較早joint-state／ACT單幀描述屬舊版本紀錄。


最新四公差排程已啟動：0.50mm289/289全成功並以完整Train145／Val144訓練，
GPU0依序收1.00／0.25／0.10mm，GPU1依序跑各公差ACT＋DP seed0／100epochs。
主管狀態在outputs/multiclearance_pose_v3_20261113_001/status.json，詳見 [排程說明](MULTICLEARANCE_PIPELINE_V1.md)。
