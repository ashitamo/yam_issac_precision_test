# Checkerboard v1 與 ACT／DP 共用 V2 loader

2026-11-13依使用者決策實作。這裡完成位置清單與資料讀取，不代表正式資料已收齊或ACT／DP模型已訓練。

## 固定位置

唯一依據：[manifest.json](../splits/checkerboard_v1/manifest.json)。四種公差、ACT／DP、所有seed共用。

| 用途 | 位置 | 檔案 |
|---|---:|---|
| Train | 145；`(row+col)%2==0`，中央`r08_c08`為Train | [train.json](../splits/checkerboard_v1/train.json) |
| Offline Val | 144；另外一色棋盤，原草圖中的Test位置 | [val.json](../splits/checkerboard_v1/val.json) |
| Train development rollout | 固定16點 | [rollout_train.json](../splits/checkerboard_v1/rollout_train.json) |
| Val development rollout | 固定16點 | [rollout_val.json](../splits/checkerboard_v1/rollout_val.json) |
| 全網格最終評估 | 全289點，包含上述位置 | [final_all.json](../splits/checkerboard_v1/final_all.json) |

![固定位置圖](../splits/checkerboard_v1/grid_split.png)

[SVG版本](../splits/checkerboard_v1/grid_split.svg)。圖上T01–T16／V01–V16順序對應兩份rollout清單。
兩組都對齊4×4共同理想anchors，各自在對應棋盤池選最近且不重複的點；距離相同時依row、col。
因此是近似4×4分布，不會因每隔偶數格抽樣而全部抽到Train。沒有使用expert成功率挑選位置。

角色檔案的`manifest_sha256`是完整JSON內容經sorted-key canonical JSON序列化的SHA256。
`grid_splits.py`會拒絕覆寫已有版本；若要調整位置，另建版本並同步更新角色清單／digest。
原`validation/grid_manifest.json`的candidate labels仍是幾何篩查資料，不取代這份正式分割。

全網格最終評估不是獨立holdout。先固定checkpoint，再評估Train145／Val144／All289；
看完結果再調模型就屬開發評估。每10 epochs做16＋16 rollout，100 epochs共320回合/run；
24 runs共7,680個定期回合，不含epoch0或最終全網格。

## Loader介面

`dataset_v2.AbsoluteTcpDataset`是CPU／PyTorch Dataset，不啟動Isaac Sim。
同一位置的所有episodes都歸同一集合，不做frame-level隨機切分。
支援worker的`episodes` manifest與campaign的`cases` manifest；campaign只沿其公開file reference讀worker，
不glob重試資料夾，不將pending／task_failure當成功示範。重複檔案、公差混用、收錄來源版本混用都拒絕。
另外核對實際runtime／控制簽名，包括頻率、solver profile、robot參數、環境設定與記錄的runtime版本；
同一份程式以不同CLI設定收錄，也不能混成同一個dataset。

```python
from torch.utils.data import DataLoader
from dataset_v2 import AbsoluteTcpDataset, Normalizer

# 正式資料預設要求覆蓋全部145個Train位置。
# 可給多個worker batch資料夾，或一個dataset_c0p50 campaign資料夾。
train = AbsoluteTcpDataset(
    ["data/my_campaign/dataset_c0p50"], split="train", clearance_mm=0.5,
    observation_horizon=1, action_horizon=32,
)
stats = Normalizer.fit(train, mode="standard")
stats.save("outputs/my_training/train_stats.json")  # 不覆寫既有stats

act = AbsoluteTcpDataset(
    ["data/my_campaign/dataset_c0p50"], split="train", clearance_mm=0.5,
    observation_horizon=1, action_horizon=32, normalizer=stats,
)
dp = AbsoluteTcpDataset(
    ["data/my_campaign/dataset_c0p50"], split="train", clearance_mm=0.5,
    observation_horizon=2, action_horizon=16,
    normalizer=Normalizer(stats.stats, mode="minmax"),
)
val = AbsoluteTcpDataset(
    ["data/my_campaign/dataset_c0p50"], split="val", clearance_mm=0.5,
    observation_horizon=1, action_horizon=32, normalizer=stats,
)
batch = next(iter(DataLoader(act, batch_size=2, num_workers=2)))
# ACT loss使用batch['is_pad']；DP loss使用batch['action_valid']。
```

上述horizons只是使用範例，不是已定案的模型超參數。ACT／DP training、模型架構與rollout runner仍待實作。
四個公差各自建dataset與Train statistics，不跨公差訓練或共用資料統計。

| 回傳欄位 | 單一sample shape／語意 |
|---|---|
| `observations.rgb` | O×3×H×W，float32 [0,1]；只有當前與歷史wrist RGB |
| `observations.state` | O×7：q6（rad）＋總開口（m）；預設raw SI |
| `actions` | A×8：BASE xyz／XYZW quaternion／總開口；預設raw SI absolute target |
| `observation_valid` | O；True為真實歷史，False為左側padding |
| `action_valid` | A；True為真實target |
| `is_pad` | A；`~action_valid`，True為應遮罩的target |
| `observation_timestamp_s`／`action_timestamp_s` | O／A；原始物理時間，padding重複邊界時間 |
| `episode_index`／`transition_index`／`grid_id` | 日誌與稽核metadata，不是policy observations |

歷史不足時重複第一個觀測，未來action不足時重複最後一個有效absolute action，並提供mask。
不以零quaternion padding、不跨episode、不把T+1中的terminal observation當成policy當前觀測。
在決策時刻t，observation窗口為`[t-O+1, ..., t]`，action窗口為`[t, ..., t+A-1]`。
兩種模型的chunk都從當前action開始；DP整合時不能套用包含過去actions的另一種索引慣例。
Depth、速度、measured TCP、servo／FF、Peg／Hole真值均不回傳給policy；不自動resize或做augmentation。

## 完整性、coverage與normalization

- 核對V2 schema／action version／BASE／XYZW，拒絕delta或partial檔案。
- 核對成功標籤、grid ID與初始hole位置、T actions／T+1 observations、RGB-D layout。
- 核對image/state/action clocks與camera frame遞增；允許最後transition短於1/30s。
- accepted TCP與commands必須逐位相等；servo slices、native targets、FF／drive limits與時間必須一致且符合馬達預算。
- 原HDF5與manifest保持`unassigned`也可以；角色在讀取時由固定位置清單決定，不改寫舊資料。
- 依原始episode成功與結構檢查收錄，不以包含同程序回播的整體summary布林值替代原始任務標籤。

預設`require_full_coverage=True`。小批可明確設False（CLI為`--allow_partial`），audit仍列出缺少位置與`full_coverage=false`。
Val沒有資料時丟出`EmptySplitError`，不借用Train充數。`final_all`不是training split，loader會拒絕該選項。

`Normalizer.fit`只接受Train。統計每個有效transition一次，排除padding與terminal observation，不讀Val的特徵值。
保存Train位置、資料值digest、clearance、collection source／runtime contract與split digest；Val只能沿用匹配的Train stats。
可選standard mean/std或minmax至約[-1,1]；常數維度scale設1。Val超出Train range時不裁切。
`inverse(values, 'action')`回復raw SI，**不會默默改成delta或正規化quaternion**。
後續模型inference須在反正規化後，透過明確的policy-output適配器正規化quaternion並驗證bounds，再送入既有absolute TCP入口。

## 本機驗證與現有資料範圍

目前0.50mm四個小批位置全是Train：`r00_c00`、`r00_c16`、`r08_c08`、`r16_c16`。
實際讀取4個episodes／2,519個transition windows，尚缺141個Train位置與全部144個Val位置。
這不是可正式開始完整Train／Val訓練的資料量。

```bash
./tools/python_lab21.sh -B dataset_v2.py \
  --data_dirs data/absolute_v2_c0p50_process_001 --split train --clearance_mm 0.50 \
  --allow_partial --observation_horizon 2 --action_horizon 16 --num_workers 2 \
  --fit_stats outputs/new_loader/train_stats.json --normalization minmax \
  --report outputs/new_loader/train.json
./tools/python_lab21.sh -B dataset_v2.py \
  --data_dirs data/absolute_v2_c0p50_process_001 --split val --clearance_mm 0.50 \
  --index_only --report outputs/new_loader/val_coverage.json
```

報告／stats均使用新路徑。`--index_only`只報coverage，不擬合stats或將空集合當可訓練。

證據：

- [實際雙worker讀取](../outputs/splits_loader_v1/train_final_smoke_v2.json)：RGB batch 2×2×3×360×640、state 2×2×7、actions 2×16×8，末尾只有1個真實action，其餘有padding mask。
- [Val coverage](../outputs/splits_loader_v1/val_coverage.json)：0/144，沒有fallback。
- [四公差真實資料稽核](../outputs/splits_loader_v1/all_clearance_audit_final.json)：四組皆可讀，完整coverage／空Val保護與兩種normalization roundtrip通過；原九個控制來源指紋保持一致。
- [CPU測試](../outputs/splits_loader_v1/unit_final.log)：95個通過，包含checkerboard、模型輸入白名單、因果窗口、short terminal、Train-only stats、失敗標籤、campaign引用及runtime profile隔離。Val資料路徑以CPU schema fixtures測試，尚無真實Val demonstrations。

本次新增模組／位置清單與文件的來源快照位於`outputs/splits_loader_v1/source_snapshot_001`；
原控制／資產基線仍是`outputs/absolute_tcp_v2/source_snapshot_final_001`，未改寫既有快照或資料。


2026-11-13 新收錄已啟動：舊 frozen 小批 Val=0 為歷史範圍；新 campaign 已有真實 Val 示範。
即時數量見 `data/c0p50_checkerboard_20261113_001/status.json`；官方模型適配見 [TRAINING_V1](TRAINING_V1.md)。
