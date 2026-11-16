# Checkerboard v1

固定的四公差共用位置清單，2026-11-13。

- `manifest.json`：唯一完整位置定義；row／col從0起算，中央`r08_c08`為Train。
- `train.json`：145點；`(row+col)%2==0`。
- `val.json`：144點；`(row+col)%2==1`，供離線Validation。
- `rollout_train.json`、`rollout_val.json`：各16點，對應圖中T01–T16、V01–V16。
- `final_all.json`：全部289點，包含Train與Val，不是獨立holdout。
- `grid_split.png`／`grid_split.svg`：共同4×4 anchors附近的兩組rollout位置圖。

各role檔案都保存完整manifest的canonical JSON SHA256。不要隨意編輯既有版本；調整位置時另建版本。
原始episode的`split=unassigned`不需修改，loader依本清單在讀取時分割。

完整用法與資料限制見[分割／loader說明](../../docs/SPLITS_AND_LOADER_V1.md)。
