# 暫存／測試產物

此目錄放可移走的smoke、integration、暫緩測試與測試日誌；不要放正式資料或唯一的重要checkpoint。

- smoke/：官方模型短測試、V3整合測試，以及未用於正式訓練的試收資料。
- deferred/：已被V3取代的舊版pilot、暫緩的舊版rollout結果與啟動紀錄。
- test_logs/：單元測試、安裝與同步工具的操作日誌。
- benchmarks/：壓縮microbenchmark、未採用的初姿態候選。

2026-11-14已將52項舊產物移入適當分類，沒有刪除。
完整舊→新路徑見 ../outputs/artifact_relocations_20261114.json。
原始重要訓練資料仍在data；正式與已完成V3模型結果仍在outputs。
測試程式碼保留在tools／unit_test，只有產物放temp。
