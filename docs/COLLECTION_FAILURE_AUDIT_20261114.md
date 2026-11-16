# 收錄失敗稽核（2026-11-14）

僅讀取既有資料。沒有重啟收錄、改標或更動門檻。

| 公差 | 已完成 | 成功 | 失敗 | 尚未完成 |
|---|---:|---:|---:|---:|
| 0.50 mm | 289/289 | 289 | 0 | 0 |
| 1.00 mm | 289/289 | 288 | 1 | 0 |
| 0.25 mm | 288/289 | 286 | 2 | 1 |
| 0.10 mm | 92/289 | 88 | 4 | 197 |

共7筆task_failure：4筆幾何超界、2筆對位逾時、1筆放開後穩定逾時。

| 公差／位置 | 失敗類型 | 證據 |
|---|---|---|
| 1.00mm r02_c05 | release_timeout | 已落底約31.97mm；最終位置包絡變動率9.53mm/s >5mm/s，release20s逾時 |
| 0.25mm r13_c01 | geometry_rejection | 徑向幾何超界 80.10 µm >50 µm；插入已完成，但accepted_success=false |
| 0.25mm r15_c01 | align_timeout | 最後對位誤差 28.12 µm >20 µm；相對位移 5.57mm，未進入插入 |
| 0.10mm r05_c00 | geometry_rejection | 徑向幾何超界 57.05 µm >50 µm；插入已完成，但accepted_success=false |
| 0.10mm r05_c05 | geometry_rejection | 徑向幾何超界 60.04 µm >50 µm；插入已完成，但accepted_success=false |
| 0.10mm r16_c00 | align_timeout | 最後對位誤差 28.45 µm >20 µm；相對位移 5.90mm，未進入插入 |
| 0.10mm r03_c02 | geometry_rejection | 徑向幾何超界 54.09 µm >50 µm；插入已完成，但accepted_success=false |

注意：expert_reason可能描述「落底並通過深度」，但最終accepted_success仍會檢查全程幾何門檻；不能只讀reason字串推斷成功。
幾何超界是既有peg幾何包絡指標，不是直接量測的接觸力或穿透深度。
對位逾時仍有相對滑動與累加修正的跡象，但摩擦／接觸根因尚未隔離；2mm現為警告，不是本次停止條件。
1mm放開逾時有持續位置變動，可能為物體晃動或數值抖動；尚未定位物理來源。
後續建議：先恢復GPU並補完未收位置；以獨立診斷評估對位回授、release穩定性及幾何超界發生時點，不直接放寬驗收門檻。

完整路徑與數值：outputs/reports/collection_failure_audit_20261114.json。
