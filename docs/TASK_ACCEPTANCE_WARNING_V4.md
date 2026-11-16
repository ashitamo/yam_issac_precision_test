# 任務成功與幾何品質分開（2026-11-14）

依使用者三項意見：全程50µm幾何門檻改警告、插入前對位放寬，並確認放開穩定性曾發生的失敗。
舊收錄與舊checkpoint不改標、不覆寫，長程訓練／收錄仍維持使用者要求的停止狀態。

## 幾何警告

`contact_gate_pass` 保留原50µm數值作為品質診斷；expert／環境任務成功不再與此歷史最大值AND。
expert結果新增geometry_acceptance_policy=warning_only、geometry_warning，仍保存contact_gate_pass與最大值。
若任務完成且有超界，輸出PASS / GEOMETRY WARNING，recorder的新回合可為episode_success=true。
環境reward／success與rollout insertion計數同樣拆開品質旗標，不留下舊硬拒絕。
`insertion_release_ready` 改為深度轉換條件，不再藏有50µm徑向／底部硬限制。

最終仍要求：peg實際在孔內、指定插入深度、夾爪放開、peg落底並通過既有穩定判定。
不是把未完成插入或掉落的回合改標成功。中途歷史超界與最終是否在孔內是兩個不同條件。
舊精密驗收報告與幾何診斷值不改寫；報告工具的嚴格品質比較不能當作新任務接受率。

## 放寬對位

舊值：XY20µm、tilt0.05°，連續0.15s。
新值以實際孔內接圓半徑R、peg半徑r、有效徑向間隙c=R−r計算：

- XY限制=min(100µm,0.5c)
- tilt限制=min(0.20°,atan((c−XY限制)/30mm))
- 高度仍以孔上3mm為目標，穩定時間仍0.15s；控制器／PD／摩擦／接觸求解未改。

| 公差 | XY限制 | tilt限制 |
|---|---:|---:|
| 1.00mm | 100µm | 0.20° |
| 0.50mm | 100µm | 0.20° |
| 0.25mm | 100µm | 0.20° |
| 0.10mm | 約46.33µm | 約0.08849° |

0.10mm數值略小於標稱50µm，因使用碰撞多邊形內接圓的實際間隙。
這是寬鬆進入條件配上保守間隙預算，不是保證接觸過程必定成功；放寬後仍需物理驗證。

## 放開穩定性曾卡住的位置

1.00mm r02_c05，原batch_015_attempt_00/env_003：

- grasp成功，插入深度約31.97mm，夾爪開口約60mm，幾何品質門檻通過。
- release階段約20秒後timeout。
- 最終位置包絡變動率約9.53mm/s，高於5mm/s；原始solver速度約12.60mm/s。
- 舊trace顯示持續位置／傾角變動，尚未分離真實晃動與數值抖動。

使用者此項只詢問是否遇過，未要求放寬；5mm/s及連續0.1s的設定保持不變。
原始診斷見data/c1p00_warning_center_checkerboard_20261113_001/dataset_c1p00/batch_015_attempt_00/expert_diagnostics/batch_000/env_003/pick_insert_result.json。

## 驗證與版本

CPU完整121測試通過：outputs/reports/acceptance_warning_unit_20261114_002.log。
新來源試跑：data/acceptance_warning_c0p25_20261114_001（2位置）、data/acceptance_warning_c0p10_20261114_001（4位置）。
啟動與命令記錄：outputs/reports/acceptance_warning_reruns_20261114_001.json。
舊producer source fingerprint已改變；不直接resume舊collection，也不把新／舊接受標準合併報告。

實測已完成：0.25mm原兩失敗位置2/2成功，0.10mm原四失敗位置4/4成功，共6/6。
均為新來源新回合，保留原7筆失敗HDF5標籤；不同env row與新對位策略，不宣稱嚴格逐步重現。
最終結果與逐位置數值保存於outputs/reports/acceptance_warning_reruns_20261114_001.json。
