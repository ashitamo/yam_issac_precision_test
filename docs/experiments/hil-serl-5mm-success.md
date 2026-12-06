# 5 mm peg-in-hole 成功紀錄

2026-12-03，run `fixed20_5mm_001`。Windows Isaac Sim actor 搭配 WSL Ubuntu GPU learner。任務從 peg 已夾持、尖端約在固定孔口上方 20 mm 開始，reset 有隨機 XY 偏移，固定六維手臂控制。成功條件為 peg 通過入孔幾何檢查、深度達 5 mm 並維持約 0.067 秒。時限為 20 秒模擬時間。

## 線上成果

W&B run `yam_insertion_20261203_190948`，查詢時仍在訓練。第 93 回合的最近 20 個有效回合成功率為 **20/20**，其中全程無真人介入的回合為 **19/19**。手動 Reset 排除於兩項比率的分母。同期 learner step 108380，critic loss 0.000230，actor loss −0.251，batch Q 0.246，online/demo replay 分別使用 20000/10686 個儲存槽。[W&B 曲線與 run 詳情](https://forge.coreweave.com/wandb/hsun91chen-national-yang-ming-chiao-tung-university/hil-serl/runs/yam_insertion_20261203_190948)

本機 actor 紀錄前 94 個已結束回合中，有 31 次自主成功、41 次介入成功、5 次 timeout、17 次手動 Reset。這是持續更新權重的線上結果。此處選定已落盤的 `checkpoint_105000` 作為續訓基準；該單一 checkpoint 的獨立評估成功率尚待量測。

這輪沿用 γ = 0.97、30 Hz 模擬決策頻率。把目標深度由 25 mm 縮短至 5 mm，使較早的插入動作有機會更快得到成功獎勵。若少等 30 步，同一個終點獎勵少乘一次約 0.40 的折扣因子（0.97³⁰）。同時，淺插本身較容易，這輪也使用新收集的示範。要單獨判斷 γ 的作用，需固定任務、示範和評估起點再比較不同 γ。

## 檔案位置

下列路徑相對於專案根目錄。Git 保存程式與本文件，`hil_serl_data/` 位於本機且被 Git 忽略。換機時請另行複製示範、完整 checkpoint 目錄和 replay；只 clone 此分支無法還原權重。

| 用途 | 位置 |
|---|---|
| 10 回合六維示範，共 1608 筆 transition | `hil_serl_data/demos/fixed20_5mm_001.pkl` |
| 示範 SHA-256 | `3b0b6720f36f84e5d43b14d5df123776ef55f4ce70cb86d61e72fdb5bb5aa1fd` |
| 模型與 optimizer state | `hil_serl_data/runs/fixed20_5mm_001/checkpoints/checkpoint_105000/` |
| 每步動作、來源、結束原因 | `hil_serl_data/runs/fixed20_5mm_001/actor/actions.jsonl` |
| 線上 replay／真人介入 replay | 同一 run 下的 `actor_buffer/buffer/` 與 `actor_buffer/demo_buffer/`，記錄時兩邊已寫至 `transitions_22000.pkl` |
| 最近一次 learner 指標 | 同一 run 下的 `hil_metrics_5988.json`；歷史曲線見上方 W&B 連結 |
