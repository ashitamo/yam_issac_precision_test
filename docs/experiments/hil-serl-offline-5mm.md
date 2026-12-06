# 固定資料的 5 mm SAC 實驗

原始 run 為 `fixed20_5mm_001`。使用已落盤的 23 個 online 分片共 23,001 筆，以及 10 回合初始示範共 1,608 筆、23 個介入分片共 3,895 筆。介入樣本是 online 的子集合。Actor 紀錄共有 23,787 步；最後 786 步沒有落盤的影像 transition。所有樣本以原始 observation 與 next_observation 成對保存和抽樣，沒有環形 buffer 淘汰。Online 共有 73 筆終點獎勵 1，其餘 22,928 筆為 0。沿用原資料的 bootstrap masks，包括 timeout。每個 batch 均勻有放回地抽取 8 筆 online 與 8 筆 demo。

實驗根目錄為 `hil_serl_data/analysis/offline_5mm_all_v1/`。Learner 使用全新的 SAC 權重與 optimizer，視覺 encoder 沿用原 HIL-SERL 的 ImageNet 預訓練。每個 learner step 做一次 critic 更新，再做一次 critic、actor 與 temperature 聯合更新。沿用 γ=0.97、5 mm 門檻、30 Hz、720p wrist render、原始起點 XY 隨機化與 20 mm 起始高度。

## 如何閱讀結果

- `learner.log` 每 100 次更新輸出進度。訓練種子 42、43、44 各自獨立。各 seed 目錄包含 checkpoint 以及寫完後的 ready 標記。
- `episodes.jsonl` 逐回合記錄模型版本、起點 seed、成功／timeout、兩個 critic 的初始 Q、前 15 步的動作、TCP 與 peg tip 誤差。僅 `policy` 回合計入首次成功與穩定成功。驗證軌跡不回流 learner。
- 自主評估固定使用 100–109 號環境種子；每個 checkpoint 用相同起點。初始點與前 10k 每 500 步評一次，其後每 2k 評一次至 100k。報告首個至少成功一次的受測版本和前一個受測版本。連續兩版 ≥8/10 後，以未用於篩選的環境種子 1000–1019 另做 holdout。
- `flip_x` 回合只反轉第一步的 X，然後繼續使用原 policy。比較前要檢查配對起始 tip 的偏差。`q_policy_minus_flip` 為兩個 critic 各自給原動作與反轉動作的分數差；`xy_policy_minus_flip_mm` 為兩種動作的首步 XY 距離變化之差，負數表示原動作使尖端相對更接近孔。評分與實際移動不一致是診斷線索，Q 預測整段未來回報，需同看最終成功結果。
- `summary.json` 彙整結果。`progress.png` 上圖是完整 10 回合的成功率，下圖依 tip 起始 X 符號分開畫前 15 步的平均 X 動作。繪圖程式只在結果新增時重畫。
