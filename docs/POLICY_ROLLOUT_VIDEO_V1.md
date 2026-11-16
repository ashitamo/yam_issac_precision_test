# Learned-policy rollout影片

`evaluate_policy.py --record_video --video_dir outputs/policy_videos/<run>`
可錄下每個grid的作業區視角（左）與手腕RGB（右）。新增視角不進模型輸入；
文字標示只畫在輸出影片副本，模型仍只看原手腕RGB＋TCP／開口。
影片以模擬時間30FPS播放，每筆獨立MP4；結束時會保留最後一幀。

2026-11-16測試：正式DP epoch100、0.50mm、CPU16、chunk4、32秒上限，
3環境同程序並行，32秒模擬／錄影約68.15秒（不含啟動）。

| Grid | 分組 | 正式結果 | 觀察 |
|---|---|---|---|
| r00_c00 | Train | timeout | 未完成插入 |
| r05_c06 | Val | timeout | 達32mm孔內深度；最後夾爪開口約8.05mm，未達現行59.5mm放開門檻 |
| r16_c16 | Train | timeout | 對位誤差仍大，未完成插入 |

正式task_success為0/3，insertion_success為1/3；沒有把兩者混為同一指標或修改判定。
這是3點小測試，非全網格成功率估計。

影片與manifest：`outputs/policy_videos/dp_chunk4_threepoints_20261116_001/`。
報告：`outputs/reports/dp_chunk4_threepoints_video_20261116.json`。
暫存log、逐步觀測／動作及檢查縮圖：`temp/dp_chunk4_threepoints_video_20261116_001/`。

已驗證每段MP4可解碼，1280×360、30FPS、961幀；抽查0／8／16／31秒視角與grid對應。
另有影片副本不改動policy RGB、各環境獨立結束及重複grid檔名拒絕的測試。
