# 即時 learned-policy rollout 小量診斷

2026-11-13 已新增 `evaluate_policy.py`、`rollout_metrics.py` 與 `tools/run_rollout_preview.py`。
模型根據 wrist RGB、q6、開口做真正閉迴路控制，不讀 expert action 或 GT peg／hole 作控制輸入。
GT 僅供 metrics 使用。這不是離線loss或示範回播。

## 目前執行

- 根目錄：`temp/deferred/rollout_preview_20261113_001/`；queue、act、dp各有status.json。
- 固定位置：development Train第一點r00_c00、Val第一點r00_c01，每模型2回合。
- ACT epoch040與DP epoch010為啟動當下最新的定期rollout request，固定checkpoint hash，不追蹤正在變動的latest。
- GPU0執行ACT後再DP，每模型另開全新Isaac程序；GPU1兩模型訓練照常，GPU0收錄照常但可能變慢。
- 固定legacy初姿態，恢復checkpoint metadata的數值物理設定；不改成新中央初姿態。
- 目前producer程式版本已改過警告／初姿態等，eval報告保存eval與training來源SHA256和source_match=false，
  不冒充原來源bitwise重現；這是目前程式下恢復舊設定的小量診斷。
- action chunk執行8步再重新觀測推論，ACT不做temporal ensemble；DP使用checkpoint EMA。
- 每回合上限60秒模擬時間；env task維持原插入／放開落底／接觸幾何門檻。
- `tools/monitor_jobs.py --watch` 已加入小量rollout區域，約每10個policy tick更新一次status。
- STOP_REQUESTED放preview根目錄會傳給當前worker，並阻止啟動後續模型。

## 指標

- 完成／總數，已完成回合的Task Success、lifted、Insertion Success。
- lifted是peg中心達原高度門檻的代理指標，不宣稱已做雙指接觸辨識。
- 即時current_axis_xy_error為peg軸與孔口平面交點距孔中心，尚未到孔上方時可能很大；不是Pre-Insertion Error。
- Pre-Insertion Error事件：抬起後，peg tip首次向下跨越孔口上方3mm界線的30Hz樣本。
  須尚在孔口上方且peg軸可投影；若一次跨到孔內則記invalid，不用接觸後位置冒充插入前誤差。
  未到達事件記missing；不能當0，也不從整段軌跡挑最小誤差。
- 這個事件不要求expert的stable align hold。與舊expert「穩定對位後」數值比較前，需用同一事件重新計算expert。
- 成功率只以已完成回合為分母，必須一併顯示完成數；分母0顯示無結果，不是0%成功。
- 所有欄位不回饋policy，不幫助控制器對準。

## 範圍限制

每模型Train1＋Val1只能驗證評估流程並初看行為，不是正式Train16＋Val16開發成功率。
原本32點rollout_requests仍保留pending_runner，不因這2點完成就標成全32完成。
完整32點、定期自動評估、TensorBoard rollout曲線與全289最終評估仍需後續整合。
4個純metrics測試已通過；真實GPU／相機／策略推論已開始運作。
