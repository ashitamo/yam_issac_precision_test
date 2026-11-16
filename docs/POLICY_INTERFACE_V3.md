# 統一 ACT／DP 的影像與觀測介面 V3

2026-11-13 依使用者要求，兩模型使用相同影像長寬與相同2步觀測；並接上前面要求的實測TCP狀態。

| 項目 | ACT | DP |
|---|---|---|
| 單一RGB相機 | 320×180（寬×高） | 320×180 |
| history | [t−1,t]，30Hz | [t−1,t]，30Hz |
| 影像tensor | [B,2,3,180,320] | [B,2,3,180,320] |
| state tensor | [B,2,10] | [B,2,10] |
| action tensor | [B,16,10] | [B,16,10] |
| 位置／姿態語意 | BASE絕對TCP | BASE絕對TCP |

每步state為實測TCP位置3＋rotation6D 6＋夾爪總開口1，不再是6個joint。
每步action為目標TCP位置3＋rotation6D 6＋夾爪總開口1。
rotation6D依UMI row convention取旋轉矩陣前兩列，decode時Gram–Schmidt正交化，再轉XYZW quaternion。
控制器仍收8維絕對TCP pose/opening；模型介面10維與控制器8維是明確分開的層。

## 官方模型適配

ACT仍使用官方Git DETRVAE／Transformer／ResNet18。兩個時間點透過共享backbone編碼，
用既有多影像feature拼接流程供給Transformer，新增時間索引embedding區分舊／新幀；
state依時間順序展平為20維輸入官方proprio projection。沒有丟棄前一幀，也沒有把兩幀平均。
前一幀影像改變會改變ACT預測，已用真實資料GPU測試確認。
DP仍使用官方DiffusionUnetImagePolicy／MultiImageObsEncoder／ConditionalUnet1D，history2、state10、action10。
官方ACT修改可從third_party/patches/act_yam.patch重建；舊單幀checkpoint分支保留相容。

## 學習資料與正規化

`dataset_pose_v3.PoseDataset` 是既有V2檔案的學習視圖，不修改producer或原始HDF5。
實測pose讀obs/ee_pose_base，非peg GT、非命令pose。RGB原檔保留640×360，loader用bilinear縮至320×180，
不crop、不扭曲16:9比例；兩模型完全共用此流程。推論使用相同bilinear設定。
ACT以Train standard normalization，DP以Train minmax normalization；新PoseNormalizer對state與action各10維重新fit，
只計Train有效T筆，不含terminal T+1或padding。不能沿用舊joint7／quaternion8統計。
PolicyInference會按normalization schema載入V3，保存raw model pose10，再轉控制器pose8。

## 執行版本

- 舊run `temp/deferred/policy_pilot_c0p50_seed0_20261113_001` 已安全停止並保存ACT step132474、DP step60050；未刪checkpoint。
- 新run `outputs/policy_pose_v3_c0p50_seed0_20261113_001`：GPU1並行ACT與DP，seed0、100epochs、batch4。
- config：configs/act_pose_v3.json、configs/dp_pose_v3.json；entry：train_pose_policy.py。
- 訓練仍固定原Train15／Val16成功示範，不隨收錄增加；新representation重新訓練，不冒充從舊權重續訓。
- GPU0的中央初姿態／warning-only全網格收錄繼續，沒有為改影像與state重收原始資料。
- tools/monitor_jobs.py --watch預設看新run；仍顯示的rollout preview明確標成舊版checkpoint，不能當新V3成功率。

兩模型已用全尺寸真實資料通過2步初訓＋續訓至第4步；checkpoint轉控制器8維與單位quaternion另行驗證。
新介面只是接通與訓練啟動，不代表已完成100epochs或新版本閉迴路成功率評估。

驗證產物：outputs/reports/pose_v3_validation_001.json（真實GPU checkpoint推論／10→8動作解碼）；
完整測試紀錄為temp/test_logs/pose_v3_unit_final_002.log。
