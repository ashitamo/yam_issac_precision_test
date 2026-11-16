# Absolute TCP RGB-D dataset V2

Schema `yam_absolute_tcp_rgbd_v2`；action schema `base_absolute_tcp_pose_opening_v2`。
T actions / T+1 observations，RGB-D與state時間嚴格對齊，沿用V1原始影像、privileged與terminal稽核。
主要欄位：

| 路徑 | Shape／內容 |
|---|---|
| `actions/tcp_pose_absolute` | T×8；實際接受的BASE xyz、XYZW quaternion、總opening |
| `actions/requested_tcp_pose_absolute` | T×8；正規化／符號一致化前的請求 |
| `commands/ee_target_base` | T×7；必須與accepted action前7欄一致 |
| `servo/joint_actions` | S×7；arm6 joint targets + total opening（舊診斷語意保留） |
| `servo/native_joint_position_targets` | S×8；實際arm6＋finger2關節目標 |
| `servo/feedforward_effort` | S×6；實際發出的arm FF（Nm） |
| `servo/drive_effort_limits` | S×6；預留FF後的drive預算（Nm） |
| `servo/command_timestamp_s` | S；控制輸入時間 |
| `servo/measured_joint_position` | S×6；追蹤量測，不能當command |
| `servo/start_index`, `servo/count` | T；各policy transition對應的servo切片 |
| `time/action_start_s`, `time/action_end_s` | T；終止transition可短於1/30s |
| `obs/ee_pose_base` | (T+1)×7；量測pose，與command分開 |

Metadata保存action schema、reset_mode、solver profile、完整控制／數值參數、robot config、初始狀態與來源指紋。
policy白名單維持RGB、q6、總開口；保存privileged不代表可提供給policy。

絕對action recorder會驗證accepted pose與command一致，並要求native targets、FF和drive limits齊全。
不要把V1 `actions/cartesian`（delta）改名為本格式；新檔不包含這個歧義欄位。
Legacy recorder僅為舊schema回歸相容保留，新的正式collector一律寫V2。

回播通過仍須同時滿足原始episode成功、實際任務成功、既有接觸門檻及TCP軌跡差門檻。
舊資料／原始失敗結果不覆寫；ACT／DP共用reader已由`dataset_v2.py`提供，模型training pipeline仍待實作。
分割、padding、Train-only normalization與用法見[SPLITS_AND_LOADER_V1.md](SPLITS_AND_LOADER_V1.md)。

正式驗收由`validate_absolute_tcp.py`以fresh-process reset執行，獨立結果寫output_dir的`result.json`及`fresh_tcp/result.json`。
結果按env_id／grid_id對齊原episode，核對來源及reset／command條件；同程序collector summary與獨立驗收結果分開保存。
因此原始任務成功但同程序回播失敗的summary仍保持false，不會因獨立回播通過而被覆寫。
