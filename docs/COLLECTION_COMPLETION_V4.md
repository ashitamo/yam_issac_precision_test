# 缺少位置補收 V4（2026-11-14）

使用者要求把未完成位置繼續收，失敗也重收。主管 `tools/complete_missing_collection.py`
只選沒有成功樣本的位置，不重跑整張grid。來源：原四公差manifest＋七個成功補收替換表。

啟動時有效覆蓋：1.00mm289、0.50mm289、0.25mm288、0.10mm92，共958個位置。
本次目標198位置：0.25mm r16_c15，以及0.10mm剩餘197點。
先前七個失敗grid已經有成功V4重收，直接納入覆蓋，不再重複。

## 執行與資料

- 主管狀態／每次嘗試：outputs/collection_completion_v4_20261114_001/status.json。
- 明確混合來源覆蓋索引：同目錄coverage_manifest.json。
- 新原始資料：data/collection_completion_v4_20261114_001/c0p25或c0p10/batch_*。
- 每批全新record_expert_data程序，最多4環境；中央初姿態、V4幾何警告／間隙自適應對位、LZF。
- GPU0先處理0.25mm最後一點，再加入0.10mm；GPU1持續處理0.10mm。
- 0.10mm可由兩GPU同時各4環境，worker各自獨立程序與檔案，不共享單一Isaac狀態。
- 每位置最多3次已稽核task嘗試；失敗回合不改標，新回合另存，選第一個成功回合作覆蓋。
- 基礎設施未完成另計，最多3次；達上限標failed_exhausted或blocked_infrastructure，不宣稱收齊。
- 每筆核對V2結構、時間戳、source與runtime；每個clearance的新補收contract一致。
- 全部舊成功／失敗／partial原檔都保留，沒有覆寫原manifest或成功標籤。

`accepted_grid_positions`是原成功＋已補收成功＋此次新成功的唯一位置覆蓋，
不是把失敗重試隱藏後宣稱單次成功率；所有新嘗試記在history，失敗總數另列attempt_failures。
coverage_manifest是顯式curation索引，尚不是舊單一來源loader的manifest；後續訓練需另建立混合來源版本。

## 穩定性與監控

原 `./tools/python_lab21.sh tools/monitor_jobs.py --watch` 已預設顯示本次補收，
同時列出四公差有效覆蓋、新成功數、失敗嘗試、每GPU當前位置及既有模型停止狀態。
NVML查詢失敗不讓主管退出：既有worker繼續監控，新launch等待telemetry恢復。
每新模擬器啟動要求GPU至少12000MiB可用；30GB磁碟保留及worst-case batch預檢。
producer、assets凍結，版本改變會請worker停止，不跨來源續寫。
主管支持--resume；仍活著的worker會驗證PID／命令／資料目錄再接手，已完成entry從summary與manifest併集發布。
建立主管目錄STOP_REQUESTED可讓兩worker收尾，沒有啟動或恢復模型訓練。
