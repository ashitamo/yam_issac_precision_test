# Absolute TCP action contract V2

主要入口為 `env_yam.CartesianYamEnv`，action schema 為
`base_absolute_tcp_pose_opening_v2`。舊 delta 入口明確保留為 `DeltaCartesianYamEnv`，兩種 shape 不互相猜測或自動轉換。

## 動作

每列 `[x,y,z,qx,qy,qz,qw,opening]`，shape `(num_envs,8)`。
位置為各機械臂 BASE frame 的絕對座標（m），姿態為絕對 XYZW quaternion，opening 是兩指總開口（m）。
不含 env world origin；不是相對當前 TCP 的增量。

輸入必須 finite，位置各軸在 ±2 m 軟體單位檢查範圍內，quaternion norm 與 1 差不超過 1e-3，
opening 在真實夾爪可用範圍內。quaternion norm 誤差大於 1e-6 時才正規化，
在 float32 單位誤差帶內保留原始位元，使 accepted action 再輸入保持一致；令絕對值最大分量為正以固定 q/-q 表示。
非法輸入直接拒絕；此位置範圍檢查不等於宣稱整個範圍都可達。

接受的 `action[:7]` 就是 `commanded_pose_base`。不讀取 measured pose 來相加，不積分 action。
Measured pose 只用在閉迴路 IK／追蹤中；requested、accepted target 和 measured state 分別記錄。

## 控制鏈

30 Hz 絕對 TCP setpoint → 每個 servo tick 的 native DLS IK → joint slew／joint limits → 絕對 joint targets → PhysX。
servo 支援240／120／60 Hz；預設240 Hz。重力補償依模型重新計算，每軸 drive 預算預留 FF，總預算仍≤10 Nm。
Arm PD 400/40，finger PD1000/17、每指1.5N不變。192/4為新共同位置／速度求解基線，插入5mm/s。
物理480Hz（每個240Hz servo tick兩個物理步），scene與peg啟用CCD，降低落底瞬間離散碰撞穿透。
Peg sleep／stabilization thresholds設0，讓微小對位修正持續參與動態求解。
較高迭代是數值精度設定，沒有將 position PD 改成 impedance 或增加馬達力量。
開爪以總開口 10 mm/s 漸進卸載，避免瞬間切至全開目標造成接觸擾動；成功與幾何門檻不變。
插入→開爪要求深度≥30mm、TCP到位、並符合原50µm接觸預算，
避免把允許的數值接觸（例如6µm）誤當成不能開爪；最後仍要求實際放開、孔內落底與穩定，整段超界歷史仍會拒絕驗收。

expert 的主要 `get_cartesian_actions()` 將已發出的 joint reference 經 FK 轉成絕對 TCP pose，附上絕對 opening。
精密對位的平移修正以量測peg-tip誤差為基礎，每次最多100µm；旋轉修正gain仍為0.2。
這是expert reference調整，不是提高arm PD或改動policy action語意。
舊 `get_delta_cartesian_actions()` 僅服務 V1 相容，不用於新收錄。

## Reset

**正式精密驗收採fresh-process reset**：`validate_absolute_tcp.py`不建立parent Kit app，
先等待收錄程序完整退出，再開全新程序播放同一組absolute TCP actions。
每個batch的CUDA、PhysX、USD、相機與controller生命週期都重新建立。
`--existing`唯讀驗證完整既有episodes，保留原summary與同程序失敗紀錄；新結果寫另一個output_dir。

以下是環境內reset，保留作操作與診斷；目前不宣稱其0.10mm回播已全通過。
`CartesianYamEnv.reset(reset_mode='simulation')` 為預設整批 reset。
首次場景已由 `sim.reset()` 載入，環境第一次 reset 恢復初始狀態；後續整批 reset 執行：

1. 官方 `SimulationContext.reset(soft=False)`，STOP／PLAY重新初始化物理 views。
2. 寫回 floating articulation 的 root pose／velocity（default root＋env origin）、robot q／dq、joint targets、effort buffers／limits、peg pose／velocity。
3. `sim.forward()`，清理任務歷史、terminal snapshots、IK與slew歷史。
4. Collector清理相機時間／frame快取與原生camera，再暖機；不以重啟程序冒充同程序reset。

simulation reset會影響全場景，不能拿來做單列局部reset。
局部或對照用途需明確使用 `reset_mode='state'`；這條路徑只恢復場景／控制狀態。
兩種reset都保留同一組成功門檻，重現性以實際報告判斷。
YAM雖有world fixed joint，PhysX仍回報floating root；不能因此略過root state重設。
`test_reset_inputs.py`以移動→官方reset後比較q、root、TCP、Jacobian及gravity，檢查第一筆控制輸入的初始化條件。

## 兩層回播

- **TCP**：按原policy時間戳播放accepted absolute actions，重新經過同一IK與限制。
- **Joint**：按servo時間戳播放原生8關節目標、6軸FF與drive limits，略過IK與FF重算。
  力矩預算仍驗證 `abs(FF)+drive_limit≤10Nm`，不把量測joint angle當command。

`test_replay_dataset.py --command_mode tcp|joint --reset_mode fresh|simulation|state`：
非fresh模式先執行一次原actions形成暖狀態，再使用指定reset重播。
回播使用原始相機時間點呼叫render／forward，於原觀測的物理時間點比較TCP，包含terminal中途子步。
原始失敗不會因回播成功被重標；來源指紋不一致會拒絕認證。

同一absolute TCP input可保證setpoint一致，不保證IK輸出一致；joint模式隔離該差異。
相同命令也不直接宣稱bitwise物理重現，必須驗證實際落底、接觸幾何與軌跡差。

## V1 相容界線

V1為7維 `[dp_BASE(3),drotvec_BASE(3),opening]`，明確經DeltaCartesianYamEnv解讀。
舊HDF5及其metadata不改寫，新收錄使用V2新目錄，詳見[資料schema](DATASET_SCHEMA_V2.md)。
