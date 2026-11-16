# 本機 Ubuntu / Isaac Lab 2.1 執行環境

此檔描述 `/workspace` 目前的 standalone Isaac Sim 環境；不是 Windows conda 配方。

- Ubuntu 22.04.5、RTX 4090 ×2、driver 550.144.03。
- `/isaac-sim`：Isaac Sim 4.5.0-rc.36+release.19112.f59b3005.gl，原生版本 API 回報 core 4.5.0。
- `/workspace/isaaclab`：VERSION 2.1.0、distribution 0.36.21；沒有 `.git`，不能聲稱已核對官方 commit 或 core diff。
- Python 3.10.15、Torch 2.5.1+cu118（沿用映像既有版本；未改裝 cu121）。
- 工作區 overlay `/workspace/yam_runtime21`：NumPy 1.26.4、SciPy 1.15.3、h5py 3.12.1、trimesh 4.6.8、Warp 1.8.1+cu11。

從專案根目錄執行：

```bash
./tools/python_lab21.sh -B -m unittest discover -s unit_test -p 'unittest_*.py' -q
./tools/python_lab21.sh -u run_environment.py --headless --device cuda:0 --max_steps 120 \
  --camera_snapshot outputs/new_camera/rgb.png --output_dir outputs/new_camera
```

`tools/setup_lab21_runtime.sh` 可在新的空 overlay 目錄重建安裝；不可覆蓋現有 overlay。
目前 launcher 預設使用 `/workspace/yam_runtime21`。overlay 不包含 Torch 或完整 Sim，依賴本機既有映像。
`tools/runtime_bootstrap/sitecustomize.py` 在 Kit 啟動前預載一致的科學套件，避免 Kit FastFinder 混載內建 SciPy 1.10.1 與 overlay 1.15.3。
直接停用 Kit FastFinder 會破壞此 standalone 安裝的 Isaac namespace 載入，不能作為修正。

GPU 小批程序請明確指定 device，並附加：

```bash
--kit_args='--/renderer/multiGpu/enabled=false'
```

此設定關閉單一程序的多 GPU 渲染；兩張卡仍需獨立程序及不同 data_dir。
同一卡不要同時開多個四相機程序；本次額外相機診斷曾因同卡併行顯存不足退出。

## 限制

這是可執行的隔離相容 overlay，**不是全映像 pip check 無衝突的 lockfile**。
原映像另有 RL、web、雲端及 SRL 套件，其相依檢查存在既有衝突／缺項；完整輸出保留於
`outputs/ubuntu_validation_20261112/pip_check.log`。沒有為了通過 pip check 安裝另一套 USD 或覆蓋原生 extension 二進位檔。
Pink IK、dex-retargeting 等本任務未使用的可選路徑未安裝／驗證。
無 DISPLAY，因此測試為 headless Vulkan；未宣稱此環境 GUI 已驗證。

原生測試以 JSON 的 passed／all_passed 和 manifest 為準，同時檢查 log 與程序退出；
Kit fast shutdown 可能在已印出例外後仍回傳 shell exit 0，不能只依賴 exit code。
