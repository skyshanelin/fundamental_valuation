# 專案地圖：fundamental_valuation（2026-11-08 盤點）

目的：一次看懂每個資料夾、每個檔案在做什麼，以及它們怎麼串起來。
各模組的細節與自我檢查問題見 `docs/DATA_PIPELINE_GUIDE.md`；所有設計決定的來源是 `DESIGN.md`。

## 0. 一句話說明這個專案

用台股上市公司（排除金融業）2015 年以來的**財報與月營收**，預測該公司在「財報公布截止日後第一個交易日」的 **log(市值)**。
比較 2 個 baseline（產業 P/B、OLS）與 3 個模型（LightGBM、MLP、KNN）。

## 1. 整體流程（資料怎麼流）

```
① 下載      scripts/download.py
            └ 用 fv/universe.py 決定抓哪 1,135 家，用 fv/fetch.py 逐家下載
            ▼
            data/raw/<資料種類>/<股票代號>.parquet       （FinMind 原樣，232 MB）
② 建 panel  scripts/build_panel.py
            └ fv/panel.py 指揮：statements（財報）、calendar（市值日）、
              market_value（市值）、revenue（月營收）
            ▼
            data/processed/panel.parquet                 （43,269 列 × 1,056 家 × 100 特徵）
③ 驗證市值  scripts/validate_mcap.py（和 Yahoo 市值比對，已通過）
④ Baseline  scripts/run_baselines.py
            └ fv/dataset（切分）→ fv/features（前處理）→ fv/baselines、fv/models → fv/evaluate
            ▼
            results/metrics_baselines_log_mcap.csv
⑤ 三個模型  models/<lgbm|mlp|knn>/run.py --stage tune → --stage test
            └ 共用 fv/runner.py、fv/tuning.py
            ▼
            models/<名稱>/results/       （目前還沒跑，資料夾不存在）
⑥ 總比較    scripts/compare_models.py → results/comparison_log_mcap.csv
```

## 2. 目前進度

| 階段 | 內容 | 狀態 |
|---|---|---|
| 1 資料管線 | 下載、建 panel、驗證市值 | 完成，已 commit（`a47417a`） |
| 2 Baseline | 產業 P/B、OLS | 完成，已 commit（`39011e6`）；測試 RMSE 0.712 / 0.583 |
| 3 模型 | LightGBM、MLP、KNN | **程式寫好但未 commit、尚未跑調參** |
| 4 分析報告 | 比較表、特徵重要度、殘差 | 未開始 |

## 3. 資料夾逐一說明

### 根目錄的文件

| 檔案 | 是什麼 | 要不要讀 |
|---|---|---|
| `DESIGN.md` | 所有設計決定（目標、切分、模型、參數範圍、實測數字） | **必讀**，寫報告的素材都在這 |
| `CLAUDE.md` | 給 Claude 的工作規則（防洩漏三條、FinMind 注意事項） | 看「資料洩漏防線」一段即可 |
| `docs/FEASIBILITY.md` | 開工前的可行性評估 | 歷史紀錄，可略 |
| `docs/RETRO_STAGE1.md` | 階段 1 的回顧（遇到的問題） | 可略 |
| `docs/EXTENSION_RETURN.md` | 延伸實驗草案：估值誤差能否預測報酬（未採用） | 可略 |
| `docs/NO_CODE_EVALUATION.md` | 「不寫程式能否完成」的評估 | 可略 |
| `pyproject.toml` | 相依套件清單（`pip install -e ".[dev]"`）與 pytest、ruff 設定 | 不用改 |
| `.pre-commit-config.yaml` | commit 前自動跑 `ruff` 和 `pytest` | 不用改 |
| `.gitignore` | `data/`、`.venv/`、預測檔不進 git | 不用改 |

### `src/fv/` —— 核心程式庫（被 scripts 和 models 呼叫，自己不會執行）

依資料流程的順序排列：

| 檔案 | 行數 | 做什麼 | 關鍵函式 |
|---|---|---|---|
| `config.py` | 27 | 路徑常數、6 種 FinMind 資料的資料夾名、從環境變數讀 token | `get_token()` |
| `universe.py` | 27 | 從股票清單篩出上市、4 碼、非金融的 1,135 家，每家只留一個產業別 | `load_universe()` |
| `fetch.py` | 145 | 下載並存檔；每小時 ≤ 550 次、撞額度就停、週日維護不抓、重跑會續抓 | `fetch_universe()`、`RateLimiter` |
| `calendar.py` | 28 | 財報季度 → 市值日（截止日 5/15、8/14、11/14、3/31 之後第一個交易日）**防洩漏 1** | `target_date()` |
| `statements.py` | 74 | 財報從「一列一個科目」轉成「一列一季」；現金流量表年初累計轉單季；算近四季合計（TTM） | `to_wide()`、`decumulate()`、`add_ttm()` |
| `revenue.py` | 47 | 月營收特徵（近 3 月、YoY、近 12 月），只用次月 10 日前已公布的月份 | `revenue_features()` |
| `market_value.py` | 85 | 市值 = 收盤價 × 股數；清掉股數異常跳動；股數缺時用股本 ÷ 10 | `shares_on()`、`close_on()`、`clean_shares()` |
| `panel.py` | 111 | 總指揮：把上面全部組成 panel；排除本益比等股價欄位 **防洩漏 3** | `build_panel()`、`FORBIDDEN` |
| `dataset.py` | 36 | 讀 panel、排除可疑列、依年份切 train ≤ 2021 / val 2022 / test ≥ 2023 **防洩漏 2**；分出 X、y | `split()`、`get_xy()` |
| `features.py` | 31 | 前處理：signed log → 中位數補值 → 標準化；產業 one-hot | `make_preprocessor()` |
| `baselines.py` | 37 | Baseline 1：產業 P/B 中位數 × 淨值 | `IndustryPB` |
| `models.py` | 19 | 前處理 + 任一模型包成 Pipeline；Baseline 2 OLS | `make_pipeline()`、`make_ols()` |
| `evaluate.py` | 22 | RMSE、MAE、R²、MAPE，整體與逐年 | `metrics()`、`metrics_by_year()` |
| `tuning.py` | 38 | 逐組參數用 train 訓練、val 打分，選 RMSE 最低（拿不到測試集） | `tune()` |
| `runner.py` | 63 | 三個模型共用的流程：`tune` 存最佳參數；`test` 用 2015–2022 重訓後測一次 | `run()` |

### `scripts/` —— 你實際執行的程式（按順序）

| 檔案 | 什麼時候用 | 連網？ |
|---|---|---|
| `probe_1a.py` | 階段 1a 一次性試抓（驗證 API 能抓什麼），已結束 | 是 |
| `download.py` | 全市場下載，可中斷後重跑續抓 | 是 |
| `build_panel.py` | 由 `data/raw/` 建出 panel（約 80 秒），並寫 `build_report.txt` | 否 |
| `validate_mcap.py` | 自算市值與手抄的對照值比對 | 是（10 次） |
| `run_baselines.py` | 跑兩個 baseline 並存分數 | 否 |
| `compare_models.py` | 階段 3 跑完後，合併所有模型的測試分數 | 否 |

### `models/` —— 階段 3 三個模型，各一個資料夾，結構相同

| 檔案 | 內容 |
|---|---|
| `<名稱>/model.py` | `GRID`（要試的參數）與 `build(X, params)`（共用前處理 + 該模型）；檔頭註解有模型原理 |
| `<名稱>/run.py` | 只有幾行：設定路徑後呼叫 `fv/runner.py` 的 `run()` |

- `lgbm/`：LightGBM，16 組參數
- `mlp/`：sklearn `MLPRegressor`，6 組
- `knn/`：`KNeighborsRegressor`，8 組

三個 `run.py` 幾乎一樣，真正的差別只在 `model.py`。

### `tests/` —— pytest 自動測試（全部用假資料，不連網）

| 檔案 | 檢查什麼 |
|---|---|
| `test_fetch.py` | 已下載的檔跳過、撞額度停止且不留半成品、重跑續抓、token 不外洩 |
| `test_universe.py` | 金融業整檔排除、只留 4 碼上市、產業取最新一列 |
| `test_calendar.py` | 四季的市值日（含遇假日） |
| `test_statements.py` | 寬表轉換、累計轉單季、TTM 需連續 4 季 |
| `test_revenue.py` | 不用到市值日後才公布的月營收 |
| `test_market_value.py` | 股數跳動清理、股數 fallback、停牌找收盤價 |
| `test_panel.py` | 季度與主鍵正確、**沒有股價衍生欄位** |
| `test_dataset.py` | **train / val / test 季度不重疊**、X 不含目標欄位 |
| `test_features.py` | 補值中位數只來自訓練集 |
| `test_baselines.py`、`test_evaluate.py` | baseline 與指標算對 |
| `test_models_stage3.py` | 三個模型能跑、固定種子可重現、調參選對、沒調參不能測試 |
| `test_smoke_real_data.py` | 有 `data/` 時用真實資料抽樣跑一遍 |

執行：`.\.venv\Scripts\python.exe -m pytest -q`

### 資料與結果（不進 git，可重新產生）

| 位置 | 內容 |
|---|---|
| `data/raw/` | 6 種資料 × 1,135 家的原始下載、`stock_info.parquet`、`trading_date.parquet`、`_download.log` |
| `data/probe/` | 1a 試抓結果 |
| `data/processed/panel.parquet` | 模型唯一的輸入 |
| `data/processed/build_report.txt` | 建 panel 時丟掉多少列、缺值比例 |
| `data/validation/twse_mcap.csv` | 市值驗證的對照值 |
| `results/` | Baseline 分數（進 git）與預測值（不進 git） |

### 可以忽略的資料夾

`.venv/`（Python 環境）、`.pytest_cache/`、`.ruff_cache/`、`__pycache__/`、`.git/`：都是工具自動產生的。

## 4. 建議閱讀順序

1. `DESIGN.md` §1、§6、§7：問題定義、切分、資料規則（15 分鐘）
2. 本檔 §1 流程圖
3. `src/fv/calendar.py` → `dataset.py` → `panel.py` 的 `FORBIDDEN`：三條防洩漏規則的實作
4. `statements.py` → `revenue.py` → `market_value.py` → `panel.py`：特徵與目標怎麼來
5. `features.py` → `models.py` → `models/*/model.py`：模型怎麼組
6. `tuning.py` → `runner.py`：調參與測試流程
7. 搭配 `docs/DATA_PIPELINE_GUIDE.md` 每節的自我檢查問題

## 5. 被問到時最該答得出來的三件事

1. **為什麼不會洩漏答案？** 市值日在財報法定截止日之後；切分依年份；特徵不含任何股價算出的欄位。
2. **目標怎麼算？** 收盤價 × 發行股數，取 log；股數優先用每日股權資料，缺時用股本 ÷ 10。
3. **模型怎麼比？** 同一套前處理、同一個 2022 驗證集調參、測試集只開一次，用 2015–2022 重訓。
