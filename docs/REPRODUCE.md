# 重現完整流程

從下載資料到產生報告圖表，依序共 9 步。開始前先完成 [SETUP.md](SETUP.md)：
虛擬環境已啟用（提示字元前有 `(.venv)`），且 `FINMIND_TOKEN` 已設定。
所有指令都在**專案根目錄**執行。

```
1 probe_1a.py ─ 2 download.py ─ 3 build_panel.py ─ (4 validate_mcap.py)
   │
   ├─ 5 run_baselines.py ──────────────┐
   ├─ 6 models/*/run.py tune → test ───┼─ 7 compare_models.py
   │                                    │
   └─ 8 分析：importance / residuals / curve / neighbors / pca
                                        └─ 9 collect_figure_data.py → Colab notebook
```

| 步驟 | 需要網路 | 大約時間 | 主要輸出 |
|---|---|---|---|
| 1 初次試抓 | 是（約 20 次請求） | 1 分鐘 | `data/raw/stock_info.parquet`、`data/probe/trading_date.parquet` |
| 2 全市場下載 | 是（約 6,800 次請求） | 約 12.5 小時，可分次 | `data/raw/<dataset>/<股票代號>.parquet` |
| 3 建 panel | 否 | 約 1–2 分鐘 | `data/processed/panel.parquet` |
| 4 市值驗證（選用） | 是（10 次請求） | 幾分鐘＋手動填表 | 畫面上的比對結果 |
| 5 Baseline | 否 | 幾秒到 1 分鐘 | `results/metrics_baselines_log_mcap.csv` |
| 6 三個模型 | 否 | 視電腦而定，LightGBM 最久 | `models/<模型>/results/` |
| 7 比較 | 否 | 幾秒 | `results/comparison_log_mcap.csv` |
| 8 分析 | 否 | 各約 1–2 分鐘 | `models/<模型>/results/`、`results/` |
| 9 圖表 | 否（Colab 需網路） | 幾分鐘 | `data/figure_data.zip`、20 張 PNG |

> **注意：結果不會和 repo 裡的完全相同。** 下載的結束日是執行當天，所以測試集會多出之後公布的季度；
> FinMind 也可能修正歷史資料。repo 裡的結果檔是 2026-11-24 跑的（資料到 2026Q2）。

## 1. 初次試抓（只需一次）

```powershell
python scripts/probe_1a.py
```

下載股票清單與交易日曆，順便檢查欄位格式。後面的步驟都需要這兩個檔案。
成功：畫面最後出現 `結果已存到 ...data\probe\probe_1a.txt`。
失敗（`環境變數 FINMIND_TOKEN 未設定`）：回到 [SETUP.md](SETUP.md) 第 6 步。

## 2. 全市場下載

建議先用 5 檔試跑：

```powershell
python scripts/download.py --limit 5
```

成功：最後一行類似 `本次完成 5 檔、已在快取 0 檔、失敗 0 項、剩下 0 檔`。

沒問題再下載全部：

```powershell
python scripts/download.py
```

- FinMind 免費額度約每小時 600 次，程式每小時最多送 550 次。撞到上限或遇到維護時段
  （每週日 00:00–07:00）會自動停止，結束碼為 2。**過一段時間重跑同一個指令就會接著抓**，
  已下載的檔案不會重抓。
- 中途按 Ctrl+C 中斷也沒關係，重跑即可續抓。
- 個別失敗的項目記在 `data/raw/_failures.csv`，重跑會自動重試。
- 進度與錯誤記錄在 `data/raw/_download.log`。
- 完成時 `剩下 0 檔`，`data/raw/` 約 230 MB。

## 3. 建 panel（公司 × 季寬表）

```powershell
python scripts/build_panel.py
```

不連網。把三大財報、月營收、股價、股數合併成一張表，每列是一家公司的一季，並算出市值日的市值。
成功：印出各原因丟掉的列數，最後是 `已存 ...data\processed\panel.parquet（N 秒）`。
2026-11 的資料約 43,000 列、1,056 家。

## 4.（選用）市值驗證

確認「收盤價 × 股數」算出的市值和公開市值一致。第一次執行：

```powershell
python scripts/validate_mcap.py
```

會產生 `data/validation/twse_mcap.csv` 範本（10 家公司），並檢查 panel 的股數是否合理。
把同一交易日的公開市值（百萬元，例如從證交所或 Yahoo 股市查）填進範本後，再執行一次同一個指令，
程式會抓該日收盤價算市值並比對。log 誤差中位數小於 0.01 就算通過。

## 5. Baseline

```powershell
python scripts/run_baselines.py
```

產業 P/B（同產業 P/B 中位數 × 淨值）與 OLS 線性迴歸。驗證集用 2015–2021 訓練；
測試集用 2015–2022 重新訓練。
成功：印出分數表，最後是 `已存 ...results\metrics_baselines_log_mcap.csv`。

## 6. 三個模型：先調參、再測試

每個模型都分兩段：`tune` 只用訓練集（2015–2021）與驗證集（2022）挑參數；
`test` 讀挑好的參數，用 2015–2022 重新訓練，在測試集（2023 起）評估一次。

```powershell
python models/lgbm/run.py --stage tune
```

```powershell
python models/lgbm/run.py --stage test
```

```powershell
python models/mlp/run.py --stage tune
```

```powershell
python models/mlp/run.py --stage test
```

```powershell
python models/knn/run.py --stage tune
```

```powershell
python models/knn/run.py --stage test
```

- `tune` 會先印出參數組數（LightGBM 12 組、MLP 30 組、KNN 16 組），結束時印出最佳參數與驗證 RMSE，
  並寫出 `results/tuning_log_mcap.csv`、`results/best_params_log_mcap.json`。
- `test` 寫出 `results/metrics_log_mcap.csv` 與 `results/predictions/`（預測檔不進 git）。
- 沒跑過 `tune` 就跑 `test` 會報錯，提示先調參。
- **測試集只在參數定案後看一次**；看完測試分數再回頭改參數，測試分數就不再可信。
- 參數範圍在各資料夾的 `model.py`（`GRID`）。
- 想跳過調參、直接用 repo 裡已挑好的參數，只跑 `--stage test` 即可。

## 7. 比較五個模型

```powershell
python scripts/compare_models.py
```

合併 baseline 與三個模型的測試分數，逐年列出。
成功：印出整體分數表，最後是 `已存 ...results\comparison_log_mcap.csv`。

## 8. 分析（報告用，順序不拘）

只解釋已定案的模型，不會改動調參結果。

| 指令 | 內容 | 前提 |
|---|---|---|
| `python models/lgbm/importance.py` | TreeSHAP 與分組 permutation 特徵重要度 | 第 6 步 LightGBM 的 `tune` |
| `python scripts/residuals.py` | 哪些公司被持續高估 / 低估 | 第 6 步 LightGBM 的 `test` |
| `python models/lgbm/curve.py` | LightGBM 學習曲線 | LightGBM 的 `tune` |
| `python models/mlp/curve.py` | MLP 訓練曲線 | MLP 的 `tune` |
| `python models/knn/neighbors.py` | KNN 鄰居是同一家公司的比例 | KNN 的 `tune` |
| `python models/knn/pca.py` | KNN 加 PCA 降維的比較 | 無 |

repo 已附各模型的 `best_params_log_mcap.json`，所以「`tune`」的前提不必自己跑也成立；
`residuals.py` 需要的測試預測檔不進 git，一定要先跑過 LightGBM 的 `--stage test`。

## 9. 報告圖表

先在本機把作圖要用的結果整理成一個 zip：

```powershell
python scripts/collect_figure_data.py
```

成功：產生 `data/figure_data.zip`。少了某個結果檔時會提示要先跑哪支程式。

接著在 [Google Colab](https://colab.research.google.com/) 開啟 `notebooks/report_figures.ipynb`
（檔案 → 上傳筆記本），然後：

1. 執行第一格，按「選擇檔案」上傳 `figure_data.zip`。
2. 依序執行後面各格。每張圖都會存成 PNG。
3. 最後一格把 20 張圖打包下載。

圖上文字用英文；有公司名稱的那張圖要先執行中文字型那一格。

## 換預測目標

所有程式都有 `--target` 參數，預設 `log_mcap`（log 市值）。panel 裡另有 `log_pb`（log 股價淨值比），
可以用 `--target log_pb` 走同一套流程；這個目標尚未調參，結果不在 repo 中。
