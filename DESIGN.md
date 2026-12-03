# DESIGN：用基本面資料預測台股公司市值

定案日期：2026-10-28　用途：機器學習期末專題　資料源：FinMind
README 與操作步驟見 `README.md`、`docs/SETUP.md`、`docs/REPRODUCE.md`。

## 1. 問題定義

- **主目標**：`log(市值)`，以表格迴歸處理。
- **延伸目標（保留）**：`log(P/B)`。程式的目標欄位要設計成可替換，之後不必大改就能切換。
- **預測時點**：每季財報「法定公布截止日」後的第一個交易日，取該日市值。

| 財報季度 | 公布截止日 | 對應市值日 |
|---|---|---|
| Q1 | 5/15 | 5/15 後第一個交易日 |
| Q2 | 8/14 | 8/14 後第一個交易日 |
| Q3 | 11/14 | 11/14 後第一個交易日 |
| Q4（年報） | 3/31（次年） | 3/31 後第一個交易日 |

這樣保證輸入用的財報在預測日一定已經公布，不會洩漏。

## 2. 資料範圍

- **公司**：只做上市（TWSE），排除金融保險業。範例跑通後再考慮加入上櫃。
- **期間**：2015 年至今（IFRS 之後，會計科目一致）。
- **規模估計**：實測 `load_universe()` 共 **1,135 家**（2026-10-29），× 約 47 季 ≈ 5 萬列。
- **創新板**：排除（2021 年才開板、季數少、交易量低）。
- **下市公司**：不另外從 `TaiwanStockDelisting` 補抓。但 1b 實測發現 `TaiwanStockInfo` 本身含部分已下市公司：1,135 家中 1,020 家在市、61 家在 2015 年後下市（資料到下市為止）、54 家 2015 年後完全無資料。倖存者偏差因此減輕但未消除，報告仍須註明。

## 3. 資料來源（FinMind）

| 用途 | dataset |
|---|---|
| 損益表 | `TaiwanStockFinancialStatements` |
| 資產負債表 | `TaiwanStockBalanceSheet` |
| 現金流量表 | `TaiwanStockCashFlowsStatement` |
| 月營收 | `TaiwanStockMonthRevenue` |
| 收盤價 | `TaiwanStockPrice` |
| 產業別、上市別 | `TaiwanStockInfo` |
| 發行股數 | `TaiwanStockShareholding`（`NumberOfSharesIssued`，免費可用，已驗證） |
| 官方市值 | `TaiwanStockMarketValue`（需付費會員，**不使用**） |
| 交易日曆 | `TaiwanStockTradingDate` |
| 下市公司 | `TaiwanStockDelisting` |

- 使用免費 token（約 600 次/小時），所有下載結果都存在本機快取，不重複抓。
- 正式資料管線用 FinMind Python 套件；FinMind MCP 只在對話中探索資料時使用。

## 4. 市值計算（Q5）

市值 = 收盤價 × 發行股數。股數依照下列優先順序取得：
1. `TaiwanStockMarketValue` 若能免費取用，直接使用官方市值。
2. 否則用 `TaiwanStockShareholding` 每日的發行股數 × 收盤價。
3. 再不行，用資產負債表的「普通股股本 ÷ 每股面額」推算。

**驗證規則（階段 1 必做）**：抽 10 家公司，把自算市值和證交所公布值比對。log 誤差中位數應小於 0.01（約 1%），否則回頭檢查股數來源。

**驗證結果（2026-11-05，通過）**：對照值取自 Yahoo 股市基本資料頁的「市值（百萬）」（以 2026-11-04 收盤價計），10 家 log 誤差中位數 **0.0000**。9 家完全一致；鴻海 0.0034，因 FinMind 股數（10/28）比 Yahoo 少 0.34%，推測 10/29 後有股數變動。

## 5. 模型（Q6：期末需三個以上不同模型）

| 角色 | 模型 | 類型 |
|---|---|---|
| Baseline 1 | 同產業 P/B 中位數 × 淨值 | 規則法 |
| Baseline 2 | 線性迴歸（OLS） | 線性 |
| 模型 A | LightGBM | Boosting 樹 |
| 模型 B | MLP（sklearn `MLPRegressor`，目標值標準化） | 神經網路 |
| 模型 C | KNN（sklearn `KNeighborsRegressor`） | Instance-based |

2026-11-06 依 §14 Q41 縮成三個模型（原本另有 Ridge / Lasso、Random Forest）。三個模型分屬三種不同的學習方式，滿足「三個以上」；兩個 baseline 是對照組，不算在內。

### 5.1 模型 B：基礎 ANN（2026-10-29 定案）

模型 B 是**作為比較用的基礎 ANN**（前饋式神經網路），目的在回答「最基本的神經網路和樹模型比起來如何」，刻意不做深、不做複雜架構。不使用 Hugging Face 預訓練模型，也不裝 PyTorch，只用 sklearn。

| 設定 | 值 | 原因 |
|---|---|---|
| 實作 | `sklearn.neural_network.MLPRegressor` | 不必另裝深度學習框架 |
| 前處理 | §14 Q34 的共用前處理（signed log、補值＋缺值指示、標準化、產業 one-hot），外層再包 `TransformedTargetRegressor(transformer=StandardScaler())` 把目標值 y 也標準化（2026-11-12 加入） | 神經網路不吃 NaN、對尺度敏感；補值與標準化只用訓練集 fit（§12.2）。y（log 市值）平均約 22.6、標準差 1.41，不標準化時輸出要先從 0 推到 22 附近，early stopping 又停得早，學不好。y 的平均與標準差也只在 fit 時從訓練資料算，不洩漏 |
| 隱藏層 | 調參範圍 `(64,)`、`(128,)`、`(64, 32)`、`(128, 64)`，另試三層 `(64, 32, 16)`、`(128, 64, 32)`；最佳 `(128, 64)` | 約 5 萬列資料，太深容易過擬合。三層沒有勝過兩層（三層最佳 0.419，兩層 0.409，差距在種子雜訊內），最終仍是兩層 |
| 激活函數 | `relu` | sklearn 預設，課本常見寫法 |
| 最佳化 | `adam`，`max_iter=500` | sklearn 預設 |
| 防過擬合 | `early_stopping=True`；L2 正則 `alpha` ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1}，最佳 0.1 | `early_stopping` 只從訓練年份切出內部驗證；`alpha` 與層數用 §6 的 2022 驗證集挑 |
| 亂數種子 | `random_state=42` | 重跑結果一致 |

- 預期在表格資料上輸給 LightGBM；報告中把這個結果當成觀察呈現。實測確實如此（§14.4：測試 RMSE MLP 0.533、LightGBM 0.476），但 MLP 勝過 OLS。
- **y 標準化的效果**（2026-11-12，`(64,)`，2022 驗證 RMSE）：`alpha` 0.01 由 0.615 → 0.421、0.1 由 0.595 → 0.424、1 由 0.629 → 0.441。未標準化的第一輪 6 組全部落在 0.615–0.635，輸給 OLS（0.524）。
- **種子雜訊**：初始權重與 early stopping 的內部切分是隨機的。`(128, 64)`、`alpha=0.1` 換 5 個種子，驗證 RMSE 在 0.403–0.443（平均 0.419）；各架構之間的差距大多落在這個範圍內，只有 `alpha` 的趨勢可信。
- **訓練曲線**（`models/mlp/curve.py`）：最佳參數訓練 47 個 epoch，內部驗證 R² 在第 36 個 epoch 最高（0.948）後停止並還原該輪權重。內部驗證由訓練年份隨機切出，比依時間切分的 2022 驗證（RMSE 0.409，R² 約 0.92）樂觀。
- 若課程規定要用 PyTorch / Keras 自行實作，需另裝 PyTorch（約 2–3 GB），並更新 §11。

## 6. 驗證與評估

- **時間切分**：2015–2021 訓練、2022 驗證（調參）、2023 至今測試。不做隨機切分。
- **指標**：log 尺度的 RMSE、MAE、R²，加上 MAPE；每個模型都要和 Baseline 1、2 對照。
- **分析**：permutation importance 或 SHAP 看特徵重要度；用殘差找出相對高估、低估的公司。

## 7. 資料處理規則

- 特徵不得包含股價衍生欄位（本益比、殖利率等），避免答案混進輸入。
- 負值（虧損）用 `sign(x)·log(1+|x|)` 轉換，或改用比率特徵。
- FinMind 的財報是 long format（每列一個科目），需要轉成「公司 × 季度」的寬表。

## 8. 實作階段

1. **階段 1：資料管線**（2026-11-05 完成）：下載、快取、轉寬表、對齊公布日、計算並驗證市值。細分為 1a 試抓與驗證、1b 全市場下載、1c 建 panel 與驗證市值，介面見 §12。
2. **階段 2：Baseline**：產業倍數法、OLS。介面見 §13。
3. **階段 3：模型**（2026-11-24 測試完成）：LightGBM、MLP、KNN，以驗證集調參。介面見 §14，結果見 §14.4。
4. **階段 4：分析與報告**：比較表、特徵重要度、殘差分析；有時間再做 `log(P/B)`。比較表已在階段 3 完成（§14.4），介面見 §15。

每個階段結束都停下回報。開始階段 1 之前，先列出模組介面與行為清單，確認後才寫程式。

## 9. 待驗證項目（2026-10-29 階段 1a 實測）

- [x] `TaiwanStockMarketValue` 免費會員能否取用 → **不能**（回應 "Your level is register"）。市值改用 §4 第 2 順位。
- [x] `TaiwanStockShareholding` 是否含發行股數、免費會員能否取用 → **可以**，`NumberOfSharesIssued` 為每日資料（2330 = 25,932,370,067 股）。
- [x] 免費 token 實際的額度與單次請求範圍 → 每小時 **600 次**；**不能**一次抓全市場某一天（同樣需付費），只能逐檔抓。

其他實測發現：
- 損益表（`TaiwanStockFinancialStatements`）是**單季**數字；現金流量表（`TaiwanStockCashFlowsStatement`）是**年初累計**，Q2–Q4 需減去前一季。
- `TaiwanStockInfo` 只有目前在市的股票（日期最早 2020-06-03），同一檔常有多列產業別（1,243 檔上市 4 碼中有 714 檔多列）。金融業的產業名稱是「**金融保險**」（不是「金融保險業」），另有 ETF、存託憑證、創新板，都要排除。
- `TaiwanStockDelisting` 可用：2015 年以來共 232 筆，但只有代號與名稱，沒有產業別與上市別，加回下市公司前需另外判斷是否屬於金融業、是否為上市公司。
- 市值驗證的對照值（§12.2）：官方市值需付費，所以由使用者從證交所網站手抄 10 筆。

## 10. 資料存放

```
data/
├─ raw/                         FinMind 原始下載快取
│  ├─ financial_statements/<stock_id>.parquet
│  ├─ balance_sheet/<stock_id>.parquet
│  ├─ cash_flows/<stock_id>.parquet
│  ├─ month_revenue/<stock_id>.parquet
│  ├─ price/<stock_id>.parquet
│  ├─ shareholding/<stock_id>.parquet
│  └─ stock_info.parquet
└─ processed/
   └─ panel.parquet             「公司 × 季度」寬表，模型只讀這份
```

- 一家公司一個檔；檔案存在就視為已下載，下載程式會跳過。中斷或碰到 API 額度上限後重跑，就能接著抓。
- 一律存 parquet（體積約 CSV 的 1/5–1/10，中文欄位不亂碼）。
- `data/` 列入 `.gitignore`。資料可以重抓，不進版控。
- `raw/` 保持 FinMind 原樣；清理與轉換都在產生 `panel.parquet` 時做。模型輸入只來自 `processed/`。

### 1b 下載結果（2026-11-02）

- 6 個 dataset 各 1,135 檔，0 失敗、0 殘留 `.tmp`。下載跨 10/28–11/02，各檔股價最晚日期不同（不影響，§1 的市值日都早於此）。
- 空檔（2015 年後無資料）：損益表 76、資產負債表 70、現金流量表 74、月營收 80、股價 54、股權 29，大多是 2015 年前就下市或停止交易的公司。**在市的 1,020 家中，三大財報與股權都沒有空檔**，最新財報都到 2026Q2 以上。
- 1c 要處理的資料問題：
  - **股權起始晚於股價**：197 家在市公司的 `NumberOfSharesIssued` 比股價晚 30 天以上才開始（例：1563 股價從 2015 年、股權從 2024-05），推測是由上櫃轉上市。這段期間股數改用 §4 第 3 順位（股本 ÷ 面額）。
  - **股權資料斷層**：幾乎每家都有約 13 天的空檔（農曆年休市），市值日取「當日或之前最近一筆」股數即可。
  - **發行股數單日變動超過 ±50%**：116 家，可能是減資、合併或資料錯誤，1c 需逐一判斷並納入市值驗證。

## 11. 容量估計（`data/raw/` 已於 2026-11-02 實測）

範圍：`load_universe()` 共 1,135 家，2015 年至今（約 47 季、2,879 個交易日）。

實測每家（2330 / 2317）：損益表 11 KB、資產負債表 36 KB、現金流量表 16 KB、月營收 7 KB、股價 110 KB、股權 85 KB，**合計約 266 KB**。股價與股權兩個每日資料佔 3/4。

| 項目 | 估計 |
|---|---|
| `data/raw/`（parquet） | **實測 232 MB**：股價 95、股權 69、資產負債表 31、現金流量表 17、損益表 13、月營收 9 MB；加入上櫃約再 +200 MB |
| 下載請求數 | 1,135 家 × 6 個 dataset ≈ 6,800 次，以每小時 550 次計約 **12.5 小時** |
| `data/processed/` | **實測 30.8 MB**（panel.parquet） |
| Python 虛擬環境 | 0.6–1 GB（pyarrow、scipy、shap+numba、jupyter 最大） |
| pip / uv 快取 | 300–600 MB，裝完可清除 |
| FinMind MCP（uvx 環境） | 約 100 MB |
| 模型檔 | 不存（§14 Q36），只存參數、預測值與分數 |
| 合計 | 約 1.5–2 GB，預留 3 GB（C 槽 2026-10-28 剩 89 GB） |

- 階段 1 先抓 2330 一家實測檔案大小，再乘上家數，用實測值更新本表。

## 12. 階段 1 介面（2026-10-28 定案）

### 12.1 結構與環境

```
src/fv/      config / fetch / universe / calendar / statements / revenue / market_value / panel
scripts/     download.py / build_panel.py / validate_mcap.py
tests/       pytest，全部用假資料，不連網
```

- 專案內 `.venv`。階段 1 只裝 `FinMind pandas pyarrow pytest`，模型套件到階段 2、3 再裝。安裝指令由使用者執行。
- 2026-11-10：相依套件列在 `pyproject.toml`，以 `pip install -e ".[dev]"` 安裝；`fv` 裝成可編輯套件，scripts 與 `models/*/run.py` 不再改 `sys.path`。

### 12.2 模組行為

| 模組 | 介面 | 行為 |
|---|---|---|
| config | `get_token()` | 從 `FINMIND_TOKEN` 讀取；未設定時報錯，訊息不含 token |
| fetch | `fetch_stock(dataset, stock_id, start, end) -> Path` | 檔案存在就跳過；先寫 `.tmp` 再改名；查無資料存空檔 |
| fetch | `fetch_all(dataset, stock_ids)` | 每小時 ≤ 550 次；撞額度上限就整批停止並回報進度；週日 00:00–07:00 不開始；log 不含 URL / token |
| universe | `load_universe()` | 上市（`type == "twse"`）、4 碼且不以 0 開頭；任一列產業別為「金融保險」「ETF」「存託憑證」「創新板股票」「創新版股票」的股票整檔排除；去重。下市公司不納入（報告註明倖存者偏差） |
| calendar | `target_date(year, quarter, trading_days)` | 截止日（§1）**之後**第一個交易日（截止日當天不算）；交易日來自 `TaiwanStockTradingDate`，備案用 2330 股價日期 |
| statements | `to_wide(raw_df)` | 依 `type` pivot；年初累計的科目轉單季；另產生 TTM 欄位；負值轉換不在這裡做 |
| revenue | `revenue_features(raw_df, target_date)` | 只用法定公布日（次月 10 日）早於 target_date 的月份；近 3 月合計與 YoY |
| market_value | `shares_on` / `market_cap` / `validate` | 股數依 §4 順序並記錄來源；驗證 log 誤差中位數 ≥ 0.01 即失敗 |
| panel | `build_panel()` | 一列一個「公司 × 季」；`close`、`shares` 只算目標用、不當特徵；目標欄位由 `TARGET_COLUMNS` 切換；缺值保留 NaN |

- 缺值補值放進模型 pipeline，只用訓練集 fit。
- 市值驗證的對照值：`TaiwanStockMarketValue` 免費可用就用它；否則由使用者從證交所網站手抄 10 筆到 `data/validation/twse_mcap.csv`。不爬證交所網站。

### 12.3 測試清單

1. 檔案已存在時 `fetch_stock` 不送請求
2. 額度錯誤時停止，不留 `.tmp` 或半成品
3. 空結果存成空檔，重跑跳過
4. `target_date` 四季各一例，含截止日遇假日、週末
5. 累計轉單季：Q1 不變，Q2 = 累計 Q2 − 累計 Q1
6. 月營收不用到 target_date 之後才公布的月份
7. panel 不含黑名單欄位（PER、殖利率等）
8. (stock_id, year, quarter) 唯一
9. token 不出現在 log 或例外訊息

### 12.4 子階段

- **1a**：只抓 2330 與少數幾家；完成 §9 三項驗證；實測檔案大小並回寫 §11。
- **1b**：全市場下載（1,135 家 × 6 個 dataset ≈ 6,800 次，約 12.5 小時，由使用者在背景執行，可分幾次）。介面見 §12.5。
- **1c**：轉寬表、建 panel、驗證市值。

每個子階段結束都停下回報。

### 12.5 1b 介面（2026-10-29 定案）

- `universe.load_universe(info_df)`：除 §12.2 的篩選外，每檔只留一列產業別：先去掉大類「電子工業」「化學生技醫療」（只有大類的股票保留大類），再取資料日期最新的一列（處理「觀光事業 → 觀光餐旅」這類改名）。
- `fetch.fetch_universe(client, stock_ids, datasets, ...)`：外圈逐檔股票、內圈 6 個 dataset，中途停下時已抓的公司資料完整。每次請求前檢查維護時段，進入就停止。非額度的錯誤記入 `FetchReport.failed` 後繼續。
- `scripts/download.py [--limit N]`：進度印在畫面並寫入 `data/raw/_download.log`；失敗項目寫入 `data/raw/_failures.csv`。結束碼 0 全部完成、2 因額度或維護停止、1 其他錯誤。重跑即續抓。

### 12.6 1c 介面（2026-11-05 定案）

- **特徵科目（Q17）**：只取抽樣中 ≥ 90% 公司都有的科目，清單寫死在 `statements.py`（損益表 14、資產負債表 31、現金流量表 19）。資產負債表丟掉 `_per`（佔總資產百分比）與重複的 `TotalLiabilitiesEquity`；現金流量表丟掉期初 / 期末現金餘額（是時點數字，不能拆單季）與重複的稅前淨利。損益表、現金流量表另加 `_ttm`（連續 4 季合計）。欄位前綴 `is_` / `bs_` / `cf_` / `rev_`。
- **月營收公布日（Q18，實作時修正）**：原定「有 `create_time` 用它，沒有用次月 10 日」。實測 `create_time` 有 94% 缺值，且部分是事後重抓的日期（晚了 600 多天），會誤把已公布的月份當成未公布。改為**一律用法定截止日（次月 10 日）**，和財報用法定截止日的做法一致。特徵：`rev_3m`、`rev_3m_yoy`、`rev_12m`；最新可用月份距市值日超過 2 個月時為 NaN。
- **發行股數（Q19）**：先清掉「單日變動超過 ±50%、60 筆內又回到原水準 ±5%」的區段；取市值日當天或之前 30 天內最近一筆，否則用最近一季「普通股股本 ÷ 10」，記錄於 `shares_source`。與股本推算值相差超過 2 倍時標記 `shares_suspect`，保留在 panel，階段 2 再決定是否排除。
- **收盤價（Q20）**：市值日無成交時往前找 5 個交易日內最近一筆，超過就丟掉這一列。
- **驗證（Q21）**：`scripts/validate_mcap.py` 第一次執行產生 `data/validation/twse_mcap.csv` 範本（10 家），使用者填入同一交易日的市值（百萬元）；程式用 FinMind 抓該日收盤價（10 次請求）算市值並比對。另對 panel 全部列比對「股權資料股數 / 股本推算股數」的分布。
- **季度範圍（Q22）**：2015Q1 起，到市值日不晚於交易日曆最後一天的季度為止；下市公司保留到最後一個有股價的季度。
- panel 只保留原始金額，負值轉換與補值放在模型 pipeline。`build_report.txt` 記錄每一步丟掉的列數與原因。

**1c 實測（2026-11-05）**：panel 43,269 列、1,056 家、100 個特徵，2015Q1–2026Q2，30.8 MB，建置約 80 秒。丟掉：76 家無損益表、629 列市值日前 5 個交易日無收盤價、30 列市值日超出交易日曆（已公布的 2026Q3）。股數改用股本 ÷ 10 共 1,103 列；`shares_suspect` 149 列（27 家）。自我檢查：41,915 列的股權股數與股本 ÷ 10 的 |log 差| 中位數 0.0000，超過 1% 的 4.9%、超過 2 倍的 0.36%。缺值最多的是 `cf_DecreaseInShortTermLoans_ttm`（52%）；`bs_RightOfUseAsset` 缺 28%（IFRS 16 自 2019 年才有）。

## 13. 階段 2 介面（2026-11-05 定案）

### 13.1 決定（Q23–Q30）

- **Q23 產業 P/B**：Baseline 1 的產業 log(P/B) 中位數只用訓練資料算，每個產業一個值，不用預測當季同業的股價，和 ML 模型同樣看不到當季價格。「同季同業中位數」只可放附錄當參考。
- **Q24 淨值**：用 `bs_EquityAttributableToOwnersOfParent`，缺值或 ≤ 0 時改用 `bs_Equity`。兩者都不能用時，預測訓練集 log 市值的中位數。未見過的產業改用全體 P/B 中位數。兩種 fallback 都記錄筆數。
- **Q25 OLS 特徵**：和階段 3 同一套（100 個財報 / 營收特徵 + `industry` one-hot），讓 OLS 和階段 3 模型的差距只來自模型本身。共線欄位交給 sklearn 的最小範數解，係數不解讀。
- **Q26 補值**：`SimpleImputer(strategy="median", add_indicator=True)`。
- **Q27 signed log**：所有特徵做 `sign(x)·log(1+|x|)`，只有 `rev_3m_yoy`（比率）保持原值。
- **Q28 `shares_suspect`**：從訓練與評估中排除（149 列），報告註明。缺目標值的列也排除。
- **Q29 重新訓練**：驗證集評估時只用 2015–2021 訓練；測試集評估時用 2015–2022 重新訓練。
- **Q30 防線**：pre-commit 跑 `ruff check` 與 `pytest -q`；新增真實資料的煙霧測試（沒有 `data/` 時 skip）。

### 13.2 模組

| 模組 | 介面 | 行為 |
|---|---|---|
| dataset | `load_panel()`、`prepare(panel, target)`、`split(df)`、`get_xy(df, target)` | `prepare` 排除 `shares_suspect` 與缺目標的列並回報筆數；`split` 依財報 `year` 切 train ≤ 2021 / val 2022 / test ≥ 2023；`get_xy` 的 X = 特徵欄 + `industry`，不含 `close`、`shares`、`market_cap`、`log_*` 等目標相關欄位 |
| features | `signed_log(x)`、`make_preprocessor(numeric_cols)` | `ColumnTransformer`：數值欄 signed log → 中位數補值＋缺值指示 → 標準化；`industry` one-hot（未見過的類別全 0）。只在 `Pipeline.fit` 時用訓練集 fit |
| baselines | `IndustryPB()` | sklearn 風格 `fit(X, y)` / `predict(X)`；log 預測 = 產業 log(P/B) 中位數 + log(淨值)；fallback 筆數存在 `fallback_` |
| models | `make_ols(X)` | `Pipeline([preprocessor, LinearRegression()])`；階段 3 的模型也放這裡 |
| evaluate | `metrics(y, y_pred)`、`metrics_by_year(df)` | log 尺度的 RMSE、MAE、R²；MAPE 在原始市值尺度 = 平均 \|exp(ŷ − y) − 1\| |
| scripts | `run_baselines.py` | 產出 `results/metrics_baselines_<target>.csv`（target、model、split、year、各指標、n）與 `results/predictions/<model>_<target>.parquet`（stock_id、year、quarter、split、y、y_pred）。predictions 不進 git |

### 13.3 測試清單

1. train / val / test 的 (year, quarter) 沒有交集，年份範圍正確
2. preprocessor 的補值中位數只來自訓練集；測試集缺值補成訓練集中位數
3. `signed_log` 的 0、正、負各一例，且單調遞增
4. `IndustryPB`：已知中位數時預測正確；未見過的產業、淨值 fallback 正確
5. `metrics`：完美預測 RMSE = 0、R² = 1；MAPE 手算對照
6. `get_xy` 的 X 不含目標相關欄位
7. 煙霧測試：真實 panel 抽樣跑完兩個 baseline，預測都是有限值

### 13.4 階段 2 實測（2026-11-05，目標 `log_mcap`）

排除 `shares_suspect` 149 列後：train 25,393、val 3,823、test 13,904 列。腳本約 5 秒。

| 模型 | 驗證 RMSE | 驗證 R² | 測試 RMSE | 測試 MAE | 測試 R² | 測試 MAPE |
|---|---|---|---|---|---|---|
| Baseline 1 產業 P/B | 0.607 | 0.815 | 0.712 | 0.528 | 0.763 | 0.452 |
| Baseline 2 OLS | 0.524 | 0.862 | 0.583 | 0.438 | 0.841 | 0.374 |

- 兩者的測試誤差都逐年變大（OLS RMSE：2023 0.54 → 2026 0.69）。特徵裡沒有大盤水準，模型無法反映整體估值的變化，階段 4 要討論。
- Baseline 1 的 fallback：測試集改用 `bs_Equity` 742 列、兩種淨值都不能用 13 列，沒有未見過的產業。
- 完整逐年結果在 `results/metrics_baselines_log_mcap.csv`。

## 14. 階段 3 介面（2026-11-05 定案）

### 14.1 決定（Q31–Q39）

- **Q31 調參**：`ParameterGrid` 逐組試，每組用 train（2015–2021）訓練、在 val（2022）算 RMSE，取最低者。
- **Q32 參數範圍**（2026-11-05 初版；2026-11-24 更新為實際調參結果，由使用者自行逐輪調整 `GRID`）：

| 模型 | 最後一輪的 `GRID` | 組數 | 最佳參數 | 驗證 RMSE |
|---|---|---|---|---|
| LightGBM | `n_estimators` ∈ {8000, 12000}；`learning_rate` = 0.1；`num_leaves` ∈ {7, 10}；`min_child_samples` = 10；`colsample_bytree` ∈ {0.5, 0.7, 1.0} | 12 | 12000 棵、`num_leaves=10`、`min_child_samples=10`、`colsample_bytree=0.5` | 0.3254 |
| MLP | `hidden_layer_sizes` ∈ {(64,), (64, 32), (64, 32, 16), (128,), (128, 64), (128, 64, 32)}；`alpha` ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1}；y 標準化（§5.1） | 30 | `(128, 64)`、`alpha=0.1` | 0.4093 |
| KNN | `n_neighbors` ∈ {3, 4, …, 10}；`weights` ∈ {uniform, distance} | 16 | `n_neighbors=6`、`distance` | 0.5362 |

  調參歷程（每輪覆蓋上一輪的 `tuning_<target>.csv`，前幾輪的數字記在這裡）：
  - **LightGBM**：第 1 輪 `learning_rate` 0.1、`n_estimators` {1000, 2000, 3000}、`num_leaves` {15, 31, 63}、`min_child_samples` {20, 50, 100}，最佳 0.3352（3000 棵、15 葉、20）。第 2 輪 `n_estimators` {3000, 5000, 8000}、`num_leaves` {7, 15}、`min_child_samples` {5, 10, 20}，最佳 0.3291（8000 棵、7 葉、10）；`min_child_samples` 5 / 10 / 20 只差 0.001。第 3 輪如上表。另以 12000 棵試 `subsample=0.8`、`reg_lambda=10`、`num_leaves=3`，都比較差。加入 `colsample_bytree` 後結果會隨種子變動，0.7 反而比 0.5 與 1.0 差，最後一輪的勝負差距（約 0.001）在雜訊內，故停止調參。
  - **MLP**：第 1 輪（y 未標準化）`hidden_layer_sizes` {(64,), (64, 32)}、`alpha` {1e-4, 1e-3, 1e-2}，最佳 0.6154；第 2 輪加入 y 標準化並擴大範圍，如上表。
  - **KNN**：第 1 輪 `n_neighbors` {5, 10, 20, 50}，最佳 5、`distance`（0.5373），K 越大越差；第 2 輪往小 K 加密，如上表。`distance` 在每個 K 都勝過 `uniform`。

- **Q33**：~~Ridge 與 Lasso 都做，同屬模型 A。~~ 被 Q41 取代。
- **Q34 前處理**：三種模型共用 §13 的前處理（signed log、補值＋缺值指示、標準化、產業 one-hot）。
- **Q35**：Boosting 樹用 LightGBM（Q41 後為模型 A）。
- **Q36**：不存模型檔，只存最佳參數、預測值與分數。LightGBM、MLP 設 `random_state=42`；LightGBM、KNN 用全部核心（`n_jobs=-1`）。
- **Q37 測試集只開一次**：先跑調參（只用 train / val），停下回報驗證集結果，確認後才跑測試；看過測試分數後不再調參。測試時用 2015–2022 重新訓練。
- **Q38**：階段 2 先 commit（`39011e6`）。
- **Q39**：在本機跑，不用 Colab。每個模型各一個資料夾；調參與測試由使用者自己在 VS Code 終端機執行。
- **Q40（2026-11-05 追加）**：加入 KNN（Q41 後為模型 C）（`KNeighborsRegressor`，instance-based），同樣共用前處理。意義是「用財報最像的公司當可比公司」，報告中與 Baseline 1（同產業）對照。已知限制：231 維的距離區分度差、鄰居常是同一家公司的過去季度、無法外推到訓練範圍外的規模。
  - 實測（2026-11-10，`models/knn/neighbors.py`，最佳參數 `n_neighbors=6`、`distance`，train 訓練、查 val 2022 共 3,823 筆）：第 1 近的鄰居是同一家公司 52.2%；6 個鄰居全是同一家 11.9%，平均 2.20 個是同一家。第 1 近是同一家的 1,997 筆 val RMSE 0.426，是別家的 1,826 筆 0.635（整體 0.536；Baseline 1 產業 P/B 0.607）。KNN 的分數主要來自同一家公司市值的延續性，而不是「財報相似的別家公司」；報告中要說明。
  - **PCA 降維**（2026-11-12，`models/knn/pca.py`，`distance`）：前處理後的 231 維降到 10 / 20 / 50 / 100 維，K ∈ {3, 6, 10}，全部比不降維差；最好的是 20 維、K=6（0.547，不降維 0.536）。降得越多，最近鄰是同一家公司的比例越低（100 維 47.8%、10 維 24.8%、5 維 17.9%），分數也越差。不採用。
  - **不做 log 與標準化**（2026-11-24 實驗，未採用）：原始金額下 K=6 驗證 RMSE 0.394，遠好於共用前處理的 0.536；但最近鄰是同一家公司的比例升到 83.1%，最近鄰是別家公司的筆數 RMSE 0.648，並沒有比較好。進步全部來自「認出同一家公司、取它過去的市值」，等於從鄰居的目標值間接用到過去的股價，偏離防線第三條的精神，也違反 Q34 的共用前處理，所以維持標準化，結果只寫進報告當分析。
- **Q41（2026-11-06）**：期末只需三個模型，改為 **A LightGBM、B MLP、C KNN**，移除 Ridge / Lasso 與 Random Forest（當時尚未跑調參，沒有結果被丟掉）。理由：
  - Ridge / Lasso 和 Baseline 2 的 OLS 用同一套特徵，只差正則化，預期分數接近 OLS，能討論的不多。
  - Random Forest 和 LightGBM 同屬樹的集成，只留一個；LightGBM 通常較準、較快。
  - MLP、KNN 都是課堂教過的，且學習方式不同（學一個函數 vs. 找相似樣本）；KNN 的「財報相似」可與 Baseline 1 的「同產業」對照。
  - 三者分屬 Boosting 樹、神經網路、instance-based 三種類型。

### 14.2 結構

```
models/
├─ lgbm/            模型 A（不叫 lightgbm，避免和套件同名）
├─ mlp/             模型 B
└─ knn/             模型 C
   ├─ model.py      GRID（參數範圍）、build(X, params)（Pipeline = 共用前處理 + 模型）
   ├─ run.py        python models/<資料夾>/run.py --stage tune|test [--target log_mcap]
   └─ results/      tuning_<target>.csv、best_params_<target>.json、metrics_<target>.csv、predictions/
```

分析用腳本（只用 train / val，讀 best_params，不覆蓋調參結果；2026-11-10 起陸續加入）：

| 檔案 | 輸出 | 內容 |
|---|---|---|
| `models/knn/neighbors.py` | `results/neighbors_<target>.csv` | 驗證集鄰居是同一家公司的比例與分組 RMSE（Q40） |
| `models/knn/pca.py` | `results/pca_<target>.csv` | PCA 降維 × K 的驗證 RMSE（Q40） |
| `models/lgbm/curve.py` | `results/curve_<target>.csv` | 訓練 / 驗證 RMSE 隨樹數變化 |
| `models/mlp/curve.py` | `results/curve_<target>.csv` | 每個 epoch 的訓練 loss 與內部驗證 R² |

| 模組 | 介面 | 行為 |
|---|---|---|
| `fv/models.py` | `make_pipeline(X, estimator)` | 共用前處理 + 模型；`make_ols` 改用它 |
| `fv/tuning.py` | `tune(build, grid, train, val, target)` | 回傳 (每組參數的驗證分數表, 最佳參數)；介面上拿不到測試集 |
| `fv/tuning.py` | `save_params` / `load_params` | JSON 存讀；list 轉回 tuple（MLP 隱藏層） |
| `fv/runner.py` | `run(model_module, folder, argv)` | 模型名稱取資料夾名。`tune`：寫 tuning 表與 best_params；`test`：讀 best_params（沒有就報錯），用 2015–2022 重新訓練、評估測試集一次，寫 metrics 與 predictions |
| `scripts/compare_models.py` | — | 合併 baseline 與三個模型資料夾的測試分數 → `results/comparison_<target>.csv` |

- `models/*/results/predictions/` 與 `models/*/tune.log` 不進 git；其餘結果檔進 git。

### 14.3 測試清單

1. 三種模型（LightGBM、MLP、KNN）都能在假資料上 fit / predict，輸出為有限值
2. `tune` 選出驗證 RMSE 最低的參數（已知答案的假資料）
3. `tune` 介面不含測試集；`test` 階段沒有 best_params 時報錯
4. 固定種子下 LightGBM、MLP 訓練兩次預測相同
5. best_params JSON 存讀不變（含 tuple）
6. 煙霧測試：真實 panel 抽樣，三種模型都跑得完

### 14.4 階段 3 實測（2026-11-24，目標 `log_mcap`）

最佳參數見 Q32。測試集用 2015–2022 重新訓練後只評估一次（Q37），之後不再調參。test 共 13,904 列（2023：3,885、2024：3,960、2025：4,035、2026 只有 Q1–Q2：2,024）。合併結果在 `results/comparison_log_mcap.csv`。

| 模型 | 驗證 RMSE | 測試 RMSE | 測試 MAE | 測試 R² | 測試 MAPE |
|---|---|---|---|---|---|
| **A LightGBM** | 0.325 | **0.476** | **0.343** | **0.894** | **0.288** |
| B MLP | 0.409 | 0.533 | 0.393 | 0.867 | 0.328 |
| Baseline 2 OLS | 0.524 | 0.583 | 0.438 | 0.841 | 0.374 |
| C KNN | 0.536 | 0.708 | 0.528 | 0.766 | 0.451 |
| Baseline 1 產業 P/B | 0.607 | 0.712 | 0.528 | 0.763 | 0.452 |

- 排名和驗證集大致相同：LightGBM > MLP > OLS > KNN ≈ 產業 P/B。
- 驗證到測試，調過參的模型退步較多（LightGBM +0.15、MLP +0.12、KNN +0.17），OLS 只 +0.06：參數針對 2022 挑選，複雜模型學到的部分規律在之後的年份不再成立。LightGBM 仍勝 OLS 0.11。

**逐年測試 RMSE**（離訓練資料越遠越差，概念漂移）：

| 年份 | LightGBM | MLP | OLS | KNN | 產業 P/B |
|---|---|---|---|---|---|
| 2023 | 0.376 | 0.451 | 0.541 | 0.600 | 0.648 |
| 2024 | 0.468 | 0.526 | 0.563 | 0.698 | 0.689 |
| 2025 | 0.486 | 0.543 | 0.581 | 0.747 | 0.720 |
| 2026（Q1–Q2） | 0.623 | 0.658 | 0.694 | 0.832 | 0.846 |

- KNN 退步最快：它主要靠同一家公司過去的市值（Q40），時間越久越過時。

**系統性低估**（預測 − 實際的平均，log 尺度；負值 = 低估）：

| 年份 | LightGBM | MLP | OLS | KNN | 產業 P/B |
|---|---|---|---|---|---|
| 2023 | −0.20 | −0.23 | −0.23 | −0.27 | −0.25 |
| 2024 | −0.25 | −0.27 | −0.25 | −0.31 | −0.29 |
| 2025 | −0.17 | −0.21 | −0.19 | −0.27 | −0.21 |
| 2026 | −0.17 | −0.20 | −0.17 | −0.27 | −0.25 |
| 整體 | −0.20 | −0.23 | −0.22 | −0.28 | −0.25 |

- 五個模型每一年都低估，平均約 0.2（市值少估約 18%–24%）；約 64%–69% 的測試列被低估。方向一致代表原因在資料而非模型：2023 年後市場給同樣基本面的估值倍數上升，只用財報學不到（§13.4 已預告）。
- 偏差平方約占測試 MSE 的 14%–19%。若扣掉測試集自身的平均偏差，LightGBM 的 RMSE 會是 0.432、OLS 0.542；這只用來說明偏差的份量，用到了測試集資訊，不能當成模型成績。
- 這也說明防線第三條的取捨：若放入股價衍生欄位，模型會「看到」市場情緒、分數變好，但就不再是預測基本面價值。報告中當成本專題方法的限制討論。
- **低估集中在電子相關產業**（LightGBM，測試筆數 ≥ 100 的產業）：電腦及週邊設備、資訊服務、電子零組件、半導體平均誤差約 −0.36 到 −0.39；油電燃氣、觀光餐旅、橡膠等少數產業反而略為高估。與 2023 年後電子股估值上升的方向一致。
- **大公司最難預測**：依實際市值分五等分，五個模型的測試 RMSE 都隨規模上升（LightGBM 最小 20% 為 0.356、最大 20% 為 0.632；KNN 與產業 P/B 在最大 20% 超過 1.0）。KNN 無法外推到訓練範圍外的規模（Q40），在大公司特別差。
- 報告圖表：`scripts/collect_figure_data.py` 把上述結果整理成 `data/figure_data.zip`，上傳到 Colab 執行 `notebooks/report_figures.ipynb` 產生 15 張圖（階段 4c 增為 20 張，見 §15.7）。

## 15. 階段 4 介面（2026-11-24 定案）

比較表已在階段 3 完成（`compare_models.py`、Colab 圖 1、2），階段 4 只做特徵重要度與殘差分析。

### 15.1 決定（Q42–Q48）

- **Q42 特徵重要度的方法**：以 LightGBM 內建 TreeSHAP（`predict(pred_contrib=True)`）為主，分組 permutation importance（打亂後 RMSE 增加量）為對照。查證：`.venv` 沒裝 `shap`，內建版不必另裝；測試集 13,904 列算一次約 26 秒，預測一次約 1.1 秒。
- **Q43 分組**：原始特徵間有 358 對相關係數 > 0.95（例如 `rev_12m` 與 `is_Revenue_ttm` 0.9997），逐欄 permutation 會低估重要度。分兩層：
  1. 欄位層：前處理後 231 欄（100 數值、100 缺值指示、31 產業）中，同一特徵的數值欄與缺值指示欄的 SHAP 相加，還原成 100 個原始特徵＋產業。
  2. 群組層，依前綴自動分 6 群：資產負債表（`bs_`）、損益表單季（`is_`，非 `_ttm`）、損益表近四季（`is_*_ttm`）、現金流（`cf_`）、月營收（`rev_`）、產業。permutation 以群為單位，同一群的欄位用同一個列順序一起打亂，保留群內的相關。
- **Q44 模型與資料**：只做 LightGBM。用 2015–2022 重新訓練（與測試階段相同，重訓約 14 秒，測試 RMSE 0.4763 與正式結果一致），在測試集上計算。這是解釋已定案的模型、不回頭調參，不違反 Q37。
- **Q45 殘差定義**：殘差 = 實際 − 預測（log）。正值 = 市場價格高於基本面估值（相對高估），負值 = 相對低估。與 §14.4 偏差表（預測 − 實際）方向相反，報告中統一並註明。
- **Q46 扣除同季偏差**：所有公司平均被低估約 0.2（§14.4），排名前先扣掉同季全體的平均殘差，讓排名反映個別公司而非大盤。用到測試集資訊，只用於分析，不當成模型成績。
- **Q47 殘差分析內容**：每家公司取扣除後的平均殘差（至少 8 季才列入；測試集 1,026 家、季數中位數 14），列出最被高估與最被低估各 20 家並附產業；計算殘差延續性（同公司相鄰季的自相關，查證時中位數約 0.51）。產業別與規模別已有 Colab 圖 6、7，不重做。
- **Q48 暫不做**：`log(P/B)`（需三個模型重新調參）與延伸實驗（估值誤差能否預測報酬，股價原始資料已到 2026-10-28）都先不做，4a、4b 完成後再決定。

### 15.2 介面

| 檔案 | 介面 | 行為 |
|---|---|---|
| `src/fv/analysis.py` | `feature_groups(names)` | 前處理後的欄名 → DataFrame（`column`、`feature` 原始特徵、`group` 群組） |
| | `shap_by_feature(contrib, names)` | `contrib` 為 `pred_contrib` 的輸出（最後一欄是基準值）；同一原始特徵 / 群組的欄位逐列相加後，回傳 (欄位層表, 群組層表)，各含平均 \|貢獻\|、平均貢獻（有正負）、占比 |
| | `group_permutation(model, X, y, groups, n_repeats, seed)` | `groups`：群組 → 原始欄位清單。整群用同一列順序打亂，回傳每群的 RMSE 增加量平均與標準差，以及基準 RMSE |
| | `relative_residuals(pred_df, min_quarters)` | （4b）殘差 = 實際 − 預測，扣同季平均後回傳 (逐列表, 公司表)；公司表含 `n_quarters`、`mean_rel_resid`、`mean_resid`、`autocorr`（同公司相鄰兩季，中間缺季不算相鄰）、`n_pairs`，pred_df 的其他欄（如公司名、產業）照抄；依 `mean_rel_resid` 由高估到低估排序 |
| `models/lgbm/importance.py` | 指令列 | 讀 best_params，用 2015–2022 重訓，在測試集算 SHAP 與分組 permutation（5 次、種子 42），輸出 `results/importance_<target>.csv`（欄位層）與 `results/importance_groups_<target>.csv`（群組層） |
| `scripts/residuals.py` | 指令列 | （4b）讀 LightGBM 的測試預測，輸出 `results/residuals_by_company_<target>.csv` |
| `scripts/collect_figure_data.py`、Colab 筆記本 | 擴充 | （4c）重要度長條圖、群組重要度、高估與低估公司表、殘差延續性 |

### 15.3 測試清單

1. `feature_groups`：數值欄與缺值指示欄對到同一原始特徵；產業欄歸產業群；`_ttm` 損益欄與單季損益欄分屬不同群；每一欄都恰好分到一群。
2. `shap_by_feature`：各原始特徵的平均貢獻加上基準值，等於平均預測（SHAP 可加性）；占比加總為 1。
3. `group_permutation`：已知答案的假資料上，打亂有用的那群 RMSE 增加最多、打亂無關的那群幾乎不變；固定種子結果可重現；不改動傳入的 X。
4. `relative_residuals`：殘差方向正確；扣除後每季平均為 0；季數不足的公司被排除。
5. 煙霧測試：真實 panel 抽樣跑完重要度與殘差分析。

### 15.4 子階段

- **4a 特徵重要度**：`feature_groups`、`shap_by_feature`、`group_permutation`、`models/lgbm/importance.py`。
- **4b 殘差分析**：`relative_residuals`、`scripts/residuals.py`。
- **4c 圖表**：擴充匯整腳本與 Colab 筆記本。

每個子階段結束停下回報。

### 15.5 階段 4a 實測（2026-11-24，LightGBM，測試集 13,904 列）

`models/lgbm/importance.py` 約 78 秒（重訓 15 秒、SHAP 25 秒、permutation 5 次 × 6 群 35 秒）。重訓後測試 RMSE 0.4763，與正式結果一致；SHAP 基準值 22.645。

| 群組 | 欄數 | SHAP 平均 \|貢獻\| | SHAP 占比 | 打亂後 RMSE 增加 |
|---|---|---|---|---|
| 資產負債表 | 31 | 0.680 | 50.5% | **+0.855** |
| 損益表（單季） | 14 | 0.256 | 19.0% | +0.100 |
| 損益表（近四季） | 14 | 0.165 | 12.3% | +0.090 |
| 現金流量表 | 38 | 0.102 | 7.6% | +0.082 |
| 產業 | 1 | 0.079 | 5.9% | +0.032 |
| 月營收 | 3 | 0.065 | 4.8% | +0.036 |

- 兩種方法的排名一致：資產負債表（規模）最重要，其次是損益表（獲利），現金流、產業、月營收較小。permutation 的標準差都在 0.006 以下，排名穩定。
- 原始特徵 SHAP 前 5：`bs_Equity`（淨值，占 12.5%）、`is_GrossProfit`（單季毛利）、`bs_EquityAttributableToOwnersOfParent`（母公司淨值）、`is_OperatingIncome`（單季營業利益）、`industry`。前 15 名中 7 個來自資產負債表。
- 解讀：模型主要依「有多少資產（淨值）」與「多會賺錢（毛利、營業利益）」定價，符合財務估值邏輯；Baseline 1 只用淨值，LightGBM 多用了獲利與產業資訊，與兩者的分數差距（0.712 對 0.476）一致。
- 限制：打亂資產負債表時其他群不動，產生「淨值與獲利不相稱」的不真實組合，所以 +0.855 會誇大它的份量；SHAP 也會把重要度分給高度相關的欄位（例如兩種淨值）。兩者只用來排序群組，不解讀成精確的貢獻量。

### 15.6 階段 4b 實測（2026-11-24，LightGBM 測試預測）

`scripts/residuals.py` 不訓練模型，幾秒內完成；公司名稱與產業取自 `load_universe()`。測試集 1,026 家，季數 ≥ 8 的 993 家列入排名。

- **整體**：平均殘差（實際 − 預測）+0.201，即 §14.4 的系統性低估；扣掉同季平均後才排名。
- **延續性高**：相鄰兩季相對殘差的相關 **0.852**（12,805 對）；前半（2023Q1–2024Q3）與後半（2024Q4–2026Q2）的公司平均相對殘差相關 **0.733**。模型是持續看錯同一批公司，不是隨機出錯。各公司自身的自相關中位數 0.484（扣掉公司自己的平均後，季與季之間的波動也有延續）。
- **分散程度**：公司平均相對殘差標準差 0.335；|平均| > 0.5（約 1.65 倍）的公司 124 家。
- **相對高估前 20 名**（市場價格高於財報推估）以 AI 伺服器與電子供應鏈為主，例如散熱（奇鋐 +1.02、健策 +1.13、富世達）、PCB 與材料（台光電、金像電）、網通（智邦）、電源與重電（華城 +1.23、高力），另有麗臺、雷虎。符合「市場為財報尚未反映的成長預期付錢」。
- **相對低估前 20 名**中有 9 家是 `-KY`（海外註冊）公司。全體 82 家 KY 公司平均相對殘差 −0.17，其他公司 +0.01；最低估 100 家中有 24 家 KY（全體占比只有 8.3%），是一致的折價現象。其餘有景氣循環股（長榮航運、塑化）、生技（全福生技 −1.15）與控股公司。
- 解讀以假說呈現：殘差反映的是模型沒用到的資訊（成長預期、治理折價、景氣位置），不代表這些公司一定被錯估；能否預測之後的報酬屬於延伸實驗（Q48 暫不做）。
- 輸出：`results/residuals_by_company_log_mcap.csv`（993 列，含 `rank_overvalued`、公司名、產業、季數、相對殘差、原始殘差、自相關）。

### 15.7 階段 4c 圖表（2026-11-24）

- `scripts/collect_figure_data.py` 多收三張表：`lgbm_importance.csv`、`lgbm_importance_groups.csv`、`residuals_by_company.csv`；缺檔時提示先跑 `models/lgbm/importance.py` 或 `scripts/residuals.py`。
- `notebooks/report_figures.ipynb` 新增第六節（圖 16–20），共 20 張圖：
  - 圖 16：群組重要度，左 SHAP 占比、右分組 permutation 的 RMSE 增加量（附標準差）。
  - 圖 17：單一特徵 SHAP 前 15 名，顏色為所屬群組。
  - 圖 18：殘差延續性，左為相鄰兩季的相對殘差（相關 0.85），右為前後半段的公司平均（相關 0.73，993 家，與 `residuals.py` 相同的 ≥ 8 季條件）。
  - 圖 19：相對高估、低估各 15 家（公司代號、名稱、產業；需先執行中文字型那格）。
  - 圖 20：KY 公司與其他公司的相對殘差箱形圖（平均 −0.17 對 +0.01）。
- 本機以假的 `google.colab` 模組與 Windows 中文字型跑過整本筆記本，20 張圖都正常產生。
