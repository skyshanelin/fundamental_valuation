# 資料處理程式導讀（階段 1–2）

目的：讓你讀懂目前資料處理每一段在做什麼、為什麼這樣寫，被問到時答得出來。
每節最後有「自我檢查」問題，答不出來就回去讀那個檔案。

## 0. 整體流程

```
FinMind API
  │  scripts/download.py ── fetch.py（下載、快取、額度控制）
  │                        universe.py（決定要抓哪些公司）
  ▼
data/raw/<dataset>/<stock_id>.parquet   一家公司一個檔，FinMind 原樣
  │  scripts/build_panel.py ── panel.py（總指揮）
  │        ├ statements.py   財報 long → 寬表、累計轉單季、TTM
  │        ├ calendar.py     財報季度 → 市值日
  │        ├ market_value.py 收盤價 × 股數
  │        └ revenue.py      月營收特徵
  ▼
data/processed/panel.parquet            一列 = 一家公司 × 一季（43,269 列）
  │  dataset.py（排除、時間切分、分 X / y）
  │  features.py（signed log → 補值 → 標準化、產業 one-hot）
  ▼
模型
```

## 1. `config.py`：共用設定

- 路徑常數：`RAW_DIR`、`PROCESSED_DIR`，所有模組都從這裡拿，不各自寫死路徑。
- `DATASETS`：FinMind dataset 名稱 → 本機資料夾名稱的對照。
- `get_token()`：從環境變數 `FINMIND_TOKEN` 讀 token；沒設定就報錯，錯誤訊息不印出 token。

**自我檢查**：為什麼 token 不寫在程式裡？

## 2. `universe.py`：決定研究哪些公司

`load_universe()` 依序：
1. 只留 `type == "twse"`（上市）且代號是 4 碼、不以 0 開頭（排除 ETF 0050 這類）。
2. 任何一列產業是「金融保險、ETF、存託憑證、創新板」的股票，**整檔**排除。
   金融業的資產負債表結構完全不同（存款是負債），和一般公司放一起會干擾模型。
3. 同一檔股票常有多列產業。先丟掉大類（「電子工業」），只剩大類的才保留；再取日期最新的一列（處理產業改名）。

結果：1,135 家，每家一個產業。

**自我檢查**：為什麼要排除金融業？為什麼每家只能留一個產業？

## 3. `fetch.py`：下載與續抓

| 函式 | 做什麼 | 關鍵設計 |
|---|---|---|
| `finmind_client` | 包裝 FinMind 套件 | 錯誤訊息中的 token 換成 `***`；額度錯誤轉成 `QuotaExceeded` |
| `fetch_stock` | 抓一家一個 dataset | 檔案已存在就不送請求（快取）；先寫 `.tmp` 再改名，中斷時不會留下半個檔被當成完成 |
| `RateLimiter` | 控制速度 | 用 `deque` 記錄最近一小時的請求時間，滿 550 次就睡到最舊一筆過期（滑動視窗） |
| `in_maintenance` | 週日 00–07 不抓 | FinMind 維護時段 |
| `fetch_universe` | 外圈公司、內圈 6 個 dataset | 撞額度或維護就整批停並記下剩下的；其他錯誤記到 `failed` 繼續 |

重跑時已有的檔案都會跳過，所以「中斷 → 重跑」就等於續抓。

**自我檢查**：如果沒有 `.tmp` 這一步，斷電時會發生什麼事？

## 4. `calendar.py`：預測時點（防洩漏第 1 條）

- `DEADLINES`：Q1 5/15、Q2 8/14、Q3 11/14、Q4 次年 3/31，都是法定公布截止日。
- `target_date()`：用 `searchsorted(..., side="right")` 找截止日**之後**的第一個交易日（截止日當天不算）。

為什麼重要：如果用季末（例如 3/31）的市值配 Q1 財報，那天財報還沒公布，等於讓模型看到未來的資訊。用截止日之後，保證財報一定已經公開。

**自我檢查**：`side="right"` 改成 `"left"` 會有什麼差別？

## 5. `statements.py`：財報整理成寬表

FinMind 的財報是 **long format**：一列 = 一家公司、一天、一個科目、一個數值。模型需要 **wide format**：一列 = 一家公司一季，每個科目一欄。

- `IS_ITEMS` / `BS_ITEMS` / `CF_ITEMS`：抽樣 215 家中 ≥ 90% 公司都有的科目，寫死成清單，避免冷門科目造成大量缺值。
- `to_wide(raw, prefix, items)`：
  1. 丟掉 `_per`（佔總資產百分比，和金額重複）。
  2. 日期月份 3/6/9/12 → 季度 1/2/3/4。
  3. `pivot_table` 把科目轉成欄，欄名加前綴 `is_` / `bs_` / `cf_`。
- `decumulate()`：**現金流量表是年初累計**（Q2 的數字 = 1–6 月合計），要轉單季：Q2 單季 = 累計 Q2 − 累計 Q1。前一季缺資料時填 NaN，不亂減。
- `add_ttm()`：近四季合計（Trailing Twelve Months），欄名加 `_ttm`；季度不連續時為 NaN。用來消除季節性。

損益表本來就是單季，只做 TTM；資產負債表是時點數字（某一天的存量），不做累計轉換也不做 TTM。

**自我檢查**：為什麼資產負債表不做 TTM？`decumulate` 為什麼要檢查「前一季是不是剛好 quarter − 1」？

## 6. `revenue.py`：月營收特徵

- 月營收在**次月 10 日**前公布。`revenue_series()` 為每個月算出公布日。
- `revenue_features()` 只用「公布日早於市值日」的月份（防洩漏），算三個特徵：
  - `rev_3m`：最近 3 個月合計
  - `rev_3m_yoy`：和去年同期 3 個月相比的成長率
  - `rev_12m`：最近 12 個月合計
- 最新可用月份離市值日超過 2 個月就全部給 NaN（資料太舊不可信）。
- 沒用 FinMind 的 `create_time`：實測 94% 缺值，有些還是事後重抓的日期。

**自我檢查**：如果用到市值日之後才公布的月營收，會造成什麼問題？

## 7. `market_value.py`：算出目標值

市值 = 收盤價 × 發行股數。

- `clean_shares()`：股數單日變動超過 ±50%、而且 60 筆內又回到原水準 ±5%，視為資料錯誤刪掉那段。（真正的減資不會變回去，所以會保留。）
- `implied_shares()`：備案股數 = 普通股股本 ÷ 面額 10 元。
- `shares_on()`：先用市值日前 30 天內最近一筆股權資料，沒有才用股本推算，並記錄來源 `shares_source`。
- `is_suspect()`：兩種股數差 2 倍以上就標記 `shares_suspect`（階段 2 決定排除）。
- `close_on()`：市值日沒成交就往前找 5 個交易日內的收盤價，否則 NaN。
- `validate()`：自算市值和 Yahoo 公布值的 log 誤差中位數 < 0.01 才算通過（實測 0.0000）。

**自我檢查**：為什麼股數有兩個來源？什麼情況會用到股本推算？

## 8. `panel.py`：把上面全部組起來

`build_stock()` 處理一家公司：
1. `stock_statements()`：三張財報各自轉寬表，以損益表的季度為主 `merge` 起來。
2. 每一季算 `target_date`；超出交易日曆的（還沒到的未來季度）丟掉。
3. 對每個市值日取收盤價、股數、營收特徵。

`build_panel()` 跑完所有公司後：
- 丟掉沒有收盤價或股數的列，數量記在 `report`。
- 算 `market_cap`、`log_market_cap`（主目標）、`log_pb`（延伸目標）。
- `close`、`shares`、`market_cap` 只用來算目標，**不當特徵**。
- `FORBIDDEN` 正規表示式：列出 PER、殖利率、price、close 等股價衍生欄位名稱，有測試確認它們不會出現在特徵裡（防洩漏第 3 條）。

`scripts/build_panel.py` 執行它，存 `panel.parquet`，並把丟掉幾列、缺值比例寫進 `build_report.txt`。

**自我檢查**：為什麼本益比不能當特徵？（提示：本益比 = 股價 ÷ EPS，而目標是股價 × 股數。）

## 9. `dataset.py`：切分（防洩漏第 2 條）

- `prepare()`：排除 `shares_suspect` 和缺目標值的列。
- `split()`：依**財報年度**切：≤ 2021 訓練、2022 驗證、≥ 2023 測試。不隨機切，因為隨機切會讓模型「看到未來年份」再去預測過去，分數會虛高。
- `get_xy()`：X = 產業 + 所有 `is_/bs_/cf_/rev_` 特徵；y = 目標欄。

**自我檢查**：如果隨機切分，同一家公司 2023Q1 在訓練集、2022Q4 在測試集，會有什麼問題？

## 10. `features.py`：模型前處理

`make_preprocessor()` 用 sklearn `ColumnTransformer` 對不同欄位做不同處理：

| 欄位 | 步驟 |
|---|---|
| 金額欄（大多數） | `signed_log` → 中位數補值（加缺值指示欄）→ 標準化 |
| 比率欄 `rev_3m_yoy` | 補值 → 標準化（不取 log） |
| `industry` | One-hot 編碼；沒看過的產業全部給 0 |

- `signed_log(x) = sign(x)·log(1+|x|)`：金額跨好幾個數量級，取 log 壓縮；用 sign 處理虧損等負數（一般 log 不能吃負數）。
- 補值中位數、標準化的平均與標準差都是 `fit` 時從資料學的，所以**只能用訓練集 fit**，再 `transform` 驗證和測試集。

**自我檢查**：如果用全部資料 fit `StandardScaler`，哪裡洩漏了？`add_indicator=True` 多出來的欄位代表什麼？

## 11. 測試對照

| 防線 | 測試 |
|---|---|
| 截止日對齊 | `tests/test_calendar.py`、`tests/test_panel.py::test_quarters_and_keys` |
| 月營收公布日 | `tests/test_revenue.py` |
| 時間切分 | `tests/test_dataset.py` |
| 不含股價衍生欄位 | `tests/test_panel.py::test_no_price_derived_features`、`tests/test_dataset.py` |
