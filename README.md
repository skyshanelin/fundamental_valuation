# 用基本面資料預測台股市值

> **English summary.** A machine-learning course project that predicts the log market cap of
> TWSE-listed companies (financials excluded) from quarterly financial statements and monthly revenue
> (FinMind data, 2015–2026Q2). Market cap is taken on the first trading day after each statutory
> filing deadline, so every input was public at prediction time. Two baselines (industry P/B, OLS)
> and three models (LightGBM, MLP, KNN) are tuned on 2022 and evaluated once on 2023–2026Q2.
> LightGBM is best (test RMSE 0.476 in log scale, R² 0.894).

機器學習期末專題。用台股上市公司（排除金融保險業）2015 年以來的**財報與月營收**，
預測公司在「財報公布截止日後第一個交易日」的 **log(市值)**，
比較 2 個 baseline（產業 P/B、OLS）與 3 個模型（LightGBM、MLP、KNN）。

## 防止資料洩漏的三條規則

1. **時點對齊**：財報只對齊到法定公布截止日之後第一個交易日的市值，保證預測時財報已公開。

   | 財報季度 | 公布截止日 | 市值日 |
   |---|---|---|
   | Q1 | 5/15 | 5/15 後第一個交易日 |
   | Q2 | 8/14 | 8/14 後第一個交易日 |
   | Q3 | 11/14 | 11/14 後第一個交易日 |
   | Q4（年報） | 次年 3/31 | 3/31 後第一個交易日 |

   月營收只用法定公布日（次月 10 日）早於市值日的月份。
2. **依時間切分**：訓練 2015–2021、驗證 2022、測試 2023–2026Q2；同一季只會出現在其中一份。
   測試集只在參數定案後評估一次。
3. **不用股價衍生欄位**：本益比、殖利率等由股價算出的欄位不當特徵。

三條都有對應的測試（`pytest`）。

## 資料

- 來源：[FinMind](https://finmindtrade.com/)（損益表、資產負債表、現金流量表、月營收、股價、發行股數）
- 範圍：1,135 檔上市股票（含 2015 年後下市的公司），整理後 43,269 列（公司 × 季）、100 個特徵
- 市值 = 收盤價 × 發行股數；抽 10 家與公開市值比對，log 誤差中位數 0.0000
- 本 repo **不附原始資料**，需自行用 FinMind token 下載（見 [docs/REPRODUCE.md](docs/REPRODUCE.md)）

## 結果

測試集 2023–2026Q2，共 13,904 列；數字為 log(市值) 尺度，MAPE 在原始市值尺度。

| 模型 | 驗證 RMSE | 測試 RMSE | 測試 MAE | 測試 R² | 測試 MAPE |
|---|---|---|---|---|---|
| **LightGBM** | 0.325 | **0.476** | **0.343** | **0.894** | **0.288** |
| MLP | 0.409 | 0.533 | 0.393 | 0.867 | 0.328 |
| Baseline：OLS | 0.524 | 0.583 | 0.438 | 0.841 | 0.374 |
| KNN | 0.536 | 0.708 | 0.528 | 0.766 | 0.451 |
| Baseline：產業 P/B | 0.607 | 0.712 | 0.528 | 0.763 | 0.452 |

主要觀察：

- **離訓練資料越遠越不準**：LightGBM 的測試 RMSE 從 2023 年的 0.376 升到 2026 年的 0.623。
- **五個模型每年都低估**，平均約 0.2（市值少估約 18%–24%），低估集中在電子相關產業，
  反映 2023 年後市場給同樣基本面更高的估值倍數，只用財報學不到。
- **特徵重要度**：資產負債表（淨值、規模）最重要，其次是損益表（毛利、營業利益）；
  現金流量、產業、月營收的貢獻較小（TreeSHAP 與分組 permutation 排名一致）。
- **KNN 主要靠同一家公司過去的市值**：驗證集中有 52% 的最近鄰是同一家公司的其他季度，
  不是「財報相似的別家公司」。
- **殘差有延續性**：被高估（市價高於財報推估）的多是 AI 伺服器與電子供應鏈，
  被低估的公司中 KY 股（海外註冊）比例偏高。

完整數字與分析見 [DESIGN.md](DESIGN.md) §14.4、§15。

## 目錄結構

```
src/fv/          資料管線與共用工具（下載、財報轉寬表、市值、panel、前處理、評估、調參）
scripts/         依序執行的命令列程式（下載、建 panel、baseline、比較、殘差、作圖資料）
models/          三個模型，各一個資料夾：model.py（參數範圍）、run.py（調參 / 測試）、results/
results/         baseline 分數、五個模型的比較表、殘差分析
notebooks/       報告圖表（在 Google Colab 執行）
tests/           pytest 測試，含三條防洩漏規則
data/            下載的原始資料與 panel（不進 git）
```

## 文件

| 文件 | 內容 |
|---|---|
| [docs/SETUP.md](docs/SETUP.md) | 環境安裝、FinMind token 設定、跑測試 |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | 從下載資料到產生報告圖表的完整步驟 |
| [DESIGN.md](DESIGN.md) | 所有設計決定與實測紀錄 |
| [docs/PROJECT_MAP.md](docs/PROJECT_MAP.md) | 每個檔案在做什麼、怎麼串起來 |
| [docs/DATA_PIPELINE_GUIDE.md](docs/DATA_PIPELINE_GUIDE.md) | 資料處理程式導讀 |

## 授權

程式碼以 [MIT License](LICENSE) 釋出。資料版權屬 FinMind 與原始資料提供者，本 repo 不重新散布原始資料。
