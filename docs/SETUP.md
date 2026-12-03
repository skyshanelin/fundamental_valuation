# 環境安裝

以下指令以 Windows PowerShell 為例，全部在**專案根目錄**執行。macOS / Linux 的差異寫在最後。

## 需要的東西

- Python 3.12 以上
- Git
- FinMind 帳號與 API token（免費註冊：<https://finmindtrade.com/>，登入後在使用者資訊頁可以看到 token）
- 磁碟空間約 2 GB（原始資料約 230 MB、panel 約 30 MB，其餘是 Python 套件）

## 步驟

### 1. 下載專案

```powershell
git clone https://github.com/skyshanelin/fundamental_valuation.git
```

```powershell
cd fundamental_valuation
```

成功：資料夾裡有 `README.md`、`src/`、`scripts/` 等。

### 2. 確認 Python 版本

```powershell
py -3.12 --version
```

成功：顯示 `Python 3.12.x`（或更新版本，例如 3.13 就把下一步的 `3.12` 改成 `3.13`）。
失敗（找不到版本）：到 <https://www.python.org/downloads/> 安裝，安裝時勾選「Add python.exe to PATH」。

### 3. 建立虛擬環境

```powershell
py -3.12 -m venv .venv
```

成功：多出 `.venv` 資料夾。這個資料夾已在 `.gitignore`，不會進 git。
想重來：刪掉 `.venv` 資料夾再執行一次。

### 4. 啟用虛擬環境

```powershell
.\.venv\Scripts\Activate.ps1
```

成功：提示字元前面出現 `(.venv)`。之後文件裡的 `python` 都是指這個環境的 Python。
每次開新的 PowerShell 視窗都要重新啟用。

失敗（出現「因為這個系統上已停用指令碼執行」）：可以不啟用，改用完整路徑執行，
也就是把之後所有指令的 `python` 換成 `.\.venv\Scripts\python.exe`。

### 5. 安裝套件

```powershell
python -m pip install -e ".[dev]"
```

成功：最後一行出現 `Successfully installed ... fundamental-valuation-0.1.0 ...`。
`-e` 是可編輯安裝：`scripts/`、`models/` 可以直接 `import fv`，改了 `src/fv/` 不必重裝。

### 6. 設定 FinMind token

token 只放在環境變數 `FINMIND_TOKEN`，不寫進任何檔案。下面先把 token 貼進變數 `$s`，指令裡不會出現 token 本身。

```powershell
$s = Read-Host "貼上 FinMind token"
```

```powershell
[Environment]::SetEnvironmentVariable("FINMIND_TOKEN", $s, "User"); $env:FINMIND_TOKEN = $s
```

第一段存成使用者層級的環境變數（以後開新視窗也有），第二段讓目前這個視窗立刻可用。

確認：

```powershell
python -c "import os; print('已設定' if os.environ.get('FINMIND_TOKEN') else '未設定')"
```

成功：印出 `已設定`。
要移除 token：

```powershell
[Environment]::SetEnvironmentVariable("FINMIND_TOKEN", $null, "User")
```

### 7. 跑測試

```powershell
python -m pytest -q
```

成功：最後一行是 `N passed`，可能另有幾個 `skipped`。
還沒下載資料時，用真實資料的測試（`tests/test_smoke_real_data.py`）會自動跳過，這是正常的。
測試不連網，也不需要 token。

### 8.（選用）commit 前自動檢查

```powershell
python -m pre_commit install
```

之後每次 `git commit` 都會先跑 `ruff` 與 `pytest`，沒過就不會 commit。
`.pre-commit-config.yaml` 裡的路徑是 Windows 寫法；其他系統要把 `.venv\Scripts\python.exe` 改成 `.venv/bin/python`。

## macOS / Linux

- 第 2、3 步改用 `python3.12 --version`、`python3.12 -m venv .venv`
- 第 4 步改用 `source .venv/bin/activate`
- 第 6 步改成在 `~/.zshrc` 或 `~/.bashrc` 加一行 `export FINMIND_TOKEN=...`，再重開終端機

## 下一步

照 [REPRODUCE.md](REPRODUCE.md) 下載資料並重跑整個流程。
