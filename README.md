# DSO585 — H&M Conversational Recommender System

以大型語言模型作為對話介面、背後接兩階段推薦引擎（候選召回 + LightGBM 排序）的對話式推薦系統。
資料來源為 Kaggle「H&M Personalized Fashion Recommendations」。

## 環境需求

- Python 3.10 以上
- 套件：`duckdb`、`pandas`、`numpy`、`scipy`、`implicit`、`matplotlib`、`ipykernel`（見 `requirements.txt`）
- `implicit` 是召回階段的 ALS 用的，只有 `recall.als()` 會 import 它
- `lightgbm`、`xgboost`、`catboost` 是排序比較（`ranking_compare.py`）用的；macOS 上 LightGBM 需要先 `brew install libomp`
- `sentence-transformers` 是語意搜尋用的；`anthropic` 是對話層（`agent.py`）呼叫 Claude 用的

裝在虛擬環境裡，不要裝到全域 Python：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

之後每次開新的終端機，都要先 `source .venv/bin/activate` 才能跑 `main.py`。
在 VS Code 裡開終端機會自動啟用，不用手動打。

## 資料準備

**資料不放在這個 repo 裡，要放在 repo 的外面。** 原始檔 3.7 GB，超過 GitHub 單檔
100 MB 的上限，而且 Kaggle 競賽資料僅授權學術與競賽用途，不可公開散布。

到 <https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data>
下載 `articles.csv`、`customers.csv`、`transactions_train.csv`，然後照這個結構擺：

```
DSO585/                 ← 外層資料夾，名字隨意
├── data/               ← 三個 CSV 放這裡，與 repo 並排
└── <clone 下來的 repo>/ ← main.py 在這裡
```

指令大致如下：

```bash
mkdir DSO585 && cd DSO585
git clone git@github.com:ChiaChunHung/hm-conversational-recommender.git
mkdir data          # 三個 CSV 放進這裡
cd hm-conversational-recommender
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py build
```

這是 private repo，要先被加為 collaborator 才能 clone。網址是 SSH 格式，
需要先把你的公鑰加到 GitHub（`ssh -T git@github.com` 回覆 Hi 你的帳號就是設好了）。

### 為什麼一定要放在外面

放在 repo 外面，git 物理上看不到它，**不可能**誤傳。放在裡面就只能靠 `.gitignore`
擋，而且 `git clean -xdf`（很常見的「清乾淨重來」指令）會刪掉所有被 ignore 的檔案，
一個指令就讓 3.7 GB 資料蒸發，得重載一次。

程式會在啟動時檢查，資料缺檔或放錯位置都會直接停下來並告訴你怎麼修。

## 程式結構

| 檔案 | 作用 |
|---|---|
| `main.py` | 入口。只做命令列分派，實際工作在模組裡：`setup` 一次建好全部資料、`check` 跑自動檢查、`chat` 對話、`build` 轉檔 |
| `dataset.py` | 共用資料層：路徑、型別、時間邊界、DuckDB 連線 |
| `prepare.py` | CSV → Parquet 轉檔 |
| `evaluate.py` | 評估層：MAP@12 打分、答案卷、召回撈中率、B0 / B1 基準線 |
| `recall.py` | 第一階段候選召回：回購、分群熱門、共購、ALS 四源 + 候選池組裝 |
| `recall_cv.py` | 召回參數的四折 cross-validation（採用規則）與各源名額的 recall–budget 曲線 |
| `recall_checks.py` | 召回的自動檢查：資料洩漏測試、ALS 可重現性 |
| `ranking_compare.py` | 第二階段排序比較：LightGBM / XGBoost / CatBoost + 名次融合，四週滾動驗證；特徵、採用規則與結果見檔頭 |
| `recommend.py` | 推薦路徑 `recommend(顧客, 條件)`：給一位顧客回傳前 12 件與推薦理由。先 `train`、`build` 事先算好表（存在 repo 外的 `data/serving/`，約 1.6 GB），`demo` 試查、`check` 做一致性與延遲檢查 |
| `filters.py` | 硬性條件的共用表格（品牌線、類別、顏色、排除顏色、價位上限、價格帶）與價格表的規則，推薦路徑和三個查詢工具共用 |
| `query_tools.py` | 查詢路徑的 `search_catalog`（條件 + 名稱關鍵字）與 `get_item_details`（細節與同款其他顏色），`search`、`details` 試查 |
| `semantic.py` | 查詢路徑的 `semantic_search`：一句描述找意思最接近的商品。先 `build` 建商品向量（存在 repo 外的 `data/semantic/`） |
| `eval_semantic.py` | 語意檢索的 W8 驗收：情境查詢的相關率 |
| `ranking.py` | 只有說明、沒有程式：召回為了排序而那樣設計的理由，以及排序這一層不該做的事 |
| `agent.py` | 對話層：Claude Haiku 5.5 + 五個工具（recommend / semantic_search / search_catalog / similar_items / get_item_details，查詢類呼叫 `query_tools.py`、`semantic.py`），程式保存對話狀態，回覆經過 `fact_checker.py` 檢核。規格與驗收條件見 `docs/agent_spec.md`。`selftest` 不需金鑰；`chat`、`once`、`bdd`、`scenarios`、`eval-routing` 需要 `.env` 裡的 `ANTHROPIC_API_KEY` |
| `fact_checker.py` | 事實檢核器：LLM 回覆裡的商品編號、數字、比較級、價格帶、款式說法都要有出處，沒過的先自動修、再重寫、最後刪句子；另有幻覺率統計 |
| `fact_checker_checks.py` | `fact_checker.py` 的自動檢查（27 項，不需要資料與金鑰） |
| `eval/` | 對話層評估資料：`routing_cases.jsonl`（60 句分流與條件標註）、`routing_holdout.jsonl`（40 句保留題）、`scenarios.json`（14 段多輪劇本）、`bdd_cases.json`（LLM 行為的驗收條件） |
| `eda.ipynb` | 資料探索：推導建模共識（附錄 A 統計、缺失值規格、基準線） |

`main.py` 註冊了 `setup`、`check`、`chat`、`build` 四個指令（見下面「從零開始」）。各模組自己的
細部指令（例如 `recommend.py demo`）直接用 `python <檔名>.py` 執行，用法寫在各檔開頭；
`evaluate.py`、`recall.py` 只供 import。

**`recall.py` 的模組 docstring 是這個專案最長的一份說明**，裡面有【名詞對照】
（撈中率、MAP@12、2.5% 目標分別是什麼、屬於哪一階段）和【待解決】（目前的瓶頸
與決議）。要動召回或排序之前先讀那兩節。

## 執行

先確認虛擬環境已啟用（提示字元開頭有 `(.venv)`），否則先執行 `source .venv/bin/activate`。

### 從零開始

裝好套件、放好資料（上面兩節）之後：

```bash
python main.py setup                  # 從原始 CSV 一路建到可以對話，做過的步驟會跳過
python main.py check                  # 跑所有不需要 API 金鑰的自動檢查，最後列總結
cp .env.example .env                  # 填入 ANTHROPIC_API_KEY（.env 不會進版控）
python main.py chat --customer demo   # 跟購物助理對話；不加 --customer 就是訪客
```

`setup` 依序做六步：轉檔 → 候選池（訓練週 09-09）→ 排序模型 → 推薦用的表（「今天」= 09-23）
→ 一致性檢查用的表（09-09）→ 商品語意向量。每一步各開一個程式跑，印出的指令就是你自己也能
單獨重跑的那一行；中途失敗會停下，修好再跑一次 `setup` 就從失敗那步接著做。最久的是候選池和
第一次建語意向量（要下載模型）。

`setup` 只看檔案在不在、不看新舊：改了 `recommend.py` 或 `filters.py` 的價格規則後，要自己重跑
`python recommend.py build`（見下面「推薦與查詢工具」）。

### 轉檔

```bash
python main.py build
```

第一次執行會把三份 CSV 轉成 Parquet，存在 `data/parquet/`，約 2 秒。
之後重跑會自動跳過已存在的檔案。轉出來的檔案不進版控，刪掉重跑即可。

| 指令 | 作用 |
|---|---|
| `python main.py build` | 需要時轉檔 |
| `python main.py build --rebuild` | 強制重新轉檔 |

### 資料探索

轉檔完成後開 `eda.ipynb`，Run All 即可。輸出包含可直接貼回提案附錄 A 的
Markdown 表格，以及年齡分布、價格分布、月交易量、長尾集中度四張圖。

首次開啟時 VS Code 右上角要選 `.venv` 的 Python 直譯器。

所有聚合都在 SQL 裡完成，只把小結果交給 Python 畫圖 ——
3178 萬筆明細若整包拉進 pandas 會吃掉約 6.2 GB。

輸出是一張 Markdown 表格，19 項資料探索統計，可直接貼進報告。

### 推薦與查詢工具

macOS 上 LightGBM 需要系統元件 libomp（`brew install libomp`，裝不進虛擬環境）。

```bash
python recommend.py train                        # 訓練排序模型（約 30 秒）
python recommend.py build                        # 建推薦用的表，「今天」= 2020-09-23（約 30 秒）
python recommend.py demo 顧客ID --where '{"product_type": "Dress", "price_max": 30}'
python semantic.py build                         # 建商品向量，第一次要幾分鐘
python semantic.py search "elegant midi dress in chiffon" --where '{"price_band": "low"}'
python query_tools.py search --where '{"product_type": "Sweater", "colour": "Red"}'
python query_tools.py details 0706016001
```

- `train` 要用 09-09 那一週的候選池 `data/candidates/cand_2020-09-09.parquet`，沒有的話先在 Python 裡
  跑 `recall.build(con, "2020-09-09", "2020-09-16", save=True)` 產生。
- **`recommend.py` 或 `filters.py` 的價格規則改過之後，要重跑 `build`**。舊的表跟新程式對不上時，
  `recommend()` 會直接報錯並告訴你要重建。
- `python recommend.py check`（一致性與延遲檢查）要比對 09-09 那一週，所以要先多建一份：
  `python recommend.py build --as-of 2020-09-09`。
- 條件的格式（品牌線、類別、顏色、價位上限、價格帶）見 `filters.py` 開頭，四個工具共用。

## 為什麼用 DuckDB 而不是 SQLite

我們做的都是「掃過三千萬筆算統計」這類分析型查詢，那是欄式資料庫的強項；
SQLite 是列式儲存，為「抓出或更新單筆」設計。而且 DuckDB 可以直接對 CSV / Parquet
下 SQL，不需要先把資料匯入，省掉一個在 3.5 GB 規模下會爆記憶體的步驟。
> **簡單來說：** DuckDB 讓我們能直接查詢 CSV/Parquet 檔案，
> 它只會在運算時分批讀取必要的資料進記憶體，不必像使用 Pandas / Polars 時那樣先把 3.5 GB 資料全數塞入 RAM；
> 也不必像 SQLite 需要先建立資料表並將 3.5 GB 資料完整匯入。這樣做可以節省時間也避免記憶體爆掉。

## 注意事項

- `article_id` 長得像 `0108775015`，有前導零。讀檔時必須指定為 `VARCHAR`，
  否則會被當成整數、前導零消失，之後 JOIN 會全部對不上而且不會報錯。
  `customer_id` 同理。程式裡的 `TABLES` 常數就是在處理這件事。
- API 金鑰一律放在 `.env`（已在 `.gitignore` 中排除），絕對不要寫進程式碼。

## 第一次 clone 後要做的事

除了建 venv、放資料之外，還要啟用 repo 內建的 git hook：

```bash
git config core.hooksPath .githooks
```

**只需做一次，但每次重新 clone 都要再做。** git 不會自動套用 repo 裡的 hook —— 那是刻意的
安全設計，否則光是 clone 別人的專案就會執行到裡面的腳本。

目前只有一個 hook：`pre-commit` 會擋下「提案兩份複本不一致」的 commit。
提案的正本在 vault 的 `proposals/`（在 repo 外面，進不了版控），repo 裡是複本；
兩份不會自己同步，最容易發生的是在 Obsidian 改完忘了同步過來。
沒有 vault 的人（例如只 clone repo 的組員）不受影響，hook 會自動略過。

要單次略過檢查用 `git commit --no-verify`。

## 協作方式

1. 開新分支再改：`git switch -c feature/你要做的事`
2. 推上去之前先確認清單：`git status`
3. 推上去後在 GitHub 開 Pull Request，請對方看過再合併
4. 拿最新版：`git switch main && git pull`
5. PR 合併後 GitHub 會自動刪掉那個分支；本機用 `git fetch --prune` 清掉已刪分支的紀錄

## 目前進度

| 週次 | 內容 | 狀態 |
|---|---|---|
| W3 | 執行提案 | 完成 |
| W4 | 資料管線、探索分析、評估框架、B0 / B1 基準線 | 完成（B0 0.00710、B1 0.00927，保留週）|
| W5 | 召回模組：四源 + 候選池組裝 + 撈中率 | 四源完成；ALS 兩種用法比較完成；四折 CV 與自動檢查完成；撈中率 30% 未達成 |
| W6–W7 | 排序模型、`recommend()` | 完成：保留週 MAP@12 LightGBM 0.0324（上線版）、三模型名次融合 0.0327；`recommend()` 延遲 p95 約 0.04 秒。FastAPI 端點未做 |
| W8 | 語意檢索與查詢工具 | 完成：`semantic_search`（改寫後相關率 90.0%，使用者人工抽查未做）、`search_catalog`、`get_item_details`、價格條件。向量用 DuckDB 逐件比對，沒有用 ChromaDB |
| W9 起 | 對話 LLM Agent、模擬對話評估、介面、人工評估 | 未開始 |

**已知限制：** `recommend()` 還沒用到語意檢索 —— 對話裡的情境詞（「婚禮要穿的」）目前
不影響推薦結果，只有硬性條件會。

W5 的驗收標準有兩條，**一條達成、一條沒有**：

1. 「保留週被召回的比例 ≥ 30%」—— 目前在驗證週是 19.2%。當時的決議是先做 W6 的排序模型，
   看它實際發揮到上限的幾成，再決定要不要放大候選池（理由見 `recall.py` 的【待解決】）。
   排序已經做完，但還沒回頭評估要不要放大候選池。
2. 「ALS 兩種用法完成比較」—— **達成**。第二種（顧客隱因子對全商品打分，
   `recall.als`）接在池子裡；第一種（商品隱因子算商品相似度，`recall.als_similar`）
   實作完成但刻意沒接進 `SOURCES`：它的邊際效率 0.0277%／候選（最好的設定 0.0308%）
   比四源裡最低的回購 0.0395% 還差，在「池子不放大」的前提下給它名額一定虧。
   完整比較表見 `recall.py` 的 `ALS_SIM_TOP_N` 註解。

保留週的數字封存中，只在 W5 收尾時量一次，所以這裡引的召回數字一律是驗證週。

