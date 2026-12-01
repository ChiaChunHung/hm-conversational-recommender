"""
recommend()：給一位顧客與對話條件，回傳前 k 件推薦。提案 §2.2.2 的推薦路徑。

    python recommend.py train                      訓練並存下排序模型
    python recommend.py build [--as-of 日期]       事先算好召回與特徵需要的表（預設 2020-09-23）
    python recommend.py demo 顧客ID [--where JSON] 試一次推薦
    python recommend.py check                      一致性檢查（09-09）+ 延遲量測

    import recommend
    recommend.recommend("顧客ID", {"index_group": "Ladieswear", "colour_exclude": ["Black"]})


【跟離線評估的差別】

recall.build() 與 ranking_compare.py 一次處理「某一週的全部買家」，用來量分數。這裡
一次只處理一位顧客，所以把跟顧客無關、又很貴的東西在 build() 事先算好：

    分群熱門榜（四階）、共購夥伴表、ALS 的顧客與商品向量、商品特徵、熱銷榜（補位用）、
    按 customer_id 排序的交易表（單一顧客查歷史才快）

查詢時只做這位顧客的部分：撈四源候選 → 套對話條件 → 算特徵 → 模型打分 → 取前 k →
不足用熱銷榜補位。

**候選與特徵必須跟評估時一模一樣**，否則上線的結果不是評估過的那個系統。四源的規則
照抄 recall.py（常數直接引用），特徵照抄 ranking_compare.frame()。`check` 會在驗證週
09-09 把兩邊逐欄比對，有任何差異就不算通過。


【模型】

LightGBM LambdaRank，設定與 ranking_compare.py 相同（300 棵樹、學習率 0.05、63 葉、
同樣的負例抽樣、同樣的 28 個特徵）。訓練週用 09-09：那一週的候選池與特徵、09-09~09-15
的購買當標籤。這正是 ranking_compare.py 在保留週評估的那個設定（LightGBM 保留週
MAP@12 0.0324），所以這裡上線的就是那個被量過的模型。

只用 LightGBM，不做三模型名次融合：融合在保留週只多 0.0003，卻要多裝兩個套件、
多花兩倍打分時間。

**不用保留週 09-16 的標籤訓練**：那週是測試集，拿來訓練之後就再也沒有乾淨的測試資料。


【對話條件與補位】

條件用 filters.py 的固定表格（品牌線、大類、細類、顏色、排除顏色、價位上限、價格帶），
在打分之前篩掉不符合的候選（提案的條件門檻）。價格表 art_price 在 build() 時用同一個
as_of 建好，規則與查詢工具共用（見 filters.py），同一件商品在兩條路線顯示的價格一樣。

篩完不足 k 件時，用「近 14 天熱銷榜、同樣套用條件」補位，跳過重複（共識 §2 的
B0 補位，加上條件）。條件很窄、熱銷榜上找不到時，再從全目錄符合條件的商品裡依近 28 天
銷量補。全目錄都不夠 k 件時就回傳較少的件數，meta["note"] 會註明，讓 LLM 放寬條件或
追問，不硬湊不符合條件的商品。


【已知的限制】

- 語意檢索還沒接進來：情境詞（「婚禮」）目前不會影響候選，只有硬性條件會。
- 不在 customers 表裡的顧客 ID：沒有分群標籤，直接用全站熱銷榜（分群第 4 階）。
- 推薦理由只用工具算出來的事實（買過、同群熱銷名次、共購、口味相近），不讓 LLM 自己編。
"""

from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

import dataset
import filters
import ranking_compare
import recall

AS_OF = dataset.HOLD_END            # 2020-09-23：資料最後一天的隔天，也就是「今天」
TRAIN_WEEK = dataset.VAL_START      # 2020-09-09
SERVE_DIR = dataset.DATA_DIR / "serving"
MODEL_PATH = SERVE_DIR / "model.txt"
META_PATH = SERVE_DIR / "model.json"
POPULAR_N = 5000                    # 補位用熱銷榜保留幾名（套上條件後還要夠用）
SOURCES = [flag.removeprefix("from_") for flag in recall.SOURCES.values()]


def _db_path(as_of: str):
    return SERVE_DIR / f"serve_{as_of}.duckdb"


def _als_path(as_of: str):
    return SERVE_DIR / f"als_{as_of}.npz"


# ═══════════════════════════ 事先算好 ═══════════════════════════

def train() -> None:
    """訓練排序模型並存檔。設定與 ranking_compare.py 的 LightGBM 相同。"""
    import lightgbm as lgb

    con = dataset.connect()
    tr = ranking_compare.cached_frame(con, TRAIN_WEEK)
    rng = np.random.default_rng(ranking_compare.SEED)
    tr = tr[(tr.y == 1) | (rng.random(len(tr)) < ranking_compare.NEG_FRAC)]
    tr = tr[tr.groupby("customer_id").y.transform("max") == 1]
    feats = [c for c in tr.columns
             if c not in ("customer_id", "article_id", "y", *ranking_compare.NEW_FEATURES)]
    grp = tr.groupby("customer_id", sort=False).size().to_numpy()
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.05,
                       num_leaves=63, random_state=ranking_compare.SEED, verbose=-1)
    m.fit(tr[feats].astype("float32"), tr.y, group=grp)

    # product_group_name 在 cached_frame 裡被換成編號，查詢時要用同一張對照表
    names = sorted(con.execute("SELECT DISTINCT product_group_name FROM art").df()
                   ["product_group_name"].dropna())
    SERVE_DIR.mkdir(parents=True, exist_ok=True)
    m.booster_.save_model(str(MODEL_PATH))
    META_PATH.write_text(json.dumps({
        "features": feats, "train_week": TRAIN_WEEK,
        "product_group_codes": {n: i for i, n in enumerate(names)},
        "train_rows": int(len(tr)), "train_customers": int(len(grp)),
    }, ensure_ascii=False, indent=1))
    print(f"模型存到 {MODEL_PATH}：{len(feats)} 個特徵，訓練 {len(tr):,} 列 / {len(grp):,} 位顧客")


def build(as_of: str = AS_OF) -> None:
    """把 as_of 當「今天」，算好查詢時需要的表，存成一個 DuckDB 檔與一個 ALS 向量檔。"""
    assert not recall.EXPAND_COLOURS, "回購展開同款顏色還沒在這裡實作"
    t0 = time.time()
    SERVE_DIR.mkdir(parents=True, exist_ok=True)
    path = _db_path(as_of)
    if path.exists():
        path.unlink()
    con = dataset.connect()
    con.execute(f"ATTACH '{path}' AS srv")
    d = lambda days: dataset.pop_start_for(as_of, days)

    # 交易按顧客排序：查單一顧客的歷史時，DuckDB 可以跳過不相關的區塊
    con.execute(f"""
        CREATE TABLE srv.tx_c AS
        SELECT customer_id, article_id, t_dat, price FROM tx
        WHERE t_dat < '{as_of}' ORDER BY customer_id, t_dat""")
    con.execute("CREATE TABLE srv.art_c AS SELECT * FROM art_c")
    con.execute("""CREATE TABLE srv.art_raw AS
        SELECT article_id, product_group_name, index_group_no, product_type_no,
               colour_group_code, department_no FROM art""")
    con.execute("CREATE TABLE srv.cus_age AS SELECT customer_id, age FROM cus")
    dataset.build_segments(con, as_of)
    con.execute("CREATE TABLE srv.seg AS SELECT customer_id, ageband, ig FROM seg")

    # 分群熱門：四階各一份榜，規則同 recall.segment_popular
    start = d(recall.SEGMENT_DAYS)
    parts = []
    for n, keys in enumerate(recall.SEGMENT_LADDER):
        if keys:
            cols = ", ".join(keys)
            picked = ", ".join(f"s.{c}" for c in keys)
            age = "ageband" if "ageband" in keys else "NULL"
            ig = "ig" if "ig" in keys else "NULL"
            parts.append(f"""
                SELECT {n} AS tier, {age}::VARCHAR AS ageband, {ig}::VARCHAR AS ig,
                       article_id, share, rk FROM (
                    SELECT {cols}, article_id, n / sum(n) OVER (PARTITION BY {cols}) AS share,
                           row_number() OVER (PARTITION BY {cols} ORDER BY n DESC, article_id) AS rk
                    FROM (SELECT {picked}, t.article_id, count(*) AS n FROM tx t
                          JOIN seg s USING (customer_id)
                          WHERE t.t_dat >= '{start}' AND t.t_dat < '{as_of}' GROUP BY ALL))
                WHERE rk <= {recall.SEGMENT_TOP_N}""")
        else:
            parts.append(f"""
                SELECT {n}, NULL::VARCHAR, NULL::VARCHAR, article_id, share, rk FROM (
                    SELECT article_id, n / sum(n) OVER () AS share,
                           row_number() OVER (ORDER BY n DESC, article_id) AS rk
                    FROM (SELECT article_id, count(*) AS n FROM tx
                          WHERE t_dat >= '{start}' AND t_dat < '{as_of}' GROUP BY 1))
                WHERE rk <= {recall.SEGMENT_TOP_N}""")
    con.execute("CREATE TABLE srv.seg_rank AS " + " UNION ALL ".join(parts))

    # 共購：每件商品最強的 COOC_TOP_N 個夥伴，規則同 recall.cooccurrence（同一天算一籃）
    cstart = d(recall.COOC_WEEKS * 7)
    con.execute(f"""
        CREATE TABLE srv.cooc_top AS
        WITH basket AS (SELECT DISTINCT customer_id, t_dat, article_id FROM tx
                        WHERE t_dat >= '{cstart}' AND t_dat < '{as_of}'),
        cooc AS (SELECT a.article_id AS i, b.article_id AS j, count(*) AS n
                 FROM basket a JOIN basket b USING (customer_id, t_dat)
                 WHERE a.article_id <> b.article_id GROUP BY 1, 2)
        SELECT i, j, n FROM (
            SELECT i, j, n, row_number() OVER (PARTITION BY i ORDER BY n DESC, j) AS rk FROM cooc)
        WHERE rk <= {recall.COOC_TOP_N}""")

    # ALS：用 recall 自己的訓練函式，seed 與參數都相同，向量另外存檔
    model, _ = recall._als_fit(con, as_of, recall.ALS_WEEKS, recall.ALS_FACTORS, 42)
    con.execute("CREATE TABLE srv.als_users AS SELECT DISTINCT customer_id, ui FROM als_ix")
    items = con.execute("SELECT DISTINCT article_id, ai FROM als_ix ORDER BY ai").df()
    np.savez(_als_path(as_of), user=np.asarray(model.user_factors),
             item=np.asarray(model.item_factors), item_ids=items["article_id"].to_numpy())

    # 商品特徵：與 ranking_compare.frame() 的 item 相同
    con.execute(f"""
        CREATE TABLE srv.item_feat AS
        SELECT article_id,
               count(*) FILTER (WHERE t_dat >= '{d(7)}')  AS item_sales_7d,
               count(*) FILTER (WHERE t_dat >= '{d(14)}' AND t_dat < '{d(7)}') AS item_sales_prev7d,
               count(*) FILTER (WHERE t_dat >= '{d(28)}') AS item_sales_28d,
               count(DISTINCT customer_id) FILTER (WHERE t_dat >= '{d(7)}') AS item_buyers_7d,
               avg(price) FILTER (WHERE t_dat >= '{d(28)}') AS item_price_28d,
               date_diff('day', min(t_dat), DATE '{as_of}') AS item_age_days
        FROM tx WHERE t_dat < '{as_of}' GROUP BY 1""")

    # 顯示與價格條件用的價格、價格帶：規則在 filters.py，跟查詢工具同一份
    con.execute(f"CREATE TABLE srv.art_price AS {filters.price_sql(as_of)}")

    # 補位用熱銷榜：近 14 天，同 evaluate.top_k 的排序
    con.execute(f"""
        CREATE TABLE srv.popular AS
        SELECT article_id, n, rk FROM (
            SELECT article_id, count(*) AS n,
                   row_number() OVER (ORDER BY count(*) DESC, article_id) AS rk
            FROM tx WHERE t_dat >= '{dataset.pop_start_for(as_of)}' AND t_dat < '{as_of}'
            GROUP BY 1)
        WHERE rk <= {POPULAR_N}""")
    con.execute(f"CREATE TABLE srv.meta AS SELECT '{as_of}' AS as_of")
    con.execute("DETACH srv")
    print(f"{path.name} 建好（{path.stat().st_size / 1e6:.0f} MB，{time.time() - t0:.0f} 秒）")


# ═══════════════════════════ 查詢 ═══════════════════════════

@lru_cache(maxsize=None)
def _load(as_of: str):
    """載入一次就重用：DuckDB 連線、ALS 向量、模型。"""
    import lightgbm as lgb
    con = duckdb.connect(str(_db_path(as_of)), read_only=True)
    if not filters.has_price_table(con):
        raise RuntimeError(f"{_db_path(as_of).name} 是舊版，沒有價格表。請重跑："
                           f"python recommend.py build --as-of {as_of}")
    als = np.load(_als_path(as_of), allow_pickle=True)
    meta = json.loads(META_PATH.read_text())
    booster = lgb.Booster(model_file=str(MODEL_PATH))
    return con, als["user"], als["item"], als["item_ids"], booster, meta


def candidates(customer_id: str, as_of: str = AS_OF) -> pd.DataFrame:
    """這位顧客的四源候選，欄位與 recall.build() 的 cand 相同。"""
    con, user_f, item_f, item_ids, _, _ = _load(as_of)
    rows = []

    start = dataset.pop_start_for(as_of, recall.REPURCHASE_WEEKS * 7)
    rows.append(con.execute("""
        SELECT 'repurchase' AS src, article_id, count(DISTINCT t_dat)::DOUBLE AS score,
               row_number() OVER (ORDER BY max(t_dat) DESC, count(DISTINCT t_dat) DESC,
                                  article_id) AS rk
        FROM tx_c WHERE customer_id = ? AND t_dat >= ? AND t_dat < ? GROUP BY article_id""",
        [customer_id, start, as_of]).df())

    seg = con.execute("SELECT ageband, ig FROM seg WHERE customer_id = ?", [customer_id]).fetchone()
    labels = dict(zip(("ageband", "ig"), seg)) if seg else {}
    tier = len(recall.SEGMENT_LADDER) - 1
    for n, keys in enumerate(recall.SEGMENT_LADDER):
        if keys and labels and all(labels[c] != recall.SEGMENT_UNKNOWN[c] for c in keys):
            tier = n
            break
    keys = recall.SEGMENT_LADDER[tier]
    rows.append(con.execute(
        "SELECT 'segment' AS src, article_id, share::DOUBLE AS score, rk FROM seg_rank WHERE tier = ? "
        + "".join(f"AND {c} = ? " for c in keys), [tier] + [labels[c] for c in keys]).df())

    start = dataset.pop_start_for(as_of, recall.COOC_WEEKS * 7)
    rows.append(con.execute("""
        SELECT 'cooc' AS src, c.j AS article_id, sum(c.n)::DOUBLE AS score,
               row_number() OVER (ORDER BY sum(c.n) DESC, c.j) AS rk
        FROM (SELECT DISTINCT article_id FROM tx_c
              WHERE customer_id = ? AND t_dat >= ? AND t_dat < ?) b
        JOIN cooc_top c ON c.i = b.article_id GROUP BY c.j""",
        [customer_id, start, as_of]).df())

    u = con.execute("SELECT ui FROM als_users WHERE customer_id = ?", [customer_id]).fetchone()
    if u:
        # macOS 上 numpy 2 的 float32 矩陣乘法會誤報 overflow / divide by zero；
        # 實測向量與結果全是有限值，且與 float64 重算一致，所以關掉這個警告
        with np.errstate(all="ignore"):
            s = item_f @ user_f[u[0]]
        top = np.argsort(-s, kind="stable")[:recall.ALS_TOP_N]
        rows.append(pd.DataFrame({"src": "als", "article_id": item_ids[top],
                                  "score": s[top].astype("float64"),
                                  "rk": np.arange(1, len(top) + 1)}))

    long = pd.concat([r for r in rows if len(r)], ignore_index=True)
    out = pd.DataFrame({"article_id": long["article_id"].unique()}).set_index("article_id")
    for name in SOURCES:
        part = long[long.src == name].set_index("article_id")
        out[f"from_{name}"] = out.index.isin(part.index).astype("int32")
        out[f"score_{name}"] = part["score"].reindex(out.index)
        out[f"rank_{name}"] = part["rk"].reindex(out.index)
    out["n_sources"] = out[[f"from_{n}" for n in SOURCES]].sum(axis=1).astype("int32")
    out.attrs["tier"] = tier
    out.attrs["labels"] = labels
    return out.reset_index()


def features(customer_id: str, article_ids: list[str], as_of: str = AS_OF) -> pd.DataFrame:
    """排序特徵（不含候選池欄位）。規則同 ranking_compare.frame()。

    回傳的列照 article_ids 的順序排：補位靠這個順序決定名次。
    """
    con, *_ , meta = _load(as_of)
    df = con.execute(f"""
        WITH cand AS (SELECT unnest(?::VARCHAR[]) AS article_id),
        hist AS (SELECT * FROM tx_c WHERE customer_id = ? AND t_dat < '{as_of}'),
        cu AS (SELECT count(*) AS cust_n, avg(price) AS cust_avg_price,
                      date_diff('day', max(t_dat), DATE '{as_of}') AS days_since_last FROM hist),
        h AS (SELECT a.product_type_no, a.colour_group_code, a.department_no
              FROM hist JOIN art_raw a USING (article_id)),
        pt AS (SELECT product_type_no, count(*) AS n FROM h GROUP BY 1),
        co AS (SELECT colour_group_code, count(*) AS n FROM h GROUP BY 1),
        dp AS (SELECT department_no, count(*) AS n FROM h GROUP BY 1),
        same AS (SELECT article_id, date_diff('day', max(t_dat), DATE '{as_of}') AS days_since_bought_item
                 FROM hist GROUP BY 1)
        SELECT c.article_id,
               (SELECT age FROM cus_age WHERE customer_id = ?) AS age,
               coalesce(i.item_sales_7d, 0) AS item_sales_7d,
               coalesce(i.item_sales_28d, 0) AS item_sales_28d,
               (coalesce(i.item_sales_7d, 0) + 1.0) / (coalesce(i.item_sales_prev7d, 0) + 1.0) AS item_trend,
               coalesce(i.item_buyers_7d, 0) AS item_buyers_7d,
               i.item_price_28d, i.item_age_days,
               a.product_group_name, a.index_group_no,
               cu.days_since_last,
               coalesce(pt.n, 0) / nullif(cu.cust_n, 0) AS pref_product_type,
               coalesce(co.n, 0) / nullif(cu.cust_n, 0) AS pref_colour,
               coalesce(dp.n, 0) / nullif(cu.cust_n, 0) AS pref_department,
               i.item_price_28d / cu.cust_avg_price AS price_ratio,
               same.days_since_bought_item
        FROM cand c
        JOIN art_raw a USING (article_id)
        CROSS JOIN cu
        LEFT JOIN item_feat i USING (article_id)
        LEFT JOIN pt ON pt.product_type_no = a.product_type_no
        LEFT JOIN co ON co.colour_group_code = a.colour_group_code
        LEFT JOIN dp ON dp.department_no = a.department_no
        LEFT JOIN same USING (article_id)""",
        [list(article_ids), customer_id, customer_id]).df()
    df["product_group_name"] = df["product_group_name"].map(meta["product_group_codes"]).fillna(-1)
    # DuckDB 的 JOIN 不保證保留輸入順序（實測補位的 12 件會被打亂），照 article_ids 排回來
    order = {a: i for i, a in enumerate(article_ids)}
    return df.sort_values("article_id", key=lambda s: s.map(order), kind="stable",
                          ignore_index=True)


def _reason(r, labels: dict) -> str:
    """推薦理由只用算出來的事實，事實檢核器才查得到來源。"""
    out = []
    if r.get("from_repurchase") == 1:
        out.append(f"你 {int(r['days_since_bought_item'])} 天前買過這件")
    if r.get("from_segment") == 1:
        who = " × ".join(v for k, v in labels.items() if v != recall.SEGMENT_UNKNOWN.get(k)) or "全站"
        out.append(f"{who} 近 {recall.SEGMENT_DAYS} 天熱銷第 {int(r['rank_segment'])} 名")
    if r.get("from_cooc") == 1:
        out.append("常和你最近買的商品一起被購買")
    if r.get("from_als") == 1:
        out.append("和你口味相近的顧客也買了")
    return "；".join(out) or "符合條件的熱銷商品（補位）"


def recommend(customer_id: str, constraints: dict | None = None, k: int = 12,
              as_of: str = AS_OF) -> dict:
    """回傳 {"items": [前 k 件], "meta": {...}}。items 依推薦順序排列。"""
    t0 = time.time()
    con, *_, booster, meta = _load(as_of)
    cand = candidates(customer_id, as_of)
    tier, labels = cand.attrs["tier"], cand.attrs["labels"]
    n_cand = len(cand)

    # 條件門檻：在打分之前篩掉不符合的（提案 §2.2.2）
    conds, params = filters.to_sql(constraints, alias="a", con=con)
    if conds:
        keep = con.execute(
            "SELECT article_id FROM art_c a WHERE list_contains(?::VARCHAR[], a.article_id) AND "
            + " AND ".join(conds), [cand["article_id"].tolist()] + params).df()["article_id"]
        cand = cand[cand["article_id"].isin(set(keep))]

    items = cand.iloc[0:0]
    if len(cand):
        f = features(customer_id, cand["article_id"].tolist(), as_of)
        df = cand.merge(f, on="article_id", how="left")
        df["score"] = booster.predict(df[meta["features"]].astype("float32"))
        items = df.sort_values(["score", "article_id"], ascending=[False, True]).head(k)

    # 不足 k 件：近 14 天熱銷榜套同樣的條件補位
    pad = []
    if len(items) < k:
        where = (" AND " + " AND ".join(conds)) if conds else ""
        pad = con.execute(
            "SELECT p.article_id FROM popular p JOIN art_c a USING (article_id) "
            f"WHERE NOT list_contains(?::VARCHAR[], p.article_id){where} ORDER BY p.rk LIMIT ?",
            [items["article_id"].tolist()] + params + [k - len(items)]).df()["article_id"].tolist()
        # 條件很窄時，熱銷榜前 POPULAR_N 名裡可能一件都沒有（例：童裝 + 紅色 + 外套，全目錄
        # 有 82 件、榜上 0 件），改從全目錄裡符合條件的、依近 28 天銷量補
        if len(items) + len(pad) < k:
            pad += con.execute(
                "SELECT a.article_id FROM art_c a LEFT JOIN item_feat i USING (article_id) "
                f"WHERE NOT list_contains(?::VARCHAR[], a.article_id){where} "
                "ORDER BY coalesce(i.item_sales_28d, 0) DESC, coalesce(i.item_sales_7d, 0) DESC, "
                "a.article_id LIMIT ?",
                [items["article_id"].tolist() + pad] + params + [k - len(items) - len(pad)]
            ).df()["article_id"].tolist()
        if pad:
            items = pd.concat([items, features(customer_id, pad, as_of)], ignore_index=True)

    # 商品欄位與查詢工具（query_tools.py、semantic.py）同名；價格從 art_price 拿，兩條路線一致
    info = con.execute("""
        SELECT a.article_id, a.prod_name, a.product_type_name, a.product_group_name,
               a.perceived_colour_master_name, a.index_group_name, p.price, p.price_band
        FROM art_c a LEFT JOIN art_price p USING (article_id)
        WHERE list_contains(?::VARCHAR[], a.article_id)""", [items["article_id"].tolist()]).df().set_index("article_id")
    out = []
    for rank, r in enumerate(items.to_dict("records"), 1):
        a = info.loc[r["article_id"]]
        out.append({
            "rank": rank,
            "article_id": r["article_id"],
            "name": a["prod_name"],
            "product_type": a["product_type_name"],
            "product_group": a["product_group_name"],
            "colour": a["perceived_colour_master_name"],
            "index_group": a["index_group_name"],
            "approx_price": None if pd.isna(a["price"]) else float(a["price"]),
            "price_band": None if pd.isna(a["price_band"]) else a["price_band"],
            "sources": [s for s in SOURCES if r.get(f"from_{s}") == 1] or ["padding"],
            "reason": _reason(r, labels),
        })
    return {"items": out, "meta": {
        "customer_id": customer_id, "as_of": as_of, "constraints": constraints or {},
        "segment_tier": tier + 1, "candidates": n_cand, "after_constraints": len(cand),
        "padded": len(pad), "ms": round(1000 * (time.time() - t0)),
        # 少於 k 件代表全目錄符合條件的商品就這麼多：讓 LLM 放寬條件或追問，不要硬湊
        "note": None if len(out) >= k else f"全目錄只有 {len(out)} 件符合條件",
    }}


# ═══════════════════════════ 檢查 ═══════════════════════════

def _same(a: pd.Series, b: pd.Series, tol: float) -> bool:
    a, b = a.astype("float64").to_numpy(), b.astype("float64").to_numpy()
    both_nan = np.isnan(a) & np.isnan(b)
    return bool(np.all(both_nan | (np.abs(a - b) <= tol * np.maximum(1, np.abs(b)))))


def check_parity(as_of: str = TRAIN_WEEK, n: int = 300) -> bool:
    """在 09-09 把查詢路徑跟離線評估逐欄比對：候選（recall.build 存的 cand）與特徵
    （ranking_compare.cached_frame）。需要先 build(as_of="2020-09-09")。"""
    con = dataset.connect()
    cand_file = dataset.CAND_DIR / f"cand_{as_of}.parquet"
    frame_file = ranking_compare.CACHE_DIR / f"frame_{as_of}.parquet"
    ranking_compare.cached_frame(con, as_of)
    custs = con.execute(f"SELECT DISTINCT customer_id FROM '{cand_file}' "
                        f"ORDER BY hash(customer_id) LIMIT {n}").df()["customer_id"].tolist()
    meta = _load(as_of)[-1]
    feat_cols = [c for c in meta["features"] if not c.startswith(("from_", "score_", "rank_", "n_sources"))]
    cand_cols = [c for c in meta["features"] if c not in feat_cols]
    bad_set = bad_cand = bad_feat = 0
    for c in custs:
        mine = candidates(c, as_of).set_index("article_id").sort_index()
        ref = con.execute(f"SELECT * FROM '{cand_file}' WHERE customer_id = ?", [c]).df() \
            .set_index("article_id").sort_index()
        if set(mine.index) != set(ref.index):
            bad_set += 1
            continue
        for col in cand_cols:
            tol = 1e-5 if col == "score_als" else 1e-9
            if not _same(mine[col], ref[col], tol):
                bad_cand += 1
                print(f"  候選欄位不同：{c[:12]}… {col}")
                break
        f = features(c, mine.index.tolist(), as_of).set_index("article_id").sort_index()
        fr = con.execute(f"SELECT * FROM '{frame_file}' WHERE customer_id = ?", [c]).df() \
            .set_index("article_id").sort_index()
        for col in feat_cols:
            if not _same(f[col], fr[col], 1e-6):
                bad_feat += 1
                print(f"  特徵不同：{c[:12]}… {col}")
                break
    ok = bad_set == bad_cand == bad_feat == 0
    print(f"一致性（{as_of}，{len(custs)} 位顧客）：候選集合不同 {bad_set}、候選欄位不同 {bad_cand}、"
          f"特徵不同 {bad_feat} → {'通過' if ok else '失敗'}")
    return ok


def check_latency(as_of: str = AS_OF, n: int = 100) -> None:
    """隨機顧客（近 12 週有買的與一般顧客各半）的單次推薦耗時。"""
    con = _load(as_of)[0]
    active = con.execute(f"""SELECT DISTINCT customer_id FROM tx_c
        WHERE t_dat >= '{dataset.pop_start_for(as_of, 84)}' ORDER BY hash(customer_id) LIMIT {n // 2}""").df()
    anyone = con.execute(f"SELECT customer_id FROM cus_age ORDER BY hash(customer_id) LIMIT {n - n // 2}").df()
    custs = active["customer_id"].tolist() + anyone["customer_id"].tolist()
    recommend(custs[0], as_of=as_of)                       # 暖機：第一次要載入模型與向量
    for label, cons in (("不帶條件", None), ("帶條件", {"index_group": ["Ladieswear", "Divided"],
                                                       "colour_exclude": ["Black"]})):
        ms = [recommend(c, cons, as_of=as_of)["meta"]["ms"] for c in custs]
        print(f"延遲（{label}，{len(ms)} 位顧客）：p50 {np.percentile(ms, 50):.0f} ms  "
              f"p95 {np.percentile(ms, 95):.0f} ms  最慢 {max(ms)} ms")


def main() -> None:
    p = argparse.ArgumentParser(description="recommend()：單一顧客的推薦")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    b = sub.add_parser("build")
    b.add_argument("--as-of", default=AS_OF)
    dm = sub.add_parser("demo")
    dm.add_argument("customer_id")
    dm.add_argument("--where", default=None, help='條件，例如 \'{"colour_exclude": "Black"}\'')
    dm.add_argument("-k", type=int, default=12)
    sub.add_parser("check")
    a = p.parse_args()
    if a.cmd == "train":
        train()
    elif a.cmd == "build":
        build(a.as_of)
    elif a.cmd == "demo":
        res = recommend(a.customer_id, json.loads(a.where) if a.where else None, a.k)
        print(json.dumps(res["meta"], ensure_ascii=False))
        for it in res["items"]:
            price = f"約 €{it['approx_price']:.2f}" if it["approx_price"] is not None else "價格未知"
            print(f"{it['rank']:>2}. {it['article_id']}  {it['name'][:24]:<24} {it['product_type']:<14} "
                  f"{it['colour']:<10} {price:>10} {it['price_band'] or '—':<4}  {it['reason']}")
    else:
        ok = check_parity()
        check_latency()
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
