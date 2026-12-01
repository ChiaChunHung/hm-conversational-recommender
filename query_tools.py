"""
查詢路線的工具：search_catalog 與 get_item_details。提案 §2.2.1 的「查詢工具」與附錄 B。

    python query_tools.py search [--keywords 字 ...] [--where JSON] [-k 12] [--all-colours]
    python query_tools.py details 商品編號 [商品編號 ...]

    import query_tools
    query_tools.search_catalog({"product_type": "Sweater", "colour": "Red", "price_max": 30})
    query_tools.get_item_details(["0706016001"])


【三個查詢工具各管什麼】

    search_catalog     條件 + 名稱關鍵字，照近期銷量排     「有沒有紅色針織衫」「叫 Alexis 的那件裙子」
    semantic_search    一句描述，照意思接近排（semantic.py） 「適合婚禮的洋裝」
    get_item_details   已知商品編號，查細節與同款的其他顏色 「這件有沒有別的顏色」

查詢路線的結果原樣回給 LLM，不經過排序模型（提案 §2.2.1）。要個人化的「幫我挑幾件」
走 recommend.py。

三個工具共用 filters.py 的條件表格（含價格），回傳的商品欄位也用同一組名稱：

    article_id, name, product_type, product_group, colour, index_group, approx_price, price_band

approx_price 是最常見成交價 × 590（約，歐元），從來沒賣出過的商品是 None；價格與價格帶的
規則見 filters.py。事實檢核器只放行工具回傳過的商品與價格，所以價格一律由工具給，
LLM 不自己算。


【「今天」是哪一天】

資料最後一天的隔天 2020-09-23（dataset.HOLD_END），跟 recommend.py 上線版相同。
銷量與價格都只用這天以前的成交。
"""
from __future__ import annotations

import argparse
import json

import duckdb

import dataset
import filters

AS_OF = dataset.HOLD_END
MAX_K = 50              # search_catalog 一次最多回幾件
MAX_DETAILS = 20        # get_item_details 一次最多查幾件

# 三個查詢工具共用的商品欄位。a 是 art_c，p 是 art_price
ITEM_COLUMNS = """a.article_id, a.prod_name AS name, a.product_type_name AS product_type,
    a.product_group_name AS product_group, a.perceived_colour_master_name AS colour,
    a.index_group_name AS index_group, p.price AS approx_price, p.price_band"""

_con: duckdb.DuckDBPyConnection | None = None


def _connect() -> duckdb.DuckDBPyConnection:
    """建一次就重用：商品與交易的檢視表、價格表、近期銷量表。"""
    global _con
    if _con is None:
        con = dataset.connect()
        filters.ensure_price_table(con, AS_OF)
        d7, d28 = dataset.pop_start_for(AS_OF, 7), dataset.pop_start_for(AS_OF, 28)
        con.execute(f"""
            CREATE TABLE item_sales AS
            SELECT article_id,
                   count(*) FILTER (WHERE t_dat >= '{d7}') AS sales_7d,
                   count(*) AS sales_28d
            FROM tx WHERE t_dat >= '{d28}' AND t_dat < '{AS_OF}' GROUP BY 1""")
        _con = con
    return _con


def _check_k(k) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
        raise ValueError(f"k 要是 1 到 {MAX_K} 的整數，收到的是 {k!r}")
    return k


def search_catalog(constraints: dict | None = None, keywords: str | list[str] | None = None,
                   k: int = 12, one_per_product: bool = True) -> list[dict]:
    """依條件與名稱關鍵字找商品，照近 28 天銷量排（賣得多的在前）。

    constraints  硬性條件，格式見 filters.py（品牌線、類別、顏色、排除顏色、價格）
    keywords     商品名稱要包含的字，一個字串或一串（每個都要包含），大小寫不拘。
                 **只比對名稱**：找「叫什麼名字的那件」用這裡；描述、場合、風格交給
                 semantic_search。H&M 的名稱常跟商品無關（一套睡衣叫 CAMP），所以不拿
                 名稱去猜用途
    one_per_product
                 同款只留賣得最好的那個顏色，預設開，跟 semantic_search 一樣。
                 使用者指定的顏色在 constraints 先篩，不受影響

    回傳每件商品一個 dict：共用欄位（見檔案開頭）加上 sales_28d（近 28 天賣出幾件）。
    什麼條件都不給，就是全站近 28 天熱銷。符合的商品少於 k 件時回傳較少，甚至是空的；
    要不要放寬條件或追問，是對話 LLM 的決定。
    """
    k = _check_k(k)
    con = _connect()
    conds, params = filters.to_sql(constraints, alias="a", con=con)

    words = [keywords] if isinstance(keywords, str) else list(keywords or [])
    for w in (str(w).strip() for w in words):
        if w:
            # contains() 是純文字比對，使用者打的 % 或 _ 不會被當成萬用字元
            conds.append("contains(lower(a.prod_name), lower(?))")
            params.append(w)

    # 銷量一樣時用編號排，同樣的查詢每次結果都一樣
    order = "coalesce(s.sales_28d, 0) DESC, coalesce(s.sales_7d, 0) DESC, a.article_id"
    rows = con.execute(f"""
        SELECT {ITEM_COLUMNS}, coalesce(s.sales_28d, 0) AS sales_28d
        FROM art_c a
        LEFT JOIN art_price p USING (article_id)
        LEFT JOIN item_sales s USING (article_id)
        {"WHERE " + " AND ".join(conds) if conds else ""}
        {f"QUALIFY row_number() OVER (PARTITION BY a.product_code ORDER BY {order}) = 1"
         if one_per_product else ""}
        ORDER BY {order}
        LIMIT {k}
    """, params).df()
    return _records(rows)


def _normalize_ids(article_ids) -> list[str]:
    """收一個或一串編號，轉成 10 位數字串並去重（保留順序）。

    article_id 有前導零（0108775015）。LLM 偶爾會把它當數字傳、前導零就掉了，
    所以純數字的一律補回 10 位；其他寫法照原樣，查不到會報錯。
    """
    items = [article_ids] if isinstance(article_ids, (str, int)) else list(article_ids or [])
    out: list[str] = []
    for x in items:
        s = str(x).strip()
        s = s.zfill(10) if s.isdigit() else s
        if s not in out:
            out.append(s)
    return out


def get_item_details(article_ids: str | list[str]) -> list[dict]:
    """查商品細節，順序與輸入相同。

    每件回傳共用欄位（見檔案開頭），再加上：
        colour_detail   細色系，例如 Light Pink（colour 是大色系 Pink，條件表格用的是大色系）
        pattern         圖樣，例如 Stripe
        section         分區，例如 Womens Everyday Collection
        description     商品描述原文；缺描述的 416 件是 None，不拿名稱湊
        sales_7d / sales_28d
                        近 7 / 28 天賣出幾件（近期熱度）
        other_colours   同款的其他顏色，賣得多的在前。每個顏色有 article_id、colour、
                        colour_detail、approx_price、price_band、sales_28d。沒有就是空清單

    編號查不到就報錯並列出是哪幾個：商品編號只能用工具回傳過的，不能自己編。
    """
    ids = _normalize_ids(article_ids)
    if not ids:
        raise ValueError("至少要給一個商品編號")
    if len(ids) > MAX_DETAILS:
        raise ValueError(f"一次最多查 {MAX_DETAILS} 件，收到 {len(ids)} 件")
    con = _connect()

    rows = con.execute(f"""
        SELECT {ITEM_COLUMNS}, a.colour_group_name AS colour_detail,
               a.graphical_appearance_name AS pattern, a.section_name AS section,
               raw.detail_desc AS description,
               coalesce(s.sales_7d, 0) AS sales_7d, coalesce(s.sales_28d, 0) AS sales_28d,
               a.product_code
        FROM art_c a
        JOIN art raw USING (article_id)
        LEFT JOIN art_price p USING (article_id)
        LEFT JOIN item_sales s USING (article_id)
        WHERE list_contains(?::VARCHAR[], a.article_id)""", [ids]).df()
    found = set(rows["article_id"])
    missing = [i for i in ids if i not in found]
    if missing:
        raise ValueError(f"沒有這些商品編號：{missing}。商品編號只能用工具回傳過的。")

    siblings = con.execute("""
        SELECT a.product_code, a.article_id, a.perceived_colour_master_name AS colour,
               a.colour_group_name AS colour_detail, p.price AS approx_price, p.price_band,
               coalesce(s.sales_28d, 0) AS sales_28d
        FROM art_c a
        LEFT JOIN art_price p USING (article_id)
        LEFT JOIN item_sales s USING (article_id)
        WHERE list_contains(?::VARCHAR[], a.product_code)
        ORDER BY coalesce(s.sales_28d, 0) DESC, coalesce(s.sales_7d, 0) DESC, a.article_id""",
        [rows["product_code"].unique().tolist()]).df()

    by_id = {r["article_id"]: r for r in _records(rows)}
    sibs = _records(siblings)
    out = []
    for i in ids:
        r = by_id[i]
        code = r.pop("product_code")
        r["other_colours"] = [{key: v for key, v in s.items() if key != "product_code"}
                              for s in sibs if s["product_code"] == code and s["article_id"] != i]
        out.append(r)
    return out


def _records(df) -> list[dict]:
    """DataFrame → 純 Python 的 dict 清單：NaN 變 None、numpy 數字變 int / float，
    LLM 那端拿去 json.dumps 才不會出錯。"""
    out = []
    for r in df.astype(object).to_dict("records"):
        clean = {}
        for key, v in r.items():
            if v is None or (isinstance(v, float) and v != v):
                v = None
            elif hasattr(v, "item"):
                v = v.item()
            clean[key] = v
        out.append(clean)
    return out


def _price(v) -> str:
    return f"約 €{v:.2f}" if v is not None else "價格未知"


def main() -> None:
    p = argparse.ArgumentParser(description="查詢工具：search_catalog、get_item_details")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="依條件與名稱關鍵字找商品")
    s.add_argument("--keywords", nargs="*", default=None, help="商品名稱要包含的字")
    s.add_argument("--where", default=None, help='條件表格的 JSON，例如 \'{"price_max": 30}\'')
    s.add_argument("-k", type=int, default=12)
    s.add_argument("--all-colours", action="store_true", help="同款的每個顏色都列出來")
    d = sub.add_parser("details", help="查商品細節與同款的其他顏色")
    d.add_argument("article_ids", nargs="+")
    a = p.parse_args()

    if a.cmd == "search":
        rows = search_catalog(json.loads(a.where) if a.where else None, a.keywords, a.k,
                              one_per_product=not a.all_colours)
        for i, r in enumerate(rows, 1):
            print(f"{i:>2}. {r['article_id']}  {r['name'][:24]:<24} {r['product_type']:<14} "
                  f"{r['colour']:<10} {r['index_group']:<14} {_price(r['approx_price']):>10} "
                  f"{r['price_band'] or '—':<4}  近 28 天 {r['sales_28d']} 件")
        if not rows:
            print("沒有符合條件的商品")
    else:
        for r in get_item_details(a.article_ids):
            others = r.pop("other_colours")
            print(json.dumps(r, ensure_ascii=False, indent=1))
            print(f"  同款其他顏色 {len(others)} 個：" + "、".join(
                f"{o['colour_detail']}（{o['article_id']}，{_price(o['approx_price'])}）"
                for o in others[:10]) + (" …" if len(others) > 10 else ""))


if __name__ == "__main__":
    main()
