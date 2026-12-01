"""
硬性條件的共用篩選模組。semantic_search、search_catalog、recommend 三個工具都呼叫這一份。

為什麼獨立成一個檔案：組員版 catalog.py 把篩選寫在語意檢索裡，看起來像語意檢索專屬的，
另外兩個工具容易各寫一套。放在這裡，誰都不用依賴誰。（vault《設計決策紀錄》第 6 項）

**條件格式是一張固定表格**，LLM 從對話裡聽出硬性條件後只能照表填空：

    欄位              對應的商品欄位                  能填的值
    index_group       index_group_name               5 種品牌線，例如 Ladieswear
    product_group     product_group_name             18 種大類，例如 Garment Upper body
    product_type      product_type_name              127 種細類，例如 Dress
    colour            perceived_colour_master_name   18 種大色系，例如 Black
    colour_exclude    同上                           同上

    例：「女裝洋裝，不要黑色也不要灰色」
        {"index_group": "Ladieswear", "product_type": "Dress",
         "colour_exclude": ["Black", "Grey"]}

為什麼不讓 LLM 直接寫資料庫欄位（組員的寫法）：同一件事有好幾欄可以選，LLM 可能選錯。
例如顏色有細色系（50 種）和大色系（20 種）兩欄，選了細色系寫「不要 Grey」，
Dark Grey、Light Grey 還是會出現。這裡每個條件只對應一個欄位，由我們決定。
（vault《設計決策紀錄》第 7 項）

**規則**

  - 每欄可以填一個值或一串值；一串值代表「其中之一」。沒填、None、空清單都代表沒有限制
  - 大小寫不拘，"black" 會對到 "Black"
  - 值不在清單上就直接報錯，錯誤訊息會列出正確選項，讓 LLM 重填。
    不能默默放行：值寫錯卻不報錯的話，「不要黑色」就等於沒篩，而且沒人會發現
  - 大類和細類**是「或」的關係**：都填的話，符合其中一個就留下。
    兩欄是同一件事的粗細兩種說法，用「且」的話「上衣或洋裝」會什麼都找不到。
    原則是寧寬勿窄：拿不準時填大類，不相關的會被查詢句排到後面，不會被剔掉
  - 只有使用者明確說「要／不要」的才填。「最好是碎花」這類偏好寫進查詢句，不要填進表格
    （vault《LLM 提示詞》規則 4）

**價格條件**（2026-12-01 定案）

    欄位         意思                       能填的值
    price_max    價位上限，單位是歐元（約）  正的數字，例如 30
    price_band   價格帶                     low / mid / high（平價／中價／高價），可填一串

    例：「30 歐元以內的平價或中價洋裝」
        {"product_type": "Dress", "price_max": 30, "price_band": ["low", "mid"]}

  - **一件商品的價格是它最常見的成交價 × 590**（dataset.PRICE_SCALE）。同一件商品常因打折
    有好幾種成交價，最常見的那個最接近官網標價（9.99、19.99 這種）；平均價會被折扣拉成
    16.98 這種數字（4 成商品的平均價和最常見價差超過 10%）。平手時取較高的，較可能是原價。
    幣別依 Kaggle 社群推測是歐元，未經官方證實，所以顯示時要說「約」。
  - **價格帶在「品牌線 × 細類」裡切三等分**，例如女裝洋裝自己切、童裝洋裝自己切。只按細類
    切的話，童裝會把切點往下拉：女裝洋裝只有 17% 算平價，「高價童裝外套」只找得到 5%。
    某個組合已賣出的商品不到 PRICE_GROUP_MIN 件時，改用整個細類一起切。剛好落在切點上的
    價格歸到便宜的那一段。
  - **從來沒賣出過的商品（995 件）不知道價格**：有價格條件時排除，沒有時照常出現，價格是 None。
  - 使用者說「30 歐元以內」，LLM 直接填 price_max=30，換算由程式處理。「便宜一點」是把
    price_band 往下調一段，由 LLM 決定。
  - 價格存在 art_price 表，要跟商品表在同一條連線上。查詢工具開連線時呼叫
    ensure_price_table()；推薦路線在 recommend.py build 時存進它的資料庫檔。
"""
from __future__ import annotations

import duckdb

import dataset

# 表格欄位 → 商品表欄位。改這張表就改了 LLM 能用的條件。
FORM = {
    "index_group": "index_group_name",
    "product_group": "product_group_name",
    "product_type": "product_type_name",
    "colour": "perceived_colour_master_name",
    "colour_exclude": "perceived_colour_master_name",
}

# 資料裡代表「不知道」的值，不開放給 LLM 選。
# 它們不會被剔除：「不要黑色」時這些商品照樣留下，只是不能指定「要 Unknown」。
_HIDDEN = {"Unknown", "undefined"}

# 細類裡寫法不同、其實是同一樣東西的值。左邊併進右邊，選右邊時兩種都會篩到。
# 只有大小寫不同的（Dog Wear / Dog wear）不用列，大小寫本來就不拘。
_SAME_AS = {
    "Earrings": "Earring",
    "Flat shoes": "Flat shoe",
}

# 價格的兩個條件不在 FORM 裡：它們不是商品表的欄位，而是查 art_price 表
PRICE_KEYS = ("price_max", "price_band")
PRICE_BANDS = ("low", "mid", "high")
PRICE_GROUP_MIN = 30    # 品牌線 × 細類已賣出的商品少於這個數，價格帶改用整個細類切

_values: dict[str, dict[str, list[str]]] | None = None


def price_sql(as_of: str = dataset.HOLD_END) -> str:
    """每件商品的價格與價格帶，只用 as_of 以前的成交。回傳一段 SELECT，呼叫端自己建表。

    欄位：article_id、price（最常見成交價 × 590，四捨五入到分）、price_band（low/mid/high）。
    從來沒賣出過的商品不在表裡。規則見檔案開頭的【價格條件】。
    """
    return f"""
        WITH counted AS (
            SELECT article_id, price, count(*) AS n FROM tx
            WHERE t_dat < '{as_of}' GROUP BY 1, 2),
        p AS (
            -- 最常見的成交價；平手取較高的（折扣價比原價低）
            SELECT article_id, round(price * {dataset.PRICE_SCALE}, 2) AS price FROM (
                SELECT article_id, price,
                       row_number() OVER (PARTITION BY article_id ORDER BY n DESC, price DESC) AS rk
                FROM counted)
            WHERE rk = 1),
        cut AS (
            SELECT p.article_id, p.price,
                   count(*) OVER fine AS n_fine,
                   quantile_cont(p.price, 1 / 3.0) OVER fine AS q1_fine,
                   quantile_cont(p.price, 2 / 3.0) OVER fine AS q2_fine,
                   quantile_cont(p.price, 1 / 3.0) OVER kind AS q1_kind,
                   quantile_cont(p.price, 2 / 3.0) OVER kind AS q2_kind
            FROM p JOIN art_c a USING (article_id)
            WINDOW fine AS (PARTITION BY a.index_group_name, a.product_type_name),
                   kind AS (PARTITION BY a.product_type_name))
        SELECT article_id, price,
               CASE WHEN price <= CASE WHEN n_fine >= {PRICE_GROUP_MIN} THEN q1_fine ELSE q1_kind END
                        THEN 'low'
                    WHEN price >  CASE WHEN n_fine >= {PRICE_GROUP_MIN} THEN q2_fine ELSE q2_kind END
                        THEN 'high'
                    ELSE 'mid' END AS price_band
        FROM cut"""


def has_price_table(con: duckdb.DuckDBPyConnection) -> bool:
    """這條連線上有沒有 art_price。"""
    return con.execute("""SELECT count(*) FROM duckdb_tables()
        WHERE table_name = 'art_price' AND database_name = current_database()""").fetchone()[0] > 0


def ensure_price_table(con: duckdb.DuckDBPyConnection, as_of: str = dataset.HOLD_END) -> None:
    """在這條連線上建 art_price，已經有就跳過。查詢工具開連線時呼叫一次，約 1 秒。"""
    if not has_price_table(con):
        con.execute(f"CREATE TABLE art_price AS {price_sql(as_of)}")


def _load_values(con: duckdb.DuckDBPyConnection) -> dict[str, dict[str, list[str]]]:
    """從商品表讀出每欄的合法值。

    回傳 {表格欄位: {小寫鍵: [資料裡的原始寫法, ...]}}。一個鍵可能對到好幾種寫法
    （大小寫不同、或 _SAME_AS 併進來的），篩選時全部都要算進去。

    從資料讀而不是寫死：細類有 131 種，寫死的清單遲早會跟資料對不上。
    """
    out: dict[str, dict[str, list[str]]] = {}
    for key, col in FORM.items():
        raw = [r[0] for r in con.execute(
            f"SELECT DISTINCT {col} FROM art_c WHERE {col} IS NOT NULL ORDER BY 1").fetchall()]
        groups: dict[str, list[str]] = {}
        for v in raw:
            if v in _HIDDEN:
                continue
            canon = _SAME_AS.get(v, v)
            groups.setdefault(canon.lower(), []).append(v)
        out[key] = groups
    return out


def _vals(con: duckdb.DuckDBPyConnection | None = None) -> dict[str, dict[str, list[str]]]:
    """合法值只讀一次，之後重用。"""
    global _values
    if _values is None:
        _values = _load_values(con or dataset.connect())
    return _values


def allowed_values(con: duckdb.DuckDBPyConnection | None = None) -> dict[str, list[str]]:
    """每個表格欄位能填哪些值。W9 寫 LLM 工具說明時，可以直接把這份清單放進去。

    每個值以第一種寫法代表（例如 Earring 代表 Earring 與 Earrings）。
    """
    out = {key: sorted(_SAME_AS.get(g[0], g[0]) for g in groups.values())
           for key, groups in _vals(con).items()}
    out["price_band"] = list(PRICE_BANDS)
    return out


def _price_max(v) -> float:
    """price_max 收數字或數字字串（LLM 有時會傳 "30"），其他一律報錯。"""
    try:
        x = float(v) if not isinstance(v, bool) else float("nan")
    except (TypeError, ValueError):
        x = float("nan")
    if not x > 0:       # 也擋掉 NaN
        raise ValueError(f"price_max 要填正的數字，單位是歐元，例如 30。收到的是 {v!r}")
    return x


def to_sql(constraints: dict | None, alias: str = "a",
           con: duckdb.DuckDBPyConnection | None = None) -> tuple[list[str], list]:
    """把表格翻成 SQL 條件與參數。條件之間是「且」，大類與細類之間是「或」。

    alias 是商品表在呼叫端 SQL 裡的別名。值一律以參數傳入，不拼進 SQL 字串，
    所以 LLM 的輸出塞不進任何指令。

    回傳 (條件清單, 參數清單)，呼叫端用 " AND ".join(條件) 接進 WHERE。
    """
    constraints = constraints or {}
    vals = _vals(con)

    unknown = constraints.keys() - FORM.keys() - set(PRICE_KEYS)
    if unknown:
        raise ValueError(f"沒有 {sorted(unknown)} 這個條件。"
                         f"能用的條件：{sorted(FORM) + list(PRICE_KEYS)}")

    # 價格：先檢查值，條件等下跟其他條件一起接
    price_max = constraints.get("price_max")
    price_max = None if price_max is None else _price_max(price_max)
    bands = constraints.get("price_band")
    bands = [bands] if isinstance(bands, str) else list(bands or [])
    bands = [str(b).lower() for b in bands]
    wrong = [b for b in bands if b not in PRICE_BANDS]
    if wrong:
        raise ValueError(f"price_band 沒有 {wrong} 這個值。能填的值：{list(PRICE_BANDS)}"
                         "（平價／中價／高價）")
    if (price_max is not None or bands) and con is not None and not has_price_table(con):
        raise RuntimeError("這條連線沒有價格表 art_price。查詢工具請先呼叫 "
                           "filters.ensure_price_table(con)；推薦路線請重跑 python recommend.py build")

    # 先把每欄的值換成資料裡的原始寫法
    picked: dict[str, list[str]] = {}
    for key, v in constraints.items():
        if key in PRICE_KEYS or v is None:
            continue
        items = [v] if isinstance(v, str) else list(v)
        if not items:
            continue
        raw: list[str] = []
        for item in items:
            groups = vals[key].get(_SAME_AS.get(str(item), str(item)).lower())
            if groups is None:
                raise ValueError(
                    f"{key} 沒有 {item!r} 這個值。能填的值：{allowed_values(con)[key]}")
            raw.extend(groups)
        picked[key] = raw

    conds: list[str] = []
    params: list = []

    def isin(col: str, values: list[str], negate: bool = False) -> str:
        params.extend(values)
        return (f"{alias}.{col} {'NOT ' if negate else ''}IN "
                f"({', '.join('?' * len(values))})")

    if "index_group" in picked:
        conds.append(isin(FORM["index_group"], picked["index_group"]))

    kinds = [isin(FORM[k], picked[k]) for k in ("product_group", "product_type") if k in picked]
    if kinds:
        conds.append("(" + " OR ".join(kinds) + ")")

    if "colour" in picked:
        conds.append(isin(FORM["colour"], picked["colour"]))
    if "colour_exclude" in picked:
        # 顏色是 NULL 的商品要另外放行：NOT IN 碰到 NULL 會得到 NULL，商品就被剔掉了，
        # 但「不要黑色」不該剔掉顏色不明的商品
        col = f"{alias}.{FORM['colour_exclude']}"
        conds.append(f"({col} IS NULL OR {isin(FORM['colour_exclude'], picked['colour_exclude'], negate=True)})")

    # 價格查 art_price：沒賣出過的商品不在表裡，有價格條件時自然被排除
    if price_max is not None:
        params.append(price_max)
        conds.append(f"{alias}.article_id IN (SELECT article_id FROM art_price WHERE price <= ?)")
    if bands:
        params.extend(bands)
        conds.append(f"{alias}.article_id IN (SELECT article_id FROM art_price "
                     f"WHERE price_band IN ({', '.join('?' * len(bands))}))")

    sellable = sellable_condition(alias)
    if sellable:
        conds.append(sellable)

    return conds, params


def sellable_condition(alias: str = "a") -> str | None:
    """「只留可售商品」的位置，目前不啟用，永遠回傳 None。

    Kaggle 資料沒有庫存與上架狀態。用「最近有沒有人買」來推測是在解決一個
    和 H&M 合作後就不存在的問題，所以不做（vault《設計決策紀錄》第 11 項）。
    拿到 H&M 的可售資料後，在這裡回傳對應的 SQL 條件，三個工具就都會套用。
    """
    return None
