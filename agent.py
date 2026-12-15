"""
對話層：LLM 聽懂使用者的話，程式決定怎麼做，引擎找出真實商品，LLM 再寫成回覆。
提案 §2.3 的對話式介面；W9 的交付物。規格與驗收條件見 docs/agent_spec.md（以下 B01、D5 等編號都指那份）。

======================================================================
 一輪對話的流程（四個契約）
======================================================================

    使用者的話
      │
      ▼  ① 抽取（LLM，Contract A）
    {intent, operations, query_en, ...}      ← 嚴格 JSON schema，值只能是資料裡有的分類
      │
      ▼  ② 套用（程式，Contract B：DialogueState.apply）
    對話狀態                                  ← 唯一正本。「換成白色」只改 colour，其他不動
      │
      ▼  ③ 決策（程式，decide）
    動作：推薦／語意檢索／名稱查詢／相似商品／商品細節／追問／不處理
      │
      ▼  ④ 請求（程式，Contract C：build_request）→ 引擎 → 結果（Contract D）
    12 件商品與程式產生的理由
      │
      ▼  ⑤ 回覆（LLM）→ 事實檢核 → 渲染商品卡
    給使用者看的回覆

**為什麼這樣切**

 - **LLM 只輸出「這句話改了什麼」（增量操作），不重寫整份需求。** 之前的版本讓 LLM 每次填完整條件，
   漏抄一欄，條件就悄悄消失。現在保留舊條件是程式保證的，不是 LLM 的運氣。
 - **追問與否、走哪個引擎由程式決定**（decide）。規格 D1、D2、D17、D19 都是明確規則，
   寫成程式就能用不呼叫 LLM 的測試百分之百驗證。LLM 只回答「使用者想做什麼」「有沒有說替我挑」。
 - **LLM 不碰數字。** 金額只抽出 20 與幣別，篩選由 filters.py 的價格條件做（price_max 以歐元計、
   price_band 平價／中價／高價；換算與價格帶切點都在程式裡）。
 - **引擎用組員的模組，不在這裡重寫**：recommend.py（推薦）、query_tools.py（名稱查詢、商品細節）、
   semantic.py（語意檢索）。這裡只補對話層需要的：描述特徵篩選（D18）與結構化證據（Contract D）。
   商品、價格、排名由程式渲染；LLM 的文字只能用 [[item:編號]] 指商品，並經過事實檢核（B11，
   規則在 fact_checker.py）。
 - **customer_id 由程式注入**，LLM 看不到也改不了（B15）。
 - **提示詞快取**：兩個系統提示詞都固定不變，標 cache_control。

======================================================================
 怎麼跑
======================================================================

    python agent.py selftest                     不呼叫 LLM：狀態管理器、決策、引擎、渲染、檢核
    python agent.py chat [--customer ID|demo]    互動對話（需要 API 金鑰）
    python agent.py once "推薦我幾件上衣" [--customer ID|demo]
    python agent.py bdd                          LLM 行為的驗收條件（eval/bdd_cases.json，每條 3 次）
    python agent.py scenarios                    多輪劇本，逐字稿寫到 data/agent_eval/ 供人工檢視
    python agent.py eval-routing                 分流準確率與條件 F1（eval/routing_cases.jsonl）

API 金鑰放在 repo 根目錄的 .env（ANTHROPIC_API_KEY=...），已在 .gitignore 排除。程式不會印出金鑰。

**語意檢索與相似商品要先建向量**（python semantic.py build，會下載 BAAI/bge-small-en-v1.5）。
沒建的話，語意檢索自動改用關鍵字查詢，相似商品回覆暫時不能用；對話不會中斷。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from pathlib import Path

import duckdb

import dataset
import filters
from fact_checker import autofix, check, hallucination_rate, render, strip_violations
import query_tools as qt
import recommend as rec

MODEL = "claude-haiku-5-5"
EFFORT = "low"            # 先用 low，之後跟 medium 比分流準確率與延遲
# 回覆只是把結果講成人話，不需要先思考；關掉思考可省下數秒（實測見 docs/agent_spec.md）。
# 抽取預設保留思考，之後用 eval-routing 比較關掉後準確率會不會掉。
THINK_EXTRACT = True
THINK_REPLY = False
MAX_TOKENS = 3000
K = 12                    # 清單長度（提案：輸出 12 件）
MAX_FOLLOWUPS = 3         # 連續追問上限（D1）
HISTORY_TURNS = 6         # 給 LLM 看的前幾輪對話

# Haiku 5.5 每百萬 token 的價格（美元），提示詞 ≤ 100K 時
PRICE_IN, PRICE_OUT = 0.10, 0.50
CACHE_READ_X, CACHE_WRITE_X = 0.1, 1.25

REPO = Path(__file__).resolve().parent
EVAL_DIR = REPO / "eval"
OUT_DIR = dataset.DATA_DIR / "agent_eval"

FORM_FIELDS = list(filters.FORM)       # index_group, product_group, product_type, colour, colour_exclude
CATEGORY = ("product_group", "product_type")
# 資料沒有袖長、腰線這類欄位，只能比對商品描述（D18）。只開放描述裡常見、比對可靠的字。
TEXT_ATTRS = ["long sleeve", "short sleeve", "sleeveless", "hood", "high waist", "v-neck",
              "pockets", "linen", "denim", "wool", "organic cotton"]
TEXT_GROUPS = [{"long sleeve", "short sleeve", "sleeveless"}]   # 同組互相取代：換成長袖 = 拿掉短袖
# LLM 能動的欄位（顏色排除與描述排除用 exclude 操作，不直接寫）
OP_FIELDS = ["index_group", "product_group", "product_type", "colour", "text_attrs"]
LIST_ACTIONS = {"recommend", "semantic_search", "search_catalog", "similar_items"}


# ═══════════════════════════ 合法值（對齊資料）═══════════════════════════

_canon: dict[str, dict[str, str]] | None = None


def canon() -> dict[str, dict[str, str]]:
    """{欄位: {小寫: 資料裡的寫法}}。LLM 給的值一律經過這裡，對不上就拒絕。"""
    global _canon
    if _canon is None:
        vals = filters.allowed_values()
        _canon = {f: {v.lower(): v for v in vals[f]} for f in ("index_group", "product_group",
                                                                "product_type", "colour")}
        _canon["text_attrs"] = {v: v for v in TEXT_ATTRS}
    return _canon


# ═══════════════════════════ Contract A：意圖抽取 ═══════════════════════════

INTENTS = ["recommend", "search", "find_by_name", "similar", "item_info", "refine",
           "out_of_scope", "unclear"]
OPS = ["set", "add", "remove", "clear", "exclude", "unexclude", "reset",
       "set_price_max", "cheaper", "pricier"]


def extract_schema() -> dict:
    values = sorted({v for m in canon().values() for v in m.values()}) + [""]
    op = {"type": "object", "additionalProperties": False,
          "required": ["op", "field", "value", "amount", "currency"],
          "properties": {
              "op": {"type": "string", "enum": OPS},
              "field": {"type": "string", "enum": OP_FIELDS + [""]},
              "value": {"type": "string", "enum": values},
              "amount": {"type": "number"},
              "currency": {"type": "string", "enum": ["EUR", "USD", "TWD", "unknown", ""]}}}
    return {"type": "object", "additionalProperties": False,
            "required": ["intent", "personal_request", "budget_mentioned", "style_preference",
                         "operations", "query_en", "keywords_en", "ref_indices"],
            "properties": {
                "intent": {"type": "string", "enum": INTENTS},
                "personal_request": {"type": "boolean"},
                "style_preference": {"type": "boolean"},
                "budget_mentioned": {"type": "boolean"},
                "operations": {"type": "array", "items": op},
                "query_en": {"type": "string"},
                "keywords_en": {"type": "string"},
                "ref_indices": {"type": "array", "items": {"type": "integer"}}}}


EXTRACT_SYSTEM = """You are the "understanding" module of an H&M shopping assistant. You do not answer the customer; you only turn their sentence into JSON.

Each message starts with [Dialogue state]: the current criteria, the last list shown [1]…[12], and whether the customer is a member. The system keeps and merges the criteria, so **output only what this sentence changes**; do not copy old criteria.

## intent (pick one)
- recommend: wants you to pick or recommend for them ("recommend me a dress", "anything that suits me", "pick some for me")
- search: describes a specific thing or occasion ("a dress for a wedding", "a loose linen shirt"). **Also search when an occasion or use comes up in the middle of a conversation** ("for a funeral", "fit wedding" after a list was shown): keep the current criteria (no reset) and write query_en. An occasion is never a refine and never a text_attrs value
- find_by_name: names a product or a line ("the Perrie trousers")
- similar: "similar to item N", "like the second one"
- item_info: asks about the details, fabric, price or other colours of a listed item
- refine: only changes the criteria ("no black", "long sleeves instead", "cheaper", "white instead")
- out_of_scope: not about finding products (returns, shipping, store hours, small talk)
- unclear: you cannot tell what they want

## operations (what this sentence changes; an empty array if nothing)
- set: set the field to this value, replacing the old one. "white instead" → set colour White
- add: add one more option ("white or beige" → set colour White, add colour Beige)
- remove: drop one value from a field; clear: empty the whole field
- exclude: not this value. Only for colour ("no black" → exclude colour Black) and text_attrs ("not sleeveless" → exclude text_attrs sleeveless)
- unexclude: "black is fine too" → unexclude colour Black
- reset: a new topic or starting over ("never mind, show me shoes" → reset, then set product_group Shoes). Put reset first
- set_price_max: a price limit. amount is the number the customer said, currency is its currency (unknown if not said). **Do not convert**
- cheaper / pricier: "cheaper", "more expensive", "affordable ones", "something more premium"
- Fields an operation does not use: field and value "", amount 0, currency ""

## Fields and values
- index_group: women's Ladieswear, men's Menswear, young fashion Divided, kids and baby Baby/Children, sport Sport
- product_group is the broad group, product_type the specific type. If unsure of the type, use the group ("top" → product_group Garment Upper body; "dress" → product_type Dress; "trousers" → product_type Trousers; "shoes" → product_group Shoes)
- text_attrs: features in the product description (long sleeve, short sleeve, sleeveless, hood, high waist, v-neck, pockets, linen, denim, wool, organic cotton)
- Write only what the customer **explicitly asks for or rules out**. Anything after "preferably", "if possible" or "ideally" is a preference: **do not** make it an operation (not even a colour); put it in query_en
- **Any product category in the sentence is always a set operation, even when intent is search.** The category is a hard criterion and cannot live only in query_en ("a jacket for camping" → set product_type Jacket, and describe fabric and style in query_en)
- Also record who it is for: women → index_group Ladieswear; men → Menswear; baby, kids, children → Baby/Children
- "clothes", "something", "stuff" are not categories; leave them out

## Common words (if unsure, use the broad group)
| Words | Operation |
|---|---|
| top, tops | product_group Garment Upper body |
| trousers, pants | product_type Trousers |
| jeans | product_type Trousers, and text_attrs denim |
| skirt | product_type Skirt |
| dress | product_type Dress |
| jacket | product_type Jacket |
| coat | product_type Coat |
| blazer | product_type Blazer |
| shirt | product_type Shirt |
| sweater, jumper | product_type Sweater |
| cardigan | product_type Cardigan |
| hoodie | product_type Hoodie |
| T-shirt, tee | product_type T-shirt |
| leggings, tights | product_type Leggings/Tights |
| bra | product_type Bra |
| underwear (in general) | product_group Underwear (not Underwear/nightwear, which only has baby sleeping bags) |
| swimwear, bikini | product_group Swimwear |
| shoes | product_group Shoes; flats product_type Flat shoe; slippers product_type Slippers; sneakers, trainers product_type Sneakers |
| bag | product_type Bag (the Bags group has only 25 items; do not use it) |

## Other fields
- personal_request: the customer wants you to recommend or choose for them → true. This includes "recommend me", "any recommendations", "what suits me", "pick for me", "based on what I bought". Only describing something ("I'm looking for…", "do you have…") → false
- budget_mentioned: the sentence mentions a budget, an amount, or cheap / expensive → true
- style_preference: besides category, colour and department, the sentence describes a style, occasion, fabric, fit or pattern ("for a wedding", "loose", "floral", "satin", "warm") → true. Only a category plus a colour ("red trousers", "black dress") → false
- query_en: when intent is search, rewrite the need as an English product description (fabric, cut, style), without the occasion. "for my friend's wedding" → "elegant midi dress in chiffon or satin, flowy". Other intents: ""
- keywords_en: for find_by_name, the product name; for search, 1–3 English keywords as a fallback. Otherwise ""
- ref_indices: the list positions mentioned ("the second one" → [2]); otherwise []

Whatever language the customer writes in, every value in the JSON is in English."""


def parse_extraction(text: str) -> dict:
    """解析抽取結果。壞掉就當 unclear，不讓整輪對話失敗。"""
    try:
        ex = json.loads(text)
        assert ex.get("intent") in INTENTS
        return ex
    except Exception:
        return {"intent": "unclear", "personal_request": False, "budget_mentioned": False,
                "style_preference": False,
                "operations": [], "query_en": "", "keywords_en": "", "ref_indices": [],
                "_parse_error": text[:200]}


# ═══════════════════════════ Contract B：對話狀態 ═══════════════════════════

def empty_slots() -> dict:
    return {"index_group": [], "product_group": [], "product_type": [], "colour": [],
            "colour_exclude": [], "text_attrs": [], "text_exclude": [],
            "price_max": None, "price_band": [], "query_en": "", "reference_article": None}


PRICE_BANDS = list(filters.PRICE_BANDS)      # low / mid / high，由便宜到貴


class DialogueState:
    """整段對話的唯一正本（Contract B）。LLM 只送操作進來，合併規則全在 apply()。"""

    def __init__(self, customer_id: str | None = None):
        self.customer_id = customer_id
        self.has_history = customer_id is not None
        self.slots = empty_slots()
        self.budget_known = False          # 講過預算（追問政策 D2 用）
        self.last_recommendations: list[dict] = []
        self.last_action: str | None = None
        self.followups = 0
        self.pending_search = False        # 上一輪為了語意檢索追問類別，描述記在 slots["query_en"]

    def snapshot(self) -> dict:
        return {"has_history": self.has_history, "slots": copy.deepcopy(self.slots),
                "budget_known": self.budget_known, "followups": self.followups,
                "last_action": self.last_action, "pending_search": self.pending_search,
                "last_recommendations": [i["article_id"] for i in self.last_recommendations]}

    def active_slots(self) -> dict:
        return {k: v for k, v in self.slots.items() if v not in ([], None, "")}

    def has_category(self) -> bool:
        return bool(self.slots["product_group"] or self.slots["product_type"])    # D17

    # ---- 合併規則 ----
    def apply(self, ops: list[dict]) -> tuple[list[str], list[dict]]:
        """套用操作，回傳 (有變動的欄位, 被拒絕的操作與原因)。"""
        changed, rejected = [], []
        ops = sorted(ops, key=lambda o: o.get("op") != "reset")    # reset 永遠先做
        for o in ops:
            try:
                changed += self._apply_one(o)
            except ValueError as e:
                rejected.append({"op": o, "reason": str(e)})
        return sorted(set(changed)), rejected

    def _value(self, field: str, value: str) -> str:
        if field not in OP_FIELDS:
            raise ValueError(f"there is no field {field!r}")
        v = canon()[field].get((value or "").lower())
        if v is None:
            raise ValueError(f"{field} has no value {value!r} in the catalog")
        return v

    def _apply_one(self, o: dict) -> list[str]:
        s, op, field = self.slots, o.get("op"), o.get("field", "")
        if op == "reset":
            self.slots = empty_slots()
            self.budget_known = False
            return list(empty_slots())
        if op == "set_price_max":
            amount = o.get("amount") or 0
            self.budget_known = True
            if amount <= 0:
                raise ValueError("the amount must be greater than 0")
            cur = o.get("currency") or "unknown"
            if cur not in ("EUR", "unknown"):        # D20：只有歐元價，不做匯率換算
                raise ValueError(f"a price limit can only be set in euros; {cur} cannot be converted")
            s["price_max"] = {"amount": amount, "currency": cur}
            return ["price_max"]
        if op in ("cheaper", "pricier"):
            # D20：價格帶往下（上）調一段。還沒設過價格帶時，直接取最便宜（最貴）的一段
            self.budget_known = True
            idx = sorted(PRICE_BANDS.index(b) for b in s["price_band"])
            if op == "cheaper":
                if idx and idx[0] == 0:
                    raise ValueError("already in the lowest price band")
                new = PRICE_BANDS[idx[0] - 1] if idx else PRICE_BANDS[0]
            else:
                if idx and idx[-1] == len(PRICE_BANDS) - 1:
                    raise ValueError("already in the highest price band")
                new = PRICE_BANDS[idx[-1] + 1] if idx else PRICE_BANDS[-1]
            s["price_band"] = [new]
            return ["price_band"]

        v = self._value(field, o.get("value", ""))
        excl = {"colour": "colour_exclude", "text_attrs": "text_exclude"}.get(field)
        if op == "set":
            if field in CATEGORY:                   # 大類細類是同一件事的兩種說法：換類別就整組換
                s["product_group"], s["product_type"] = [], []
            if field == "text_attrs":               # 只取代同組的（換成長袖不影響「要連帽」）
                s[field] = [x for x in s[field] if not _same_group(x, v)] + [v]
            else:
                s[field] = [v]
            if excl:
                s[excl] = [x for x in s[excl] if x != v]
            return [field] + (list(CATEGORY) if field in CATEGORY else []) + ([excl] if excl else [])
        if op == "add":
            if field == "text_attrs":
                s[field] = [x for x in s[field] if not _same_group(x, v)]
            if v not in s[field]:
                s[field].append(v)
            if excl:
                s[excl] = [x for x in s[excl] if x != v]
            return [field] + ([excl] if excl else [])
        if op == "remove":
            s[field] = [x for x in s[field] if x != v]
            return [field]
        if op == "clear":
            s[field] = []
            return [field]
        if op in ("exclude", "unexclude"):
            if not excl:
                raise ValueError(f"only colours and described features can be excluded, not {field}")
            if op == "exclude":
                s[field] = [x for x in s[field] if x != v]          # 最新的話優先（D7）
                if v not in s[excl]:
                    s[excl].append(v)
                return [field, excl]
            s[excl] = [x for x in s[excl] if x != v]
            return [excl]
        raise ValueError(f"unknown operation {op!r}")


def _same_group(a: str, b: str) -> bool:
    return a == b or any(a in g and b in g for g in TEXT_GROUPS)


# ═══════════════════════════ 決策（程式規則）═══════════════════════════

def decide(st: DialogueState, ex: dict, changed: list[str]) -> tuple[str, dict]:
    """依抽取結果與狀態決定這輪要做什麼。回傳 (動作, 細節)。

    動作：recommend / semantic_search / search_catalog / similar_items / get_item_details /
          clarify / none
    """
    intent, refs = ex["intent"], ex.get("ref_indices") or []
    forced = st.followups >= MAX_FOLLOWUPS          # D1：追問上限到了，不再追問
    n = len(st.last_recommendations)

    if intent == "out_of_scope":
        return "none", {"reason": "out_of_scope"}

    if intent in ("item_info", "similar"):
        if not n:
            return "clarify", {"missing": ["no_list"]}
        if not refs and intent == "item_info" and n == 1:
            refs = [1]
        if not refs:
            return "clarify", {"missing": ["which_item"]}               # B08b
        bad = [r for r in refs if not 1 <= r <= n]
        if bad:
            return "clarify", {"missing": ["which_item"], "out_of_range": bad, "list_len": n}
        if intent == "similar":
            return "similar_items", {"ref_index": refs[0]}
        return "get_item_details", {"ref_indices": refs[:6]}

    if intent == "find_by_name" and ex.get("keywords_en"):
        return "search_catalog", {}

    if intent == "refine":
        if not changed:                                  # 例：已是最便宜的價格帶還說「便宜一點」
            return "none", {"reason": "nothing_applied"}
        if st.last_action in LIST_ACTIONS:               # 用新條件重跑上一個動作
            if st.last_action == "similar_items" and st.slots["reference_article"]:
                return "similar_items", {"ref_index": st.slots["reference_article"]["index"]}
            return st.last_action, {"rerun": True}
        intent = "recommend"

    # 上一輪為了語意檢索追問類別，這一輪補上了 → 用記住的描述（slots["query_en"]）做語意檢索
    if st.pending_search and st.has_category() and st.slots["query_en"] and intent in (
            "recommend", "search", "unclear"):
        return "semantic_search", {}

    # 只有類別加顏色、沒有風格描述（「我要紅色褲子」）→ 不用語意檢索，條件篩選＋推薦引擎就是最好的答案，
    # 會員還能拿到個人化排序
    if intent == "search" and ex.get("query_en") and ex.get("style_preference", True):
        # 只講場合、沒講類別（「for funeral」）→ 先問類別：描述檢索不管類別，會混到不相干的東西
        if not st.has_category() and not forced:
            return "clarify", {"missing": ["category"], "for_search": True}
        return "semantic_search", {}

    if intent == "unclear" and not forced:
        return "clarify", {"missing": ["need"]}

    # recommend（以及沒有查詢句的 search、unclear 但已達追問上限）：追問政策（D2、D17、D19）
    if not forced:
        if st.has_history:
            if not ex.get("personal_request") and not st.has_category():
                return "clarify", {"missing": ["category"]}                  # B03b
        elif not st.has_category() and not st.budget_known:
            return "clarify", {"missing": ["category", "budget"]}            # B01
    return "recommend", {"forced": forced} if forced else {}


# ═══════════════════════════ Contract C：推薦請求 ═══════════════════════════

def build_request(st: DialogueState, action: str, detail: dict, ex: dict) -> dict:
    s = st.slots
    f = {k: s[k] for k in FORM_FIELDS if s[k]}                   # 硬性條件：先篩再排
    if s["price_max"]:
        f["price_max"] = s["price_max"]["amount"]                # 歐元（約）；換算在 filters.py
    if s["price_band"]:
        f["price_band"] = list(s["price_band"])
    notes = []
    if s["price_max"] and s["price_max"]["currency"] == "unknown":
        notes.append("price_max_assumed_eur")
    return {
        "action": action,
        "customer_id": st.customer_id,
        "filters": f,
        "text_attrs": list(s["text_attrs"]),
        "text_exclude": list(s["text_exclude"]),
        "query_en": s["query_en"],                               # 軟性偏好：目前只有語意檢索會用
        "keywords_en": ex.get("keywords_en") or "",
        "reference_article": s["reference_article"],
        "ref_indices": detail.get("ref_indices", []),
        "top_k": K,
        "notes": notes,
    }


# 價格帶給人看的說法，跟回覆提示詞、fact_checker.py 的寫法一致
BAND_NAME = {"low": "affordable", "mid": "mid-range", "high": "premium"}


# ═══════════════════════════ 引擎（Contract D：回傳商品＋證據）═══════════════════════════

_ANON = "0" * 64       # 訪客：recommend 會走分群熱銷的最後一階（全站熱銷）


def _serve_con():
    return rec._load(rec.AS_OF)[0]


def _num(x, nd: int | None = None):
    """NaN → None；其餘轉成 JSON 友善的 int / float。"""
    if x is None or (isinstance(x, float) and x != x):
        return None
    try:
        if x != x:
            return None
    except TypeError:
        pass
    return round(float(x), nd) if nd is not None else int(x)


def _rows(sql: str, params: list, con=None) -> list[dict]:
    cur = (con or _serve_con()).execute(sql, params)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def _text_sql(attrs: list[str], excl: list[str], alias: str = "a") -> tuple[list[str], list]:
    conds = [f"{alias}.detail_desc ILIKE ?" for _ in attrs]
    conds += [f"coalesce({alias}.detail_desc, '') NOT ILIKE ?" for _ in excl]
    return conds, [f"%{t}%" for t in attrs] + [f"%{t}%" for t in excl]


def _text_keep(ids: list[str], req: dict) -> list[str]:
    """描述特徵篩選（D18）：recommend / query_tools 沒有這個條件，在這裡事後篩，保留原本的順序。"""
    if not ids or not (req["text_attrs"] or req["text_exclude"]):
        return ids
    conds, params = _text_sql(req["text_attrs"], req["text_exclude"])
    ok = {r["article_id"] for r in _rows(
        "SELECT article_id FROM art_c a WHERE list_contains(?::VARCHAR[], a.article_id) AND "
        + " AND ".join(conds), [ids] + params)}
    return [a for a in ids if a in ok]


def _info(ids: list[str]) -> dict[str, dict]:
    """依編號查卡片要的欄位。欄位與價格跟 query_tools 同一份（art_price：最常見成交價 × 590）。"""
    rows = _rows("""
        SELECT a.article_id, a.prod_name AS name, a.product_type_name AS product_type,
               a.product_group_name AS product_group, a.perceived_colour_master_name AS colour,
               a.index_group_name AS index_group, p.price AS approx_price, p.price_band
        FROM art_c a LEFT JOIN art_price p USING (article_id)
        WHERE list_contains(?::VARCHAR[], a.article_id)""", [ids])
    return {r["article_id"]: r for r in rows}


def _cond_list(req: dict) -> list[str]:
    f = req["filters"]
    parts = []
    for k in ("index_group", "product_group", "product_type", "colour"):
        parts += f.get(k, [])
    parts += [f"not {x}" for x in f.get("colour_exclude", [])]
    parts += req["text_attrs"] + [f"not {x}" for x in req["text_exclude"]]
    if f.get("price_max"):
        parts.append(f"under about €{f['price_max']:g}")
    if f.get("price_band"):
        parts.append("/".join(BAND_NAME[b] for b in f["price_band"]))
    return parts


def _cond_text(req: dict) -> str:
    return ", ".join(_cond_list(req))


def _matches(req: dict, cond: str) -> str:
    """理由後面接「符合哪些條件」。"""
    return f"; matches: {cond}" if cond else ""


def _popularity(ids: list[str]) -> dict[str, dict]:
    """近期銷量（item_feat，跟排序特徵同一份）。前 7 天的實際數字也給，LLM 才不會從比值反推。"""
    rows = _rows("""SELECT article_id, item_sales_7d, item_sales_prev7d, item_sales_28d
                    FROM item_feat WHERE list_contains(?::VARCHAR[], article_id)""", [ids]) if ids else []
    out = {r["article_id"]: {"sales_7d": _num(r["item_sales_7d"]), "sales_28d": _num(r["item_sales_28d"]),
                             "sales_prev7d": _num(r["item_sales_prev7d"])} for r in rows}
    for a in ids:
        p = out.setdefault(a, {"sales_7d": 0, "sales_28d": 0, "sales_prev7d": 0})
        # 與排序特徵 item_trend 同一個定義：(近 7 天 + 1) / (前 7 天 + 1)
        p["trend_7d_vs_prev"] = round(((p["sales_7d"] or 0) + 1) / ((p["sales_prev7d"] or 0) + 1), 2)
    return out


def _history(customer_id: str | None, ids: list[str]) -> dict[str, dict | None]:
    """會員買過的商品有幾成是同細類／同色／同部門（排序特徵 pref_*，用 recommend.features 算）。"""
    if not customer_id or not ids:
        return {}
    out = {}
    for r in rec.features(customer_id, ids).to_dict("records"):
        shares = {f"{k}_share": _num(r.get(f"pref_{k}"), 3) for k in ("product_type", "colour", "department")}
        out[r["article_id"]] = shares if any(v is not None for v in shares.values()) else None
    return out


def _base_evidence(ids: list[str], customer_id: str | None) -> dict[str, dict]:
    """搜尋類結果的證據：近期銷量，以及（會員）跟購買紀錄的吻合度。"""
    pop, hist = _popularity(ids), _history(customer_id, ids)
    return {a: {"history_match": hist.get(a), "popularity": pop[a]} for a in ids}


def _items(ids: list[str], reason: str, req: dict | None = None, source: str = "",
           match: dict | None = None) -> list[dict]:
    """搜尋類結果的商品，附 evidence（Contract D）。match 是每件的比對分數，例如語意相似度。"""
    info = _info(ids)
    base = _base_evidence([a for a in ids if a in info], (req or {}).get("customer_id"))
    out = []
    for a in ids:
        if a not in info:
            continue
        ev = {"sources": [source] if source else [], **base.get(a, {}),
              "constraint_match": _cond_list(req) if req else []}
        if match and a in match:
            ev["match"] = match[a]
        out.append({**info[a], "reason": reason, "evidence": ev})
    return out


def _note(n: int, scope: str = "catalog") -> str | None:
    """結果少於 K 件時的說明。只有推薦引擎是「整個目錄依條件篩」，才能說全目錄只有幾件。"""
    if n >= K:
        return None
    if scope == "catalog":
        return "No item matches all the criteria" if n == 0 else f"Only {n} items in the catalog match"
    what = {"keyword": "The name search", "semantic": "The description search",
            "similar": "The similar-item search"}[scope]
    return f"{what} found only {n} items (the catalog may have more; try other words or loosen a criterion)"


# ---- 推薦：recommend.py 原樣呼叫，證據在這裡從候選池與特徵重建（Contract D）----

def _copurchase(customer_id: str, ids: list[str]) -> dict[str, list[dict]]:
    """共購候選是「跟顧客買過的哪一件」一起被買的。召回時加總掉了，這裡查回來。
    規則同 recommend.candidates() 的共購：顧客近 COOC_WEEKS 週買過的商品 i，在 cooc_top 裡的夥伴 j。"""
    start = dataset.pop_start_for(rec.AS_OF, rec.recall.COOC_WEEKS * 7)
    rows = _serve_con().execute("""
        SELECT c.j, c.i, c.n, a.prod_name, a.product_code = aj.product_code AS same_product
        FROM (SELECT DISTINCT article_id FROM tx_c
              WHERE customer_id = ? AND t_dat >= ? AND t_dat < ?) b
        JOIN cooc_top c ON c.i = b.article_id
        JOIN art_c a ON a.article_id = c.i
        JOIN art_c aj ON aj.article_id = c.j
        WHERE list_contains(?::VARCHAR[], c.j)
        ORDER BY c.j, c.n DESC, c.i""", [customer_id, start, rec.AS_OF, ids]).fetchall()
    out: dict[str, list[dict]] = {}
    for j, i, n, name, same in rows:
        if len(out.setdefault(j, [])) < 3:
            # same_product：夥伴是同款的另一個顏色（常見：一次買兩色），理由要換個說法
            out[j].append({"article_id": i, "name": name, "times": int(n), "same_product": bool(same)})
    return out


def _rec_evidence(customer_id: str, ids: list[str], extra_pad: set[str]) -> dict[str, dict]:
    """recommend() 回傳的每件商品的結構化證據。來源、名次、分數取自 recommend.candidates()，
    跟 recommend() 打分時用的是同一份候選池；個人化特徵取自 recommend.features()。"""
    cand = rec.candidates(customer_id)
    labels = cand.attrs.get("labels") or {}
    cand = cand.set_index("article_id")
    feats = {r["article_id"]: r for r in rec.features(customer_id, ids).to_dict("records")}
    pop = _popularity(ids)
    anchors = _copurchase(customer_id, ids)
    # 補位的排序依據：recommend 先從近 14 天熱銷榜補，榜上不夠再依近 28 天銷量補
    pad_rank = {r["article_id"]: r["rk"] for r in _rows(
        "SELECT article_id, rk FROM popular WHERE list_contains(?::VARCHAR[], article_id)", [ids])}
    group = " × ".join(v for k, v in labels.items() if v != rec.recall.SEGMENT_UNKNOWN.get(k)) or "store-wide"
    out = {}
    for a in ids:
        r = cand.loc[a].to_dict() if a in cand.index and a not in extra_pad else {}
        f = feats.get(a, {})
        on = lambda s: r.get(f"from_{s}") == 1
        ev: dict = {"sources": [s for s in rec.SOURCES if on(s)] or ["padding"]}
        ev["repurchase"] = ({"days_since_bought": _num(f.get("days_since_bought_item")),
                             "purchase_days_12w": _num(r.get("score_repurchase"))} if on("repurchase") else None)
        ev["segment"] = ({"group": group, "window_days": rec.recall.SEGMENT_DAYS,
                          "rank": _num(r.get("rank_segment"))} if on("segment") else None)
        ev["copurchase"] = {"with": anchors[a]} if on("cooc") and anchors.get(a) else None
        ev["similar_customers"] = {"als_rank": _num(r.get("rank_als"))} if on("als") else None
        shares = {f"{k}_share": _num(f.get(f"pref_{k}"), 3) for k in ("product_type", "colour", "department")}
        ev["history_match"] = shares if any(v is not None for v in shares.values()) else None
        ev["popularity"] = pop[a]
        if ev["sources"] == ["padding"]:
            ev["padding"] = ({"basis": "popular_14d", "rank": _num(pad_rank[a])} if a in pad_rank
                             else {"basis": "sales_28d", "sales_28d": pop[a]["sales_28d"]})
        else:
            ev["padding"] = None
        out[a] = ev
    return out


def reason_text(ev: dict) -> str:
    """推薦理由由證據組成，所以理由裡的每個數字都查得到出處。最多三點。
    數字的寫法跟回覆提示詞要求 LLM 的寫法一致（ranked No. N、in the last N days），事實檢核認得。"""
    out = []
    if ev.get("repurchase"):
        out.append(f"You bought this {ev['repurchase']['days_since_bought']} days ago")
    if ev.get("copurchase"):
        w = ev["copurchase"]["with"]
        other = next((a for a in w if not a["same_product"]), None)
        out.append(f"Often bought together with \u201c{other['name']}\u201d, which you bought" if other
                   else "You bought this style in another colour; the two are often bought together")
    if ev.get("segment"):
        sg = ev["segment"]
        out.append(f"Ranked No. {sg['rank']} in {sg['group']} sales over the last {sg['window_days']} days")
    if ev.get("similar_customers"):
        out.append("Customers with similar taste also bought it")
    hm = ev.get("history_match") or {}
    if (hm.get("product_type_share") or 0) >= 0.2 and len(out) < 3:
        out.append(f"{round(100 * hm['product_type_share'])}% of what you have bought is this type")
    if not out:
        pd_ = ev.get("padding") or {}
        if pd_.get("basis") == "popular_14d":
            out.append(f"Matches your criteria; ranked No. {pd_['rank']} store-wide over the last 14 days")
        elif pd_.get("sales_28d"):
            out.append(f"Matches your criteria; sold {pd_['sales_28d']} in the last 28 days")
        else:
            out.append("Matches your criteria")
    return "; ".join(out[:3])


TEXT_POOL = 60      # 有描述特徵條件時，先向 recommend 多要幾件再篩


def run_recommend(req: dict) -> dict:
    cid = req["customer_id"] or _ANON
    has_text = bool(req["text_attrs"] or req["text_exclude"])
    out = rec.recommend(cid, req["filters"], k=TEXT_POOL if has_text else K)
    ids = _text_keep([it["article_id"] for it in out["items"]], req)[:K]
    extra: list[str] = []
    if has_text and len(ids) < K:
        # 描述特徵篩完不夠：跟 recommend 的補位同一個規則（符合條件、依近 28 天銷量）
        conds, params = filters.to_sql(req["filters"], alias="a", con=_serve_con())
        tc, tp = _text_sql(req["text_attrs"], req["text_exclude"])
        extra = [r["article_id"] for r in _rows(
            "SELECT a.article_id FROM art_c a LEFT JOIN item_feat i USING (article_id) "
            "WHERE NOT list_contains(?::VARCHAR[], a.article_id) AND " + " AND ".join(conds + tc)
            + " ORDER BY coalesce(i.item_sales_28d, 0) DESC, coalesce(i.item_sales_7d, 0) DESC, a.article_id "
            "LIMIT ?", [ids] + params + tp + [K - len(ids)])]
        ids += extra
    by_id = {it["article_id"]: it for it in out["items"]}
    info = _info(extra) if extra else {}
    evs = _rec_evidence(cid, ids, set(extra)) if ids else {}
    cond = _cond_text(req)
    items = []
    for a in ids:
        base = by_id.get(a) or info[a]
        ev = {**evs[a], "constraint_match": _cond_list(req)}
        reason = reason_text(ev)
        if ev["sources"] == ["padding"] and cond:      # 補位沒有個人化證據，理由只講條件與排序依據（D13）
            reason = reason.replace("Matches your criteria", f"Matches your criteria: {cond}", 1)
        items.append({**{k: base.get(k) for k in ("article_id", "name", "product_type", "product_group",
                                                   "colour", "index_group", "approx_price", "price_band")},
                      "reason": reason, "evidence": ev})
    return {"items": items, "note": _note(len(items))}


def _semantic():
    try:
        import semantic
        return semantic
    except ModuleNotFoundError as e:
        raise RuntimeError(f"missing package {e.name}") from e


def run_semantic(req: dict) -> dict:
    """語意檢索（semantic.py，模式用 semantic.DEFAULT_MODE；用不了照片時它自己退回 text）；
    向量沒建時改走推薦引擎，並在 fallback 欄位註明。"""
    try:
        sem = _semantic()
        extra = bool(req["text_attrs"] or req["text_exclude"])
        hits = sem.semantic_search(req["query_en"], req["filters"], k=K * 5 if extra else K)
    except (RuntimeError, FileNotFoundError, ModuleNotFoundError, OSError, duckdb.Error):
        # duckdb.Error：向量檔壞掉（例如只複製了一半）時讀檔會丟這個，一樣改走備援。
        # 備援走推薦引擎：照樣套硬性條件，依個人化分數（訪客是熱銷）排。不用關鍵字硬比對：
        # 「black dress」要求名稱同時有兩個字，會把大部分黑色洋裝漏掉
        out = run_recommend(req)
        out["fallback"] = ("The description search is unavailable, so these are recommended by your criteria "
                           "(the style in your description was not used this time)")
        return out
    ids = _text_keep([h["article_id"] for h in hits], req)[:K]
    # hybrid 的分數是 RRF（約 0.01–0.03），不是相似度，給 LLM 看可能被寫成「3% 相符」，所以不放；
    # 卡片順序本身就是排名
    sim = {h["article_id"]: {"query_en": req["query_en"], "similarity": h["similarity"]}
           if h.get("score_type", "cosine") == "cosine" else {"query_en": req["query_en"]} for h in hits}
    return {"items": _items(ids, "Close to what you described" + _matches(req, _cond_text(req)),
                            req, "semantic", sim),
            "note": _note(len(ids), "semantic")}


def run_catalog(req: dict) -> dict:
    """依名稱找商品（query_tools.search_catalog：只比對名稱，依近 28 天銷量排）。"""
    words = [w for w in re.split(r"\s+", req["keywords_en"].strip()) if w][:5]
    if not words:
        raise ValueError("no keywords to search for")
    k = qt.MAX_K if (req["text_attrs"] or req["text_exclude"]) else K
    rows = qt.search_catalog(req["filters"], words, k=k)
    if not rows and len(words) > 1:
        # 「Becka hoodie」：名稱裡不一定有類別字。改用第一個字（通常是名稱）再找一次
        words = words[:1]
        rows = qt.search_catalog(req["filters"], words, k=k)
    ids = _text_keep([r["article_id"] for r in rows], req)[:K]
    m = {a: {"keywords": words} for a in ids}
    head = f"Name contains \u201c{' '.join(words)}\u201d"
    return {"items": _items(ids, head + _matches(req, _cond_text(req)), req, "keyword", m),
            "note": _note(len(ids), "keyword")}


def run_similar(req: dict) -> dict:
    """以 reference_article 做相似度查詢（D5、D6）。用語意向量；不含它本身與同款其他顏色。"""
    ref = req["reference_article"]
    sem = _semantic()
    try:
        con, _ = sem._search_con(sem.DEFAULT_MODEL)
    except FileNotFoundError as e:
        raise RuntimeError("similar items need the semantic vectors, which have not been built") from e
    conds, params = filters.to_sql(req["filters"], alias="a", con=con)
    tc, tp = _text_sql(req["text_attrs"], req["text_exclude"])
    conds, params = conds + tc, params + tp
    rows = _rows(f"""
        WITH r AS (SELECT e.v, a.product_code FROM vec e JOIN art_c a USING (article_id)
                   WHERE a.article_id = ?)
        SELECT a.article_id, array_inner_product(e.v, r.v) AS similarity
        FROM vec e JOIN art_c a USING (article_id) CROSS JOIN r
        WHERE a.product_code <> r.product_code{"".join(" AND " + c for c in conds)}
        QUALIFY row_number() OVER (PARTITION BY a.product_code
                                   ORDER BY similarity DESC, a.article_id) = 1
        ORDER BY similarity DESC, a.article_id LIMIT {K}
    """, [ref["article_id"]] + params, con=con)
    ids = [r["article_id"] for r in rows]
    m = {r["article_id"]: {"reference_article": ref["article_id"], "similarity": round(r["similarity"], 4)}
         for r in rows}
    head = f"Similar in style to item {ref['index']}, \u201c{ref['name']}\u201d"
    return {"items": _items(ids, head + _matches(req, _cond_text(req)), req, "similar", m),
            "note": _note(len(ids), "similar")}


MAX_VARIANTS = 10     # 同款其他顏色最多列幾個


def run_details(article_ids: list[str]) -> dict:
    """商品細節與同款其他顏色（B08，query_tools.get_item_details）。同款其他顏色也算工具回傳過的商品。"""
    rows = qt.get_item_details(article_ids)
    variants = []
    for r in rows:
        r["other_colours"] = r["other_colours"][:MAX_VARIANTS]
        variants += _items([o["article_id"] for o in r["other_colours"]],
                           f"Another colour of \u201c{r['name']}\u201d",
                           source="same_product")
    return {"details": rows, "variants": variants}


# ═══════════════════════════ 回覆、事實檢核、渲染 ═══════════════════════════

REPLY_SYSTEM = """You are the shopping assistant of the H&M online store. Reply in English, friendly and brief, even if the customer writes in another language.

Each message comes with three things: [Dialogue state], the customer's sentence, and [System result]. The system found the products and keeps the criteria; your job is only to put the result into plain words.

## What to write, by action
- recommend / semantic_search / search_catalog / similar_items: the system shows the whole list as product cards (name, colour, approximate price, reason), so do not go through every item. Comment on the 1–3 items most worth a look.
- Base every comment on the item's evidence: repurchase (bought it N days ago), copurchase (often bought together with which item they bought), segment (ranked No. N in which group's sales over the last N days), similar_customers (customers with similar taste also bought it), history_match (what share of their purchases are this type or colour), popularity (sold N in the last 7 / 28 days), match (how close to the description), constraint_match (which criteria it meets). A null field means there is no such evidence; do not mention it.
- get_item_details: answer from details (fabric, pattern, other colours). If asked about the price, say the approximate price is on the card.
- clarify: ask one question with 2–3 options. missing = category → ask which category; category+budget → ask for the category or the budget (either is enough); which_item → ask which item on the list; no_list → ask what they are looking for; need → ask them to say a little more.
- none: out_of_scope → explain that you can only help find products; nothing_applied → explain from rejected why the change could not be made.

## Always mention
- items is empty: say nothing matched and suggest loosening one criterion (for example the colour or a described feature). Never invent products.
- note is set: say it as it is (for example, only 5 items in the catalog match).
- fallback is set: say the description search was unavailable, so these are recommended by the criteria.
- rejected is set: briefly explain why (for example, already the lowest price band, or a budget can only be set in euros).
- notes contains price_max_assumed_eur: say the budget was taken as euros (approximately).
- error is set: say this feature is unavailable right now and suggest another way.

## Format rules
- Refer to a product only as [[item:ID]], using IDs that appear in the result.
- Do not write product names, product prices or ID numbers (the price is on the card). Do not invent fabrics or features. You may repeat the customer's budget ("all under 30 euros").
- Copy every number (rank, days ago, units sold, %, times) from the evidence; do not estimate it or round it to a different number. The numbers in a sentence must belong to the product named in that sentence. Write shares as percentages (0.33 → 33%).
- Write numbers in these forms so the system can verify them:
  - rank: ranked No. 26 (not #26, 26th or top 26)
  - period: in the last 7 days; time since: 12 days ago
  - sales: sold 168; count: 12 items; times: 7 times; share: 33%
- "the best-selling one", "best seller" and "most popular" are only for the item in list_facts; never compare items yourself. The length of the list is list_facts.count. For a segment rank write "ranked No. N in … sales", not "best-selling".
- For growth or decline, quote the actual sales_7d and sales_prev7d; do not work it out from trend_7d_vs_prev. "growing" only when trend_7d_vs_prev is above 1; "declining" only when it is below 1.
- Price bands: affordable (low), mid-range (mid), premium (high), and only the item's own price_band.
- Do not infer features from a product name (a name with "wide" does not mean a wide fit; "Slim" does not mean slim-fitting). The name is not evidence.
- List results have no product description, so **do not talk about fit, cut, fabric, material, comfort or warmth**. If that might matter to them, invite them to ask for an item's details, without naming those qualities. Only get_item_details has a description that lets you talk about them.
- End with at most one question about adjusting the results (another colour, something similar to an item, the details)."""

# ═══════════════════════════ 對話 ═══════════════════════════

def load_env() -> None:
    """讀 repo 根目錄的 .env，只補環境變數裡沒有的。不印任何值。"""
    path = REPO / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if v and k.strip() not in os.environ:
            os.environ[k.strip()] = v


def make_client():
    load_env()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY not found. Copy .env.example to .env in the repo folder and put your key "
                 "after ANTHROPIC_API_KEY= (never put it in the code).")
    import anthropic
    return anthropic.Anthropic()


class Agent:
    """一段對話。turn() 走完 ①–⑤，回傳渲染好的回覆與每一步的紀錄。"""

    def __init__(self, customer_id: str | None = None, client=None, model: str = MODEL,
                 effort: str = EFFORT):
        self.client, self.model, self.effort = client, model, effort
        self.state = DialogueState(customer_id)
        self.seen: dict[str, dict] = {}         # 整段對話裡引擎回傳過的商品（事實檢核用）
        self.history: list[tuple[str, str]] = []
        self._schema = extract_schema()

    # ---- 給 LLM 看的狀態（不含 customer_id）----
    def state_text(self) -> str:
        st = self.state
        lines = ["[Dialogue state]",
                 "Customer: " + ("signed-in member (has a purchase history)" if st.has_history
                                 else "guest (no purchase history)"),
                 "Current criteria: " + (json.dumps(st.active_slots(), ensure_ascii=False)
                                         if st.active_slots() else "none")]
        if st.last_recommendations:
            lines.append("Last list shown:")
            lines += [f"[{i}] {it['name']} ({it['product_type']} · {it['colour']})"
                      for i, it in enumerate(st.last_recommendations, 1)]
        else:
            lines.append("Last list shown: none")
        lines.append(f"Follow-up questions asked in a row: {st.followups}")
        return "\n".join(lines)

    def _messages(self, last_user: list[dict]) -> list[dict]:
        msgs = []
        for u, a in self.history[-HISTORY_TURNS:]:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a or "(omitted)"}]
        return msgs + [{"role": "user", "content": last_user}]

    def _call(self, system: str, messages: list[dict], fmt: dict | None = None, think: bool = True):
        oc = {"effort": self.effort}
        if fmt:
            oc["format"] = fmt
        kw = {} if think else {"thinking": {"type": "disabled"}}
        resp = self.client.messages.create(
            model=self.model, max_tokens=MAX_TOKENS,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages, output_config=oc, **kw)
        _add_usage(self._usage, resp.usage)
        return resp

    # ---- ① 抽取 ----
    def extract(self, user_text: str) -> dict:
        resp = self._call(EXTRACT_SYSTEM,
                          self._messages([{"type": "text", "text": self.state_text()},
                                          {"type": "text", "text": user_text}]),
                          {"type": "json_schema", "schema": self._schema}, think=THINK_EXTRACT)
        if resp.stop_reason == "refusal":
            return parse_extraction("")
        return parse_extraction(_text(resp))

    # ---- ④ 執行 ----
    def execute(self, action: str, req: dict) -> dict:
        try:
            if action == "recommend":
                return run_recommend(req)
            if action == "semantic_search":
                return run_semantic(req)
            if action == "search_catalog":
                return run_catalog(req)
            if action == "similar_items":
                return run_similar(req)
            if action == "get_item_details":
                ids = [self.state.last_recommendations[i - 1]["article_id"] for i in req["ref_indices"]]
                return run_details(ids)
        except Exception as e:                   # 引擎錯誤不讓對話中斷，交給回覆說明
            return {"items": [], "error": f"{type(e).__name__}: {e}"}
        return {}

    # ---- ⑤ 回覆 ----
    def reply(self, user_text: str, result_for_llm: dict, cards: list[dict] | None = None) -> tuple[str, dict, bool]:
        allow_style = result_for_llm.get("action") == "get_item_details"     # 只有查細節時手上有描述
        budget = (self.state.slots["price_max"] or {}).get("amount")
        bands = self.state.slots["price_band"]
        content = [{"type": "text", "text": self.state_text()}, {"type": "text", "text": user_text},
                   {"type": "text", "text": "[System result]\n" + json.dumps(result_for_llm, ensure_ascii=False,
                                                                    default=str)}]
        msgs = self._messages(content)
        resp = self._call(REPLY_SYSTEM, msgs, think=THINK_REPLY)
        text = _text(resp)
        if resp.stop_reason == "refusal":
            text = "Sorry, I can't help with that. Could you describe the item you're looking for in another way?"
        self._first_violations = {k: v for k, v in check(text, self.seen, cards, allow_style, budget, bands).items()
                                  if v and k != "ok"}
        text = autofix(text, self.seen, cards, allow_style)
        checks = check(text, self.seen, cards, allow_style, budget, bands)
        retried = False
        if not checks["ok"]:                     # B11／D15：重寫一次，還是不過就刪句子
            retried = True
            msgs = msgs + [{"role": "assistant", "content": text or "(empty)"},
                           {"role": "user", "content": "[System] The reply failed the fact check: "
                            + json.dumps({k: v for k, v in checks.items() if v and k != "ok"}, ensure_ascii=False)
                            + ". Rewrite it: refer to products only as [[item:ID]] with IDs from the result; no product "
                              "names, prices or ID numbers; copy numbers from the evidence; \"best-selling\" only for the "
                              "list_facts item; growing / declining must match the trend; price bands must match the "
                              "item's price_band; no fit or fabric talk without a product description."}]
            text = autofix(_text(self._call(REPLY_SYSTEM, msgs, think=THINK_REPLY)), self.seen, cards, allow_style)
            if not check(text, self.seen, cards, allow_style, budget, bands)["ok"]:
                text = strip_violations(text, self.seen, cards, allow_style, budget, bands)
        return text, check(text, self.seen, cards, allow_style, budget, bands), retried

    def turn(self, user_text: str) -> dict:
        t0 = time.perf_counter()
        self._usage = {}
        st = self.state
        before = st.snapshot()

        t_ex = time.perf_counter()
        ex = self.extract(user_text)                                    # ①
        extract_ms = round(1000 * (time.perf_counter() - t_ex))
        slots_before = copy.deepcopy(st.slots)
        _, rejected = st.apply(ex.get("operations") or [])              # ②
        if ex.get("budget_mentioned"):
            st.budget_known = True
        if ex["intent"] == "search" and ex.get("query_en"):
            st.slots["query_en"] = ex["query_en"]
        changed = [k for k in st.slots if st.slots[k] != slots_before[k]]   # 真的有變的欄位
        action, detail = decide(st, ex, changed)                        # ③
        st.pending_search = action == "clarify" and bool(detail.get("for_search"))
        if action == "similar_items":
            n = detail["ref_index"]
            ref = st.last_recommendations[n - 1] if n <= len(st.last_recommendations) else None
            if ref and (st.slots["reference_article"] or {}).get("article_id") != ref["article_id"]:
                st.slots["reference_article"] = {"index": n, "article_id": ref["article_id"], "name": ref["name"]}
                changed = sorted(set(changed) | {"reference_article"})
        req = build_request(st, action, detail, ex)                     # ④
        t1 = time.perf_counter()
        res = self.execute(action, req)
        engine_ms = round(1000 * (time.perf_counter() - t1))

        items = res.get("items", [])
        for it in items + res.get("variants", []):
            self.seen.setdefault(it["article_id"], {}).update({k: v for k, v in it.items() if v is not None})
        listed = action in LIST_ACTIONS and "error" not in res
        if action == "get_item_details":
            cards = [self.seen[d["article_id"]] for d in res.get("details", []) if d["article_id"] in self.seen]
        else:
            cards = items if listed else []

        result_for_llm = {
            "action": action, **detail, "changed": changed,
            "rejected": [{"op": r["op"]["op"], "value": r["op"].get("value") or r["op"].get("amount"),
                          "reason": r["reason"]} for r in rejected],
            "notes": req["notes"], "note": res.get("note"), "fallback": res.get("fallback"),
            "error": res.get("error"),
            "items": [{**{k: it[k] for k in ("article_id", "name", "product_type", "colour", "reason")},
                       "evidence": {k: v for k, v in (it.get("evidence") or {}).items() if k != "model_score"}}
                      for it in items[:K]],
            "details": res.get("details"),
            "list_facts": _list_facts(items[:K]),
        }
        t_re = time.perf_counter()
        text, checks, retried = self.reply(user_text, result_for_llm, cards)   # ⑤
        reply_ms = round(1000 * (time.perf_counter() - t_re))
        shown, cards = render(text, self.seen, cards)

        # 狀態收尾
        if listed:
            st.last_action = action
            st.followups = 0
            if items:                               # 0 件時保留上一份清單，「類似第 N 件」才不會失效
                st.last_recommendations = list(items)
        elif action == "clarify":
            st.followups += 1
        self.history.append((user_text, text))

        return {"user": user_text, "extraction": ex, "changed": changed, "rejected": rejected,
                "action": action, "detail": detail, "request": req, "result": res,
                "reply": shown, "raw": text, "cards": cards,
                "checks": {**checks, "first_pass_failed": retried, "first_pass": self._first_violations},
                "state_before": before, "state_after": st.snapshot(), "slots": st.active_slots(),
                "followups": st.followups, "usage": self._usage, "cost_usd": _cost(self._usage),
                "extract_ms": extract_ms, "engine_ms": engine_ms, "reply_ms": reply_ms,
                "ms": round(1000 * (time.perf_counter() - t0))}


def _list_facts(items: list[dict]) -> dict | None:
    """清單內的比較（誰賣最多），由程式算好給 LLM，避免它自己比錯（例：說 59 件的最好賣，其實有 63 件的）。"""
    pops = [(it["article_id"], (it.get("evidence") or {}).get("popularity") or {}) for it in items]
    if not pops:
        return None
    out = {"count": len(items)}
    for k in ("sales_7d", "sales_28d"):
        vals = [(a, p.get(k)) for a, p in pops if p.get(k) is not None]
        if vals:
            top = max(v for _, v in vals)
            out[f"top_{k}"] = {"article_ids": [a for a, v in vals if v == top], "value": top}
    return out


def _text(resp) -> str:
    return "".join(b.text for b in resp.content if b.type == "text") if resp else ""


def _is_question(text: str) -> bool:
    return "？" in text or "?" in text


def _add_usage(acc: dict, u) -> None:
    for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
        acc[k] = acc.get(k, 0) + (getattr(u, k, 0) or 0)


def _cost(u: dict) -> float:
    return round((u.get("input_tokens", 0) * PRICE_IN
                  + u.get("cache_read_input_tokens", 0) * PRICE_IN * CACHE_READ_X
                  + u.get("cache_creation_input_tokens", 0) * PRICE_IN * CACHE_WRITE_X
                  + u.get("output_tokens", 0) * PRICE_OUT) / 1e6, 6)


# ═══════════════════════════ 評估 ═══════════════════════════

ROUTE = {"recommend": "recommend", "semantic_search": "semantic_search", "search_catalog": "search_catalog",
         "similar_items": "similar_items", "get_item_details": "get_item_details",
         "clarify": "clarify", "none": "clarify"}


def _pairs(c: dict) -> set:
    return {(k, str(v).lower()) for k, vs in (c or {}).items()
            if k in FORM_FIELDS + ["text_attrs", "text_exclude"] for v in (vs or [])}


def _known_customer() -> str:
    """評估用的會員：購買紀錄 30–60 筆的第一位，固定下來每次都一樣。"""
    return _serve_con().execute("""
        SELECT customer_id FROM tx_c GROUP BY customer_id
        HAVING count(*) BETWEEN 30 AND 60 ORDER BY customer_id LIMIT 1""").fetchone()[0]


def eval_routing(path: Path, client, limit: int | None = None, effort: str = EFFORT) -> None:
    """每句話開一段新對話：看程式最後決定的動作，以及狀態裡的條件。"""
    cases = [json.loads(l) for l in path.read_text().splitlines() if l.strip()][:limit]
    member = _known_customer()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, tp, fp, fn, ok = [], 0, 0, 0, 0
    for c in cases:
        r = Agent(member if c["customer"] == "member" else None, client, effort=effort).turn(c["text"])
        route = ROUTE[r["action"]]
        hit = route in c["route"]
        ok += hit
        got, want = _pairs(r["slots"]), _pairs(c.get("constraints", {}))
        if "clarify" not in c["route"]:
            tp += len(got & want); fp += len(got - want); fn += len(want - got)
        rows.append({"id": c["id"], "text": c["text"], "want": c["route"], "got": route, "hit": hit,
                     "intent": r["extraction"]["intent"], "ops": r["extraction"].get("operations"),
                     "want_c": sorted(want), "got_c": sorted(got), "query": r["request"]["query_en"],
                     "ms": r["ms"], "cost": r["cost_usd"], "checks_ok": r["checks"]["ok"],
                     "first_pass": r["checks"]["first_pass"]})
        print(f"{'✓' if hit else '✗'} {c['id']:>3} {route:<16} {c['text']}")
    prec = tp / (tp + fp) if tp + fp else 1.0
    recl = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * recl / (prec + recl) if prec + recl else 0.0
    ms = sorted(r["ms"] for r in rows)
    summary = {"n": len(rows), "routing_acc": round(ok / len(rows), 3), "slot_precision": round(prec, 3),
               "slot_recall": round(recl, 3), "slot_f1": round(f1, 3),
               "p95_ms": ms[min(len(ms) - 1, int(0.95 * len(ms)))],
               "hallucination_rate": round(hallucination_rate([r["first_pass"] for r in rows]), 3),
               "final_check_failed": sum(not r["checks_ok"] for r in rows),
               "cost_usd": round(sum(r["cost"] for r in rows), 4), "model": MODEL, "effort": effort}
    out = OUT_DIR / f"routing_{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1, default=str))
    print("\n" + json.dumps(summary, ensure_ascii=False))
    print(f"驗收門檻：分流 ≥ 0.90、條件 F1 ≥ 0.85、p95 ≤ 5000 ms。明細：{out}")


def _assert(r: dict, a: dict) -> list[str]:
    """BDD 斷言。r 是最後一輪的結果。回傳沒過的項目。"""
    fails, slots, ops = [], r["state_after"]["slots"], r["extraction"].get("operations") or []
    if "action" in a and r["action"] not in a["action"]:
        fails.append(f"動作應為 {a['action']}，實際 {r['action']}")
    if r["action"] in a.get("not_action", []):
        fails.append(f"動作不該是 {r['action']}")
    for k, vs in a.get("slots_has", {}).items():
        for v in vs:
            if v.lower() not in [x.lower() for x in slots.get(k) or []]:
                fails.append(f"狀態 {k} 應含 {v}，實際 {slots.get(k)}")
    for k, vs in a.get("slots_lacks", {}).items():
        for v in vs:
            if v.lower() in [x.lower() for x in slots.get(k) or []]:
                fails.append(f"狀態 {k} 不該含 {v}")
    for k in a.get("slots_empty", []):
        if slots.get(k):
            fails.append(f"狀態 {k} 應為空，實際 {slots.get(k)}")
    for want in a.get("ops_has", []):
        if not any(all(o.get(k) == v for k, v in want.items()) for o in ops):
            fails.append(f"抽取的操作應含 {want}，實際 {ops}")
    if "ref_index" in a and r["detail"].get("ref_index") != a["ref_index"]:
        fails.append(f"ref_index 應為 {a['ref_index']}，實際 {r['detail'].get('ref_index')}")
    if "followups" in a and r["followups"] != a["followups"]:
        fails.append(f"追問輪數應為 {a['followups']}，實際 {r['followups']}")
    if "cards" in a and len(r["cards"]) != a["cards"]:
        fails.append(f"商品卡應為 {a['cards']} 張，實際 {len(r['cards'])}")
    if "question" in a and _is_question(r["raw"]) != a["question"]:
        fails.append(f"{'應該' if a['question'] else '不該'}是問句")
    if "mentions" in a and not any(w in r["raw"] for w in a["mentions"]):
        fails.append(f"回覆應提到 {a['mentions']} 其中之一")
    if not r["checks"]["ok"]:
        fails.append(f"事實檢核沒過：{r['checks']}")
    return fails


def run_bdd(path: Path, client, effort: str = EFFORT, repeats: int = 3, only: str | None = None) -> None:
    """LLM 行為的驗收條件（🤖）：每條跑 repeats 次，全過才算過。"""
    cases = [c for c in json.loads(path.read_text()) if not only or c["id"] == only]
    member = _known_customer()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report, passed, drafts = [], 0, []
    for c in cases:
        runs = []
        for _ in range(repeats):
            a = Agent(member if c["customer"] == "member" else None, client, effort=effort)
            for u in c["given_turns"]:
                drafts.append(a.turn(u)["checks"]["first_pass"])
            r = a.turn(c["when"])
            drafts.append(r["checks"]["first_pass"])
            runs.append({"fails": _assert(r, c["then"]), "reply": r["raw"], "action": r["action"],
                         "extraction": r["extraction"], "slots": r["slots"], "ms": r["ms"]})
        ok = all(not x["fails"] for x in runs)
        passed += ok
        print(f"{'✓' if ok else '✗'} {c['id']} {c['title']}"
              + ("" if ok else "\n    " + "\n    ".join(f for x in runs for f in x["fails"])))
        report.append({**c, "pass": ok, "runs": runs})
    out = OUT_DIR / f"bdd_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str))
    print(f"\n{passed}/{len(cases)} 條通過（每條 {repeats} 次都過才算）。"
          f"幻覺率（第一稿有事實錯誤）{hallucination_rate(drafts):.1%}，共 {len(drafts)} 則回覆。明細：{out}")


def run_scenarios(path: Path, client, effort: str = EFFORT) -> None:
    """多輪劇本：逐字稿寫成 Markdown，人工看過再打分。"""
    scen = json.loads(path.read_text())
    member = _known_customer()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"scenarios_{time.strftime('%Y%m%d_%H%M%S')}.md"
    md, bad, drafts = [], 0, []
    for s in scen:
        a = Agent(member if s["customer"] == "member" else None, client, effort=effort)
        md.append(f"## {s['id']} {s['title']}\n\n使用者：{s['customer']}　看什麼：{s['expect']}\n")
        for u in s["turns"]:
            r = a.turn(u)
            bad += not r["checks"]["ok"]
            drafts.append(r["checks"]["first_pass"])
            md.append(f"**使用者**：{u}\n\n"
                      f"抽取：`{json.dumps({k: r['extraction'][k] for k in ('intent', 'operations')}, ensure_ascii=False)}`\n\n"
                      f"動作：{r['action']} {r['detail'] or ''}　改動：{r['changed']}"
                      + (f"　拒絕：{[x['reason'] for x in r['rejected']]}" if r["rejected"] else "") + "\n\n"
                      f"**助理**：\n\n{r['reply']}\n\n"
                      f"<sub>{r['ms']} ms（引擎 {r['engine_ms']}）・${r['cost_usd']}・條件 {r['slots']}・"
                      f"追問 {r['followups']}・檢核 {'OK' if r['checks']['ok'] else r['checks']}</sub>\n")
        print(f"完成 {s['id']} {s['title']}")
    out.write_text("\n".join(md))
    print(f"逐字稿：{out}　事實檢核未過的發言：{bad}　"
          f"幻覺率（第一稿有事實錯誤）{hallucination_rate(drafts):.1%}，共 {len(drafts)} 則")


# ═══════════════════════════ 自我檢查（不呼叫 LLM）═══════════════════════════

class _B:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _FakeClient:
    """照劇本回應的假模型：抽取那一步回 JSON，回覆那一步回文字。"""

    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.messages = self

    def create(self, **kw):
        self.calls.append(copy.deepcopy(kw))
        return self.script.pop(0)


def _resp(text: str):
    return _B(content=[_B(type="text", text=text)], stop_reason="end_turn",
              usage=_B(input_tokens=100, output_tokens=20, cache_read_input_tokens=0,
                       cache_creation_input_tokens=0))


def _ex(intent, ops=(), personal=False, budget=False, query="", kw="", refs=(), style=True):
    return _resp(json.dumps({"intent": intent, "personal_request": personal, "budget_mentioned": budget,
                             "style_preference": style,
                             "operations": [_op(*o) if isinstance(o, tuple) else o for o in ops],
                             "query_en": query, "keywords_en": kw, "ref_indices": list(refs)}))


def _op(op, field="", value="", amount=0, currency=""):
    return {"op": op, "field": field, "value": value, "amount": amount, "currency": currency}


def selftest() -> None:
    fails = []

    def ok(name, cond, detail=""):
        print(f"{'✓' if cond else '✗'} {name}{'：' + str(detail)[:300] if detail and not cond else ''}")
        if not cond:
            fails.append(name)

    member = _known_customer()

    print("── Contract A：抽取 schema")
    sch = extract_schema()

    def walk(s):
        if s.get("type") == "object":
            yield s
            for p in s["properties"].values():
                yield from walk(p)
        if s.get("type") == "array":
            yield from walk(s["items"])

    objs = list(walk(sch))
    ok("每個 object 都有 additionalProperties: false", all(o.get("additionalProperties") is False for o in objs))
    ok("每個 object 的屬性全部必填", all(set(o["required"]) == set(o["properties"]) for o in objs))
    vals = set(sch["properties"]["operations"]["items"]["properties"]["value"]["enum"])
    ok("值的選項 = 資料裡的分類 + 描述特徵", {"Dress", "Black", "sleeveless", "Garment Upper body"} <= vals
       and "Sleeveless" not in vals and "Red Dress" not in vals)
    ok("B15 schema 沒有顧客欄位", "customer" not in json.dumps(sch))
    ok("抽取壞掉時當成 unclear", parse_extraction("not json")["intent"] == "unclear")

    print("── Contract B：狀態管理器（合併規則）")
    st = DialogueState(None)
    st.apply([_op("set", "product_type", "Dress"), _op("set", "colour", "Black"),
              _op("set_price_max", amount=20, currency="EUR"), _op("exclude", "text_attrs", "sleeveless")])
    ok("範例：20 歐元以下的黑色洋裝、不要無袖",
       st.slots["product_type"] == ["Dress"] and st.slots["colour"] == ["Black"]
       and st.slots["price_max"] == {"amount": 20, "currency": "EUR"} and st.slots["text_exclude"] == ["sleeveless"])
    before = copy.deepcopy(st.slots)
    changed, _ = st.apply([_op("set", "colour", "White")])
    ok("「換成白色」只改 colour，預算與排除條件都還在",
       st.slots["colour"] == ["White"] and all(st.slots[k] == before[k] for k in st.slots if k != "colour")
       and changed == ["colour", "colour_exclude"], changed)
    st.apply([_op("set", "colour", "Black")])
    st.apply([_op("exclude", "colour", "Black")])
    ok("D7 原本要黑色、說不要黑色 → colour 拿掉、colour_exclude 加上",
       st.slots["colour"] == [] and st.slots["colour_exclude"] == ["Black"])
    st.apply([_op("unexclude", "colour", "Black")])
    ok("D7 「黑色也可以」→ 從排除清單拿掉", st.slots["colour_exclude"] == [])
    st.apply([_op("set", "colour", "White"), _op("add", "colour", "beige")])
    ok("「白色或米色」→ 兩個值、大小寫對齊資料", st.slots["colour"] == ["White", "Beige"])
    st.apply([_op("set", "text_attrs", "hood"), _op("set", "text_attrs", "short sleeve"),
              _op("set", "text_attrs", "long sleeve")])
    ok("B07 換成長袖：同組的短袖被取代，連帽保留", sorted(st.slots["text_attrs"]) == ["hood", "long sleeve"])
    st.apply([_op("exclude", "text_attrs", "long sleeve")])
    ok("排除描述特徵時從要求清單拿掉", "long sleeve" not in st.slots["text_attrs"]
       and "long sleeve" in st.slots["text_exclude"])
    st.apply([_op("set", "product_group", "Garment Upper body"), _op("set", "product_type", "Trousers")])
    ok("換類別：大類細類整組取代，不會變成「上衣或褲子」",
       st.slots["product_group"] == [] and st.slots["product_type"] == ["Trousers"])
    st.apply([_op("set", "colour", "Blue"), _op("set", "product_group", "Shoes"), _op("reset")])
    ok("B17 reset 永遠先做：換主題後只剩這句話的條件",
       st.active_slots() == {"product_group": ["Shoes"], "colour": ["Blue"]}, st.active_slots())
    _, rej = st.apply([_op("set", "colour", "Rainbow"), _op("set", "product_type", "Red Dress"),
                       _op("exclude", "product_type", "Dress"), _op("set_price_max", amount=30, currency="USD")])
    ok("對不上資料的值、不支援的排除、非歐元預算都被拒絕並說明原因",
       len(rej) == 4 and st.active_slots() == {"product_group": ["Shoes"], "colour": ["Blue"]}, rej)
    st.apply([_op("cheaper")])
    ok("D20 便宜一點（還沒設價格帶）→ 平價", st.slots["price_band"] == ["low"])
    _, rej = st.apply([_op("cheaper")])
    ok("D20 已是最便宜的價格帶再說便宜一點 → 拒絕並說明", st.slots["price_band"] == ["low"]
       and "lowest" in rej[0]["reason"], rej)
    st.apply([_op("pricier")])
    ok("D20 貴一點 → 往上一段", st.slots["price_band"] == ["mid"])

    print("── 決策（追問政策與動作）")
    anon, mem = DialogueState(None), DialogueState(member)
    E = lambda intent, **k: {"intent": intent, "personal_request": k.get("p", False),
                             "budget_mentioned": False, "style_preference": k.get("style", True),
                             "operations": [], "query_en": k.get("q", ""),
                             "keywords_en": k.get("kw", ""), "ref_indices": k.get("refs", [])}
    ok("B01 訪客沒類別沒預算 → 追問", decide(anon, E("recommend"), [])[0] == "clarify")
    anon.budget_known = True
    ok("D2 訪客只缺類別（有預算）→ 不追問", decide(anon, E("recommend"), [])[0] == "recommend")
    anon = DialogueState(None)
    anon.apply([_op("set", "product_type", "Dress")])
    ok("B14 訪客只缺預算 → 不追問", decide(anon, E("recommend"), [])[0] == "recommend")
    ok("B03a 會員說適合我 → 不追問", decide(mem, E("recommend", p=True), [])[0] == "recommend")
    ok("B03b 會員沒授權沒類別 → 追問類別", decide(mem, E("recommend"), []) == ("clarify", {"missing": ["category"]}))
    mem.followups = 3
    ok("B13 追問 3 輪後 → 不再追問", decide(mem, E("recommend"), [])[0] == "recommend"
       and decide(mem, E("unclear"), [])[0] == "recommend")
    mem.followups = 0
    ok("離題 → 不處理", decide(mem, E("out_of_scope"), [])[0] == "none")
    ok("B18 只說便宜一點（沒有生效的改動）→ 不呼叫引擎", decide(mem, E("refine"), [])[0] == "none")
    mem.last_recommendations = [{"article_id": str(i), "name": "x"} for i in range(12)]
    mem.last_action = "semantic_search"
    ok("refine → 用新條件重跑上一個動作", decide(mem, E("refine"), ["colour"])[0] == "semantic_search")
    ok("B06 類似第 2 件", decide(mem, E("similar", refs=[2]), []) == ("similar_items", {"ref_index": 2}))
    ok("B06 第 99 件超出清單 → 追問", decide(mem, E("similar", refs=[99]), [])[0] == "clarify")
    ok("B08 第 3 件有別的顏色嗎 → 細節", decide(mem, E("item_info", refs=[3]), [])[0] == "get_item_details")
    st_dress = DialogueState(member)
    st_dress.apply([_op("set", "product_type", "Dress")])
    st5 = DialogueState(member)
    st5.apply([_op("set", "product_type", "Trousers"), _op("set", "colour", "Red")])
    ok("問題 5：只有類別加顏色（沒有風格描述）→ 走推薦引擎，不繞語意檢索",
       decide(st5, E("search", q="red trousers", style=False), ["colour"])[0] == "recommend"
       and decide(st_dress, E("search", q="flowy chiffon dress"), [])[0] == "semantic_search")
    sf = DialogueState(member)
    a_, d_ = decide(sf, E("search", q="dark formal modest clothing"), [])
    ok("只講場合、沒類別（for funeral）→ 先追問類別", a_ == "clarify" and d_.get("for_search") is True, (a_, d_))
    sf.slots["query_en"], sf.pending_search = "dark formal modest clothing", True
    sf.apply([_op("set", "product_type", "Dress")])
    ok("追問後補上類別（a dress）→ 用記住的描述做語意檢索",
       decide(sf, E("recommend"), ["product_type"])[0] == "semantic_search"
       and decide(sf, E("search"), ["product_type"])[0] == "semantic_search")
    sf.pending_search = False
    ok("沒有待辦的語意檢索 → 照原本的追問政策", decide(sf, E("recommend"), ["product_type"])[0] == "recommend")
    sf.followups = 3
    ok("追問 3 輪後只講場合 → 不再追問，直接語意檢索",
       decide(DialogueState(member), E("search", q="x"), [])[0] == "clarify"
       and decide(sf, E("search", q="x"), [])[0] == "semantic_search")
    ok("B08b 沒說哪一件、清單有 12 件 → 問第幾件",
       decide(mem, E("item_info"), []) == ("clarify", {"missing": ["which_item"]}))

    print("── Contract C／D：請求與引擎")
    st = DialogueState(member)
    st.apply([_op("set", "product_group", "Garment Upper body"), _op("exclude", "colour", "Black"),
              _op("set", "text_attrs", "long sleeve"), _op("set_price_max", amount=20, currency="EUR")])
    req = build_request(st, "recommend", {}, E("recommend"))
    ok("請求：硬性條件（含價格上限，歐元）、描述條件分開",
       req["filters"] == {"product_group": ["Garment Upper body"], "colour_exclude": ["Black"], "price_max": 20}
       and req["text_attrs"] == ["long sleeve"] and req["notes"] == [], req)
    res = run_recommend(req)
    descs = _rows("SELECT detail_desc, perceived_colour_master_name AS c FROM art_c "
                  "WHERE list_contains(?::VARCHAR[], article_id)", [[i["article_id"] for i in res["items"]]])
    ok("硬性條件：12 件都是上衣、非黑色、描述含 long sleeve、約 €20 以內",
       len(descs) == 12 and all(d["c"] != "Black" and "long sleeve" in d["detail_desc"].lower() for d in descs)
       and all(i["approx_price"] is not None and i["approx_price"] <= 20 for i in res["items"]))
    ok("B10 每件都有理由", all(i["reason"] for i in res["items"]))
    st2 = DialogueState(None)
    st2.apply([_op("set", "product_type", "Dress"), _op("exclude", "text_attrs", "sleeveless")])
    r2 = run_recommend(build_request(st2, "recommend", {}, E("recommend")))
    bad = _rows("SELECT count(*) AS n FROM art_c WHERE list_contains(?::VARCHAR[], article_id) "
                "AND detail_desc ILIKE '%sleeveless%'", [[i["article_id"] for i in r2["items"]]])[0]["n"]
    ok("「不要無袖」：結果沒有無袖的", len(r2["items"]) == 12 and bad == 0)
    req_kw = {**req, "keywords_en": "denim shorts", "filters": {}, "text_attrs": [], "text_exclude": []}
    ok("名稱／關鍵字查詢有結果", len(run_catalog(req_kw)["items"]) > 0)
    sem = run_semantic({**req_kw, "query_en": "denim shorts"})
    ok("語意檢索不能用時改走推薦引擎、照樣 12 件", (sem.get("fallback") is not None and len(sem["items"]) == 12)
       or sem.get("fallback") is None, sem.get("fallback"))
    d = run_details([res["items"][0]["article_id"]])
    code = _rows("SELECT product_code FROM art_c WHERE article_id = ?", [res["items"][0]["article_id"]])[0]["product_code"]
    vcodes = {x["product_code"] for x in _rows("SELECT product_code FROM art_c WHERE list_contains(?::VARCHAR[], article_id)",
                                               [[v["article_id"] for v in d["variants"]]])}
    ok("B08 其他顏色都是同款、不含本身", vcodes <= {code} and d["details"][0]["description"])

    print("── Contract D：結構化證據")
    con = _serve_con()
    sample = [x[0] for x in con.execute("SELECT customer_id FROM (SELECT DISTINCT customer_id FROM tx_c) "
                                        "USING SAMPLE 40 (reservoir, 5)").fetchall()]
    keys = {"sources", "repurchase", "segment", "copurchase", "similar_customers",
            "history_match", "popularity", "padding", "constraint_match"}
    all_items, bad_reason, bad_anchor = [], [], []
    for cid in sample:
        st_ = DialogueState(cid)
        for it in run_recommend(build_request(st_, "recommend", {}, E("recommend", p=True)))["items"]:
            all_items.append(it)
            # 只看數字：理由是程式產生的，會引用共購的商品名稱（可能剛好包含這件的名稱），不算 LLM 寫名稱
            c_ = check(f"[[item:{it['article_id']}]]{it['reason']}", {it["article_id"]: it})
            if c_["unsupported_numbers"] or c_["unsupported_claims"]:
                bad_reason.append((it["reason"], c_))
            for a in (it["evidence"]["copurchase"] or {}).get("with", []):
                if not con.execute("SELECT count(*) FROM tx_c WHERE customer_id = ? AND article_id = ?",
                                   [cid, a["article_id"]]).fetchone()[0]:
                    bad_anchor.append(a)
    ok(f"{len(all_items)} 件推薦都有完整的 evidence 欄位", all(keys <= set(i["evidence"]) for i in all_items))
    ok("每個理由裡的數字都查得到 evidence（理由由證據產生）", not bad_reason, bad_reason[:2])
    ok("共購證據的「一起買的商品」真的是這位顧客買過的", not bad_anchor and
       any(i["evidence"]["copurchase"] for i in all_items), bad_anchor[:2])
    ok("來源標記與證據一致（標了 cooc 就有 copurchase，標了 repurchase 就有天數）",
       all(("cooc" in i["evidence"]["sources"]) == bool(i["evidence"]["copurchase"])
           and ("repurchase" in i["evidence"]["sources"]) == bool(i["evidence"]["repurchase"]) for i in all_items))
    anon_items = run_recommend(build_request(DialogueState(None), "recommend", {}, E("recommend")))["items"]
    ok("訪客沒有購買紀錄 → history_match 是 null", all(i["evidence"]["history_match"] is None for i in anon_items))
    st_ = DialogueState(None)
    st_.apply([_op("set", "index_group", "Menswear"), _op("set", "product_type", "Sneakers"), _op("set", "colour", "Red")])
    pad = run_recommend(build_request(st_, "recommend", {}, E("recommend")))["items"]
    pop_ranks = [i["evidence"]["padding"]["rank"] for i in pad
                 if (i["evidence"]["padding"] or {}).get("basis") == "popular_14d"]
    ok("問題 2：補位理由講的是實際排序依據，順序對得上（熱銷名次遞增）",
       pop_ranks == sorted(pop_ranks) and all(("ranked No." in i["reason"]) == (i["evidence"]["padding"] or {}).get("basis")
                                              .__eq__("popular_14d") for i in pad if i["evidence"]["sources"] == ["padding"]),
       [i["reason"] for i in pad[:4]])
    ok("補位商品不會被說成熱銷（零銷量時不提銷量）",
       pad and all("ranked" not in i["reason"] for i in pad if i["evidence"]["sources"] == ["padding"])
       and all("sold 0 " not in i["reason"] for i in pad), [i["reason"] for i in pad[:3]])
    kw = run_catalog({**build_request(DialogueState(member), "search_catalog", {}, E("find_by_name")),
                      "keywords_en": "denim"})["items"]
    ok("搜尋結果也有 evidence：來源、銷量、會員的購買吻合度",
       kw and all(i["evidence"]["sources"] == ["keyword"] and i["evidence"]["popularity"]
                  and i["evidence"]["history_match"] is not None for i in kw))
    # 數字要綁在提到的那件商品上
    seg_items = [i for i in all_items if i["evidence"]["segment"]]
    A, B = next(((x, y) for x in seg_items for y in seg_items
                 if x["evidence"]["segment"]["rank"] != y["evidence"]["segment"]["rank"]), (None, None))
    if A:
        sn = {A["article_id"]: A, B["article_id"]: B}
        ra, rb = A["evidence"]["segment"]["rank"], B["evidence"]["segment"]["rank"]
        ok("B11 用對自己的排名 → 放行", check(f"[[item:{A['article_id']}]] is ranked No. {ra} in sales.", sn)["ok"])
        ok("B11 把 B 的排名講成 A 的 → 擋下",
           not check(f"[[item:{A['article_id']}]] is ranked No. {rb} in sales.", sn)["ok"])
    # recommend.py 用組員版：證據在 agent 重建，要跟 recommend() 的來源一致
    out3 = rec.recommend(member, {"product_type": ["Trousers"], "colour": ["Red"]})
    st3 = DialogueState(member)
    st3.apply([_op("set", "product_type", "Trousers"), _op("set", "colour", "Red")])
    r3 = run_recommend(build_request(st3, "recommend", {}, E("recommend")))
    ok("Contract D：agent 重建的來源與 recommend() 回傳的一致、順序相同",
       [i["article_id"] for i in r3["items"]] == [i["article_id"] for i in out3["items"]]
       and all(a["evidence"]["sources"] == b["sources"] for a, b in zip(r3["items"], out3["items"])),
       [(a["evidence"]["sources"], b["sources"]) for a, b in zip(r3["items"], out3["items"])])
    pads = [i for i in r3["items"] if i["evidence"]["sources"] == ["padding"]]
    ranks = [i["evidence"]["padding"]["rank"] for i in pads if i["evidence"]["padding"]["basis"] == "popular_14d"]
    ok("補位理由講實際排序依據，名次跟清單順序一致", ranks == sorted(ranks)
       and all("Matches your criteria:" in i["reason"] for i in pads), ranks)
    # 問題 1：比較級與趨勢
    cards12 = all_items[:12]
    sn12 = {i["article_id"]: i for i in cards12}
    best = max(cards12, key=lambda i: i["evidence"]["popularity"]["sales_7d"] or 0)
    worse = min(cards12, key=lambda i: i["evidence"]["popularity"]["sales_7d"] or 0)
    ok("問題 1：說清單裡真正賣最多的那件「最好賣」→ 放行", check(f"[[item:{best['article_id']}]] is the best-selling one.", sn12, cards12)["ok"])
    ok("問題 1：說不是最多的那件「最好賣」→ 擋下", not check(f"[[item:{worse['article_id']}]] is the best-selling one.", sn12, cards12)["ok"])
    down = next((i for i in all_items if (i["evidence"]["popularity"]["trend_7d_vs_prev"] or 1) < 1), None)
    if down:
        ok("問題 1：銷量在下滑的說成「成長」→ 擋下",
           not check(f"Sales of [[item:{down['article_id']}]] are growing.", {down["article_id"]: down}, [down])["ok"])
    ok("問題 4：清單回覆講版型、材質（沒有描述可依據）→ 擋下；查細節時可以講",
       not check(f"[[item:{best['article_id']}]] has a slim-fit cut.", sn12, cards12)["ok"]
       and check(f"[[item:{best['article_id']}]] has a slim-fit cut.", sn12, cards12, allow_style=True)["ok"])
    fixed = autofix(f'I recommend "{best["name"]}". It has a slim-fit cut.', sn12, cards12)
    # 同名的有好幾件（同款不同色）時，名稱對到清單裡排最前面那件。樣本是隨機抽的，所以要照規則算期望值
    first_same = next(c["article_id"] for c in cards12 if c["name"].lower() == best["name"].lower())
    ok("autofix：名稱自動換成 [[item:編號]]、款式說法那句刪掉，修完通過檢核",
       f"[[item:{first_same}]]" in fixed and "slim-fit" not in fixed and check(fixed, sn12, cards12)["ok"], fixed)
    ok("問題 4：回覆直接寫商品名稱 → 擋下", not check(f"I recommend {best['name']} for you.", sn12, cards12)["ok"]
       if len(best["name"]) >= 4 else True)
    ok("「找到 13 件」（清單只有 12 件）→ 擋下；「這 12 件」→ 放行",
       not check("I found 13 items.", sn12, cards12)["ok"] and check("I found 12 items.", sn12, cards12)["ok"])
    ok("「第 3 件」是編號，不當成數量檢查", check("Item 3 is worth a look.", sn12, cards12)["ok"])
    ok("前 7 天實際銷量有放進證據", all("sales_prev7d" in i["evidence"]["popularity"] for i in all_items[:12]))
    ok("B11 編造的銷量 → 擋下", not check("It sold 99999 in the last 7 days.", {i["article_id"]: i for i in all_items[:12]})["ok"])

    print("── 事實檢核與渲染")
    seen = {i["article_id"]: i for i in res["items"]}
    ok("B11 幻覺編號被抓到", check("Have a look at [[item:0999999999]]", seen)["hallucinated_ids"] == ["0999999999"])
    ok("B11 文字價格被抓到", not check("It costs about €19.99", seen)["ok"] and not check("Only 199 euros", seen)["ok"])
    ok("B11 不存在的排名被抓到", not check("It is ranked No. 999 in sales", seen)["ok"])
    txt, cards = render(f"Have a look at [[item:{res['items'][0]['article_id']}]].", seen, res["items"])
    ok("B10 12 張卡都有理由、佔位符換成名稱", len(cards) == 12 and txt.count("Why:") == 12 and "[[item" not in txt)
    ok("D15 刪掉違規句子", strip_violations("The first sentence is fine. This one costs €20. The last one is fine too.", seen)
       == "The first sentence is fine. The last one is fine too.")

    print("── 整輪流程（假模型）")
    fc = _FakeClient([_ex("recommend", [("set", "product_type", "Dress"), ("set", "colour", "Black"),
                                        _op("set_price_max", amount=20, currency="EUR"),
                                        ("exclude", "text_attrs", "sleeveless")], budget=True),
                      _resp("Here are some black dresses under 20 euros.")])
    ag = Agent(None, fc)
    r = ag.turn("Find me a black dress under 20 euros, not sleeveless.")
    ok("範例整輪：推薦、12 張卡、狀態正確",
       r["action"] == "recommend" and len(r["cards"]) == 12 and r["slots"]["text_exclude"] == ["sleeveless"]
       and r["request"]["filters"].get("price_max") == 20
       and all(c["approx_price"] is not None and c["approx_price"] <= 20 for c in r["cards"]), r["action"])
    ok("抽取用了 JSON schema、回覆沒有", "format" in fc.calls[0]["output_config"] and "format" not in fc.calls[1]["output_config"])
    ok("系統提示詞有快取標記", all("cache_control" in c["system"][0] for c in fc.calls))
    reply_in = fc.calls[1]["messages"][-1]["content"][2]["text"]
    ok("回覆那一步拿到結果與條件", "[System result]" in reply_in and "under about €20" in reply_in)
    first_list = [i["article_id"] for i in ag.state.last_recommendations]
    fc.script = [_ex("refine", [("set", "colour", "White")]), _resp("Here they are in white.")]
    r = ag.turn("White instead")
    ok("「換成白色」整輪：只改顏色、重跑推薦、清單更新",
       r["changed"] == ["colour"] and r["slots"]["product_type"] == ["Dress"]
       and r["slots"]["text_exclude"] == ["sleeveless"] and r["slots"]["price_max"]["amount"] == 20
       and r["action"] == "recommend" and all(c["colour"] == "White" for c in r["cards"]), r["slots"])
    fc.script = [_ex("similar", refs=[2]), _resp("Here are some similar ones.")]
    want_ref = ag.state.last_recommendations[1]["article_id"]
    r = ag.turn("Something similar to the second one")
    # 結果要看這台電腦有沒有建語意向量（python semantic.py build），兩種情況各驗各的
    import semantic
    if semantic._vec_path(semantic.DEFAULT_MODEL).exists():
        cards = r["result"].get("items") or []
        ok("B06 reference_article 是最近清單的第 2 件；有向量時回相似商品、不含它自己",
           r["slots"]["reference_article"]["article_id"] == want_ref and not r["result"].get("error")
           and cards and want_ref not in {c["article_id"] for c in cards}, r["result"])
    else:
        ok("B06 reference_article 是最近清單的第 2 件；向量沒建時回錯誤、清單保留",
           r["slots"]["reference_article"]["article_id"] == want_ref and r["result"].get("error")
           and len(ag.state.last_recommendations) == 12, r["result"])
    fc.script = [_ex("item_info", refs=[3]), _resp("Item 3 comes in other colours.")]
    r = ag.turn("Does the third one come in other colours?")
    ok("B08 整輪：查細節、不推薦", r["action"] == "get_item_details" and r["result"]["details"])
    # B09
    fc = _FakeClient([_ex("recommend", [("set", "index_group", "Menswear"), ("set", "product_type", "Heels"),
                                        ("set", "colour", "Turquoise")]), _resp("Nothing matches right now. Shall I loosen the colour?")])
    r = Agent(None, fc).turn("Turquoise heels for men")
    ok("B09 查無結果 → 0 張卡", r["action"] == "recommend" and len(r["cards"]) == 0 and r["result"]["note"])
    # B11
    fc = _FakeClient([_ex("out_of_scope"), _resp("Try [[item:0999999999]], only €9.99."), _resp("Sorry, I can only help you find products.")])
    r = Agent(member, fc).turn("Can I return an item?")
    ok("B11 檢核沒過 → 重寫一次後放行", r["checks"]["first_pass_failed"] and r["checks"]["ok"] and len(fc.calls) == 3)
    fc = _FakeClient([_ex("out_of_scope"), _resp("This one is €9.99. Feel free to ask me more."), _resp("Still €9.99. Feel free to ask me more.")])
    r = Agent(member, fc).turn("…")
    ok("B11 重寫後還是沒過 → 刪掉違規句子", r["checks"]["ok"] and "€" not in r["reply"] and "Feel free to ask me more" in r["reply"])
    # B12：每輪最多呼叫引擎一次
    fc = _FakeClient([_ex("recommend", personal=True), _resp("Sure.")])
    ag = Agent(member, fc)
    calls = []
    real = ag.execute
    ag.execute = lambda a, q: calls.append(a) or real(a, q)
    ag.turn("Recommend something that suits me")
    ok("B12 每輪最多呼叫引擎一次", calls == ["recommend"])
    ok("B15 會員的 customer_id 不會出現在送給 LLM 的內容", member not in json.dumps(fc.calls, default=str))
    # B13
    fc = _FakeClient(sum([[_ex("unclear"), _resp("Which category are you looking for?")] for _ in range(3)], [])
                     + [_ex("unclear"), _resp("Here are some popular picks to start with.")])
    ag = Agent(None, fc)
    for _ in range(3):
        ag.turn("Anything")
    ok("D1 追問計數到 3", ag.state.followups == 3)
    r = ag.turn("Anything")
    ok("B13 第 4 輪不再追問、直接推薦", r["action"] == "recommend" and len(r["cards"]) == 12 and r["followups"] == 0)

    print("── 評估資料")
    canon_all = canon()
    bad = []
    for l in ((EVAL_DIR / "routing_cases.jsonl").read_text() + (EVAL_DIR / "routing_holdout.jsonl").read_text()).splitlines():
        if l.strip():
            c = json.loads(l)
            for k, vs in c.get("constraints", {}).items():
                key = "colour" if k == "colour_exclude" else k
                bad += [(c["id"], k, v) for v in vs if v.lower() not in canon_all[key]]
    ok("routing_cases.jsonl 與 routing_holdout.jsonl 的條件值都對得上資料", not bad, bad)
    bdd = json.loads((EVAL_DIR / "bdd_cases.json").read_text())
    ok("bdd_cases.json 每條都有 id、given_turns、when、then",
       all({"id", "when", "then", "given_turns"} <= c.keys() for c in bdd))

    print(f"\n{'全部通過' if not fails else f'{len(fails)} 項失敗：{fails}'}")
    sys.exit(1 if fails else 0)


# ═══════════════════════════ 命令列 ═══════════════════════════

def _print_turn(r: dict, verbose: bool) -> None:
    if verbose:
        ex = r["extraction"]
        print(f"  (1) understood: {ex['intent']} {json.dumps(ex.get('operations'), ensure_ascii=False)}")
        print(f"  (2) changed: {r['changed']}" + (f"  rejected: {[x['reason'] for x in r['rejected']]}" if r["rejected"] else ""))
        print(f"  (3) action: {r['action']} {r['detail'] or ''}  "
              f"time: understand {r['extract_ms']} ms, engine {r['engine_ms']} ms, reply {r['reply_ms']} ms"
              + (f"  ⚠ {r['result']['error']}" if r["result"].get("error") else ""))
    print(f"\n{r['reply']}\n")
    if verbose:
        flag = "" if r["checks"]["ok"] else f"  ⚠ fact check: {r['checks']}"
        print(f"  [{r['ms']} ms · ${r['cost_usd']} · criteria {r['slots']} · follow-ups {r['followups']}]{flag}\n")


def main() -> None:
    p = argparse.ArgumentParser(description="對話層")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="不呼叫 LLM 的自我檢查")
    c = sub.add_parser("chat", help="互動對話")
    c.add_argument("--customer", default=None, help="會員編號；不給就是訪客；'demo' 用評估用的固定會員")
    c.add_argument("-q", "--quiet", action="store_true", help="不顯示每一步的紀錄")
    o = sub.add_parser("once", help="問一句")
    o.add_argument("text")
    o.add_argument("--customer", default=None)
    b = sub.add_parser("bdd", help="LLM 行為的驗收條件")
    b.add_argument("--repeats", type=int, default=3)
    b.add_argument("--only", default=None, help="只跑某一條，例如 B01")
    sub.add_parser("scenarios", help="跑多輪劇本")
    e = sub.add_parser("eval-routing", help="分流與條件評估")
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--cases", default="routing_cases.jsonl",
                   help="eval/ 底下的題庫；最終驗收用 routing_holdout.jsonl（沒拿來調過提示詞）")
    for sp in (c, o, b, sub.choices["scenarios"], e):
        sp.add_argument("--effort", default=EFFORT, choices=["low", "medium", "high"])
    a = p.parse_args()

    if a.cmd == "selftest":
        return selftest()
    client = make_client()
    if a.cmd == "eval-routing":
        return eval_routing(EVAL_DIR / a.cases, client, a.limit, a.effort)
    if a.cmd == "bdd":
        return run_bdd(EVAL_DIR / "bdd_cases.json", client, a.effort, a.repeats, a.only)
    if a.cmd == "scenarios":
        return run_scenarios(EVAL_DIR / "scenarios.json", client, a.effort)
    cid = _known_customer() if a.customer == "demo" else a.customer
    agent = Agent(cid, client, effort=a.effort)
    if a.cmd == "once":
        return _print_turn(agent.turn(a.text), True)
    print(f"{'Member' if cid else 'Guest'} mode, model {MODEL} (effort {a.effort}). "
          "Type in English or Chinese; press Enter on an empty line to quit.\n")
    while True:
        try:
            text = input("You: ").strip()
        except EOFError:
            break
        if not text:
            break
        _print_turn(agent.turn(text), not a.quiet)


if __name__ == "__main__":
    main()
