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
   商品、價格、排名由程式渲染；LLM 的文字只能用 [[item:編號]] 指商品，並經過事實檢核（B11）。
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

import dataset
import filters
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


EXTRACT_SYSTEM = """你是 H&M 購物助理的「理解」模組。你不回答使用者，只把這句話轉成 JSON。

每則訊息前面附【對話狀態】：目前條件、最近列出的清單 [1]…[12]、使用者是否為會員。條件由系統保存與合併，**你只輸出這句話「改了什麼」**，不要重抄舊條件。

## intent（選一個）
- recommend：要你替他挑或推薦（「推薦我洋裝」「有什麼適合我的」「幫我挑」）
- search：描述一個具體的東西或場合（「婚禮穿的洋裝」「寬鬆的亞麻襯衫」）
- find_by_name：指名商品名稱或系列（「Perrie 那條褲子」）
- similar：「類似第 N 件」「跟第 N 件很像的」
- item_info：問已列出商品的細節、材質、價格、其他顏色
- refine：只是修改條件（「不要黑色」「換成長袖」「便宜一點」「換成白色」）
- out_of_scope：跟找商品無關（退貨、運費、閒聊）
- unclear：看不出想做什麼

## operations（這句話改了什麼；沒有就給空陣列）
- set：把欄位設成這個值（取代原本的值）。例：「換成白色」→ set colour White
- add：在欄位多加一個選項（「白色或米色」→ set colour White、add colour Beige）
- remove：拿掉欄位裡的某個值；clear：清空整個欄位
- exclude：不要某個值。只能用在 colour（「不要黑色」→ exclude colour Black）與 text_attrs（「不要無袖」→ exclude text_attrs sleeveless）
- unexclude：「黑色也可以」→ unexclude colour Black
- reset：換主題、重新開始（「算了，看鞋子」→ reset，再 set product_group Shoes）。reset 放第一個
- set_price_max：說了金額上限。amount 填使用者說的數字，currency 填幣別（沒說就 unknown）。**不要換算**
- cheaper / pricier：「便宜一點」「貴一點」「平價的」「高價一點的」
- 用不到的欄位：field、value 給 ""，amount 給 0，currency 給 ""

## 欄位與值
- index_group：女裝 Ladieswear、男裝 Menswear、年輕潮流 Divided、童裝與嬰兒 Baby/Children、運動 Sport
- product_group 是大類、product_type 是細類。拿不準細類時用大類（「上衣」→ product_group Garment Upper body；「洋裝」→ product_type Dress；「褲子」→ product_type Trousers；「鞋子」→ product_group Shoes）
- text_attrs：商品描述裡的特徵（長袖 long sleeve、短袖 short sleeve、無袖 sleeveless、連帽 hood、高腰 high waist、V 領 v-neck、口袋 pockets、亞麻 linen、牛仔 denim、羊毛 wool、有機棉 organic cotton）
- 只寫使用者**明確要求或排除**的。「最好是」「可以的話」「偏好」後面接的東西是偏好：**不要**寫成操作（連顏色也不要），寫進 query_en
- **句子裡提到的商品類別一律寫成 set 操作，intent 是 search 也一樣**。類別是硬性條件，不能只放在 query_en（「露營的外套」→ set product_type Jacket，query_en 再寫材質款式）
- 提到對象也要寫：女生／女裝 → index_group Ladieswear；男生／男裝 → Menswear；嬰兒／小孩／童裝 → Baby/Children
- 「衣服」「東西」不是類別，不要填

## 常見中文詞對照（拿不準就用大類）
| 中文 | 操作 |
|---|---|
| 上衣 | product_group Garment Upper body |
| 褲子、牛仔褲 | product_type Trousers |
| 裙子、長裙、短裙 | product_type Skirt |
| 洋裝、連身裙 | product_type Dress |
| 外套、夾克 | product_type Jacket |
| 大衣 | product_type Coat |
| 西裝外套 | product_type Blazer |
| 襯衫 | product_type Shirt |
| 毛衣 | product_type Sweater |
| 開襟衫、針織外套 | product_type Cardigan |
| 帽 T、連帽上衣 | product_type Hoodie |
| T 恤 | product_type T-shirt |
| 緊身褲、內搭褲 | product_type Leggings/Tights |
| 胸罩、內衣（單指胸罩時） | product_type Bra |
| 內衣褲（泛指） | product_group Underwear（不是 Underwear/nightwear，那一類只有嬰兒睡袋） |
| 泳裝、比基尼 | product_group Swimwear |
| 鞋子 | product_group Shoes；平底鞋 product_type Flat shoe；拖鞋 product_type Slippers；球鞋 product_type Sneakers |
| 包包 | product_type Bag（大類 Bags 只有 25 件，不要用） |

## 其他欄位
- personal_request：使用者要你替他推薦或挑選 → true。包括「推薦我」「推薦一下」「有什麼推薦」「適合我」「替我挑」「幫我挑」「根據我買過的」。只是描述東西（「我想找…」「有沒有…」）→ false
- budget_mentioned：這句話提到預算、金額或便宜貴 → true
- style_preference：除了類別、顏色、品牌線之外，還描述了風格、場合、材質、版型、圖案（「婚禮穿的」「寬鬆」「碎花」「緞面」「保暖」）→ true。只有「紅色褲子」「黑色洋裝」這種類別加顏色 → false
- query_en：intent 是 search 時，把需求改寫成英文商品描述（材質、剪裁、款式），不要寫場合，例：「朋友婚禮要穿的」→ "elegant midi dress in chiffon or satin, flowy"。其他 intent 給 ""
- keywords_en：intent 是 find_by_name 時填商品名稱；search 時填 1–3 個英文關鍵字當備援。其他給 ""
- ref_indices：提到清單第幾件就填編號（「第二件」→ [2]）；沒提到給 []"""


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

    def snapshot(self) -> dict:
        return {"has_history": self.has_history, "slots": copy.deepcopy(self.slots),
                "budget_known": self.budget_known, "followups": self.followups,
                "last_action": self.last_action,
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
            raise ValueError(f"沒有 {field!r} 這個欄位")
        v = canon()[field].get((value or "").lower())
        if v is None:
            raise ValueError(f"資料裡的 {field} 沒有 {value!r} 這個值")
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
                raise ValueError("金額必須大於 0")
            cur = o.get("currency") or "unknown"
            if cur not in ("EUR", "unknown"):        # D20：只有歐元價，不做匯率換算
                raise ValueError(f"目前只能用歐元設定價格上限，沒辦法換算 {cur}")
            s["price_max"] = {"amount": amount, "currency": cur}
            return ["price_max"]
        if op in ("cheaper", "pricier"):
            # D20：價格帶往下（上）調一段。還沒設過價格帶時，直接取最便宜（最貴）的一段
            self.budget_known = True
            idx = sorted(PRICE_BANDS.index(b) for b in s["price_band"])
            if op == "cheaper":
                if idx and idx[0] == 0:
                    raise ValueError("已經是最便宜的價格帶了")
                new = PRICE_BANDS[idx[0] - 1] if idx else PRICE_BANDS[0]
            else:
                if idx and idx[-1] == len(PRICE_BANDS) - 1:
                    raise ValueError("已經是最高的價格帶了")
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
                raise ValueError(f"目前只能排除顏色與描述特徵，不能排除 {field}")
            if op == "exclude":
                s[field] = [x for x in s[field] if x != v]          # 最新的話優先（D7）
                if v not in s[excl]:
                    s[excl].append(v)
                return [field, excl]
            s[excl] = [x for x in s[excl] if x != v]
            return [excl]
        raise ValueError(f"不認得的操作 {op!r}")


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

    # 只有類別加顏色、沒有風格描述（「我要紅色褲子」）→ 不用語意檢索，條件篩選＋推薦引擎就是最好的答案，
    # 會員還能拿到個人化排序
    if intent == "search" and ex.get("query_en") and ex.get("style_preference", True):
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
    parts += [f"非 {x}" for x in f.get("colour_exclude", [])]
    parts += req["text_attrs"] + [f"非 {x}" for x in req["text_exclude"]]
    if f.get("price_max"):
        parts.append(f"約 €{f['price_max']:g} 以內")
    if f.get("price_band"):
        parts.append("／".join({"low": "平價", "mid": "中價", "high": "高價"}[b] for b in f["price_band"]))
    return parts


def _cond_text(req: dict) -> str:
    return "、".join(_cond_list(req))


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
        return "沒有商品符合所有條件" if n == 0 else f"全目錄只有 {n} 件符合條件"
    what = {"keyword": "名稱查詢", "semantic": "語意檢索", "similar": "相似商品"}[scope]
    return f"{what}只找到 {n} 件（不代表全目錄只有這些；可以換個說法或放寬條件）"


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
    group = " × ".join(v for k, v in labels.items() if v != rec.recall.SEGMENT_UNKNOWN.get(k)) or "全站"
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
    """推薦理由由證據組成，所以理由裡的每個數字都查得到出處。最多三點。"""
    out = []
    if ev.get("repurchase"):
        out.append(f"你 {ev['repurchase']['days_since_bought']} 天前買過這件")
    if ev.get("copurchase"):
        w = ev["copurchase"]["with"]
        other = next((a for a in w if not a["same_product"]), None)
        out.append(f"常和你買過的「{other['name']}」一起被購買" if other
                   else "你買過這款的其他顏色，兩色常被一起買")
    if ev.get("segment"):
        sg = ev["segment"]
        out.append(f"{sg['group']} 近 {sg['window_days']} 天熱銷第 {sg['rank']} 名")
    if ev.get("similar_customers"):
        out.append("和你口味相近的顧客也買了")
    hm = ev.get("history_match") or {}
    if (hm.get("product_type_share") or 0) >= 0.2 and len(out) < 3:
        out.append(f"你買過的商品有 {round(100 * hm['product_type_share'])}% 是這一類")
    if not out:
        # 補位：講它實際的排序依據（熱銷名次或 28 天銷量），順序才對得上；零銷量就不提銷量
        pd_ = ev.get("padding") or {}
        if pd_.get("basis") == "popular_14d":
            out.append(f"符合你的條件；全站近 14 天熱銷第 {pd_['rank']} 名")
        elif pd_.get("sales_28d"):
            out.append(f"符合你的條件；近 28 天賣出 {pd_['sales_28d']} 件")
        else:
            out.append("符合你的條件")
    return "；".join(out[:3])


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
            reason = reason.replace("符合你的條件", f"符合你指定的條件：{cond}", 1)
        items.append({**{k: base.get(k) for k in ("article_id", "name", "product_type", "product_group",
                                                   "colour", "index_group", "approx_price", "price_band")},
                      "reason": reason, "evidence": ev})
    return {"items": items, "note": _note(len(items))}


def _semantic():
    try:
        import semantic
        return semantic
    except ModuleNotFoundError as e:
        raise RuntimeError(f"缺少 {e.name}") from e


def run_semantic(req: dict) -> dict:
    """語意檢索（semantic.py）；向量沒建時改走推薦引擎，並在 fallback 欄位註明。"""
    try:
        sem = _semantic()
        extra = bool(req["text_attrs"] or req["text_exclude"])
        hits = sem.semantic_search(req["query_en"], req["filters"], k=K * 5 if extra else K)
    except (RuntimeError, FileNotFoundError, ModuleNotFoundError, OSError):
        # 備援走推薦引擎：照樣套硬性條件，依個人化分數（訪客是熱銷）排。不用關鍵字硬比對：
        # 「black dress」要求名稱同時有兩個字，會把大部分黑色洋裝漏掉
        out = run_recommend(req)
        out["fallback"] = "語意檢索暫時不能用，改成依你的條件推薦（描述裡的風格偏好這次沒用上）"
        return out
    ids = _text_keep([h["article_id"] for h in hits], req)[:K]
    sim = {h["article_id"]: {"query_en": req["query_en"], "similarity": h["similarity"]} for h in hits}
    cond = _cond_text(req)
    return {"items": _items(ids, "與你描述的需求相近" + (f"；符合：{cond}" if cond else ""),
                            req, "semantic", sim), "note": _note(len(ids), "semantic")}


def run_catalog(req: dict) -> dict:
    """依名稱找商品（query_tools.search_catalog：只比對名稱，依近 28 天銷量排）。"""
    words = [w for w in re.split(r"\s+", req["keywords_en"].strip()) if w][:5]
    if not words:
        raise ValueError("沒有關鍵字")
    k = qt.MAX_K if (req["text_attrs"] or req["text_exclude"]) else K
    rows = qt.search_catalog(req["filters"], words, k=k)
    if not rows and len(words) > 1:
        # 「Becka hoodie」：名稱裡不一定有類別字。改用第一個字（通常是名稱）再找一次
        words = words[:1]
        rows = qt.search_catalog(req["filters"], words, k=k)
    ids = _text_keep([r["article_id"] for r in rows], req)[:K]
    m = {a: {"keywords": words} for a in ids}
    cond = _cond_text(req)
    return {"items": _items(ids, f"名稱含「{' '.join(words)}」" + (f"；符合：{cond}" if cond else ""),
                            req, "keyword", m), "note": _note(len(ids), "keyword")}


def run_similar(req: dict) -> dict:
    """以 reference_article 做相似度查詢（D5、D6）。用語意向量；不含它本身與同款其他顏色。"""
    ref = req["reference_article"]
    sem = _semantic()
    try:
        con, _ = sem._search_con(sem.DEFAULT_MODEL)
    except FileNotFoundError as e:
        raise RuntimeError("相似商品需要語意向量，目前還沒建立") from e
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
    cond = _cond_text(req)
    m = {r["article_id"]: {"reference_article": ref["article_id"], "similarity": round(r["similarity"], 4)}
         for r in rows}
    return {"items": _items(ids, f"與第 {ref['index']} 件「{ref['name']}」風格相近"
                            + (f"；符合：{cond}" if cond else ""), req, "similar", m), "note": _note(len(ids), "similar")}


MAX_VARIANTS = 10     # 同款其他顏色最多列幾個


def run_details(article_ids: list[str]) -> dict:
    """商品細節與同款其他顏色（B08，query_tools.get_item_details）。同款其他顏色也算工具回傳過的商品。"""
    rows = qt.get_item_details(article_ids)
    variants = []
    for r in rows:
        r["other_colours"] = r["other_colours"][:MAX_VARIANTS]
        variants += _items([o["article_id"] for o in r["other_colours"]], f"「{r['name']}」的其他顏色",
                           source="same_product")
    return {"details": rows, "variants": variants}


# ═══════════════════════════ 回覆、事實檢核、渲染 ═══════════════════════════

REPLY_SYSTEM = """你是 H&M 線上商店的購物助理，用繁體中文回覆，語氣親切、簡短。

每則訊息附三樣東西：【對話狀態】、使用者這句話、【系統執行結果】。商品是系統找的，條件是系統記的；你只負責把結果講成人話。

## 依 action 寫回覆
- recommend / semantic_search / search_catalog / similar_items：系統會把整份清單畫成商品卡（名稱、顏色、約略價格、推薦理由），你不用逐件列。挑最值得看的 1–3 件點評。
- 點評的根據是每件的 evidence：repurchase（幾天前買過）、copurchase（常跟他買過的哪件一起被買）、segment（哪個族群近幾天熱銷第幾名）、similar_customers（口味相近的人也買）、history_match（他買過的商品有幾成是同類／同色）、popularity（近 7／28 天賣出幾件）、match（跟描述多像）、constraint_match（符合哪些條件）。evidence 是 null 的項目就是沒有這個證據，不要說。
- get_item_details：依 details 回答（材質、圖樣、其他顏色）。問價格就說「卡片上有約略價格」。
- clarify：問一個問題，附 2–3 個選項。missing 是 category → 問想找哪一類；category+budget → 問類別或預算（擇一即可）；which_item → 問是清單第幾件；no_list → 請他先說想找什麼；need → 請他多說一點。
- none：out_of_scope → 說明你只能幫忙找商品；nothing_applied → 依 rejected 說明為什麼沒辦法調整。

## 一定要說的
- items 是空的：說明查無結果，建議放寬一個條件（例如顏色或描述特徵）。不要編商品。
- note 有內容：照實說（例如全目錄只有 5 件）。
- fallback 有內容：說明改用了關鍵字查詢。
- rejected 有內容：簡短說明為什麼沒辦法調整（例如已經是最便宜的價格帶、只能用歐元設定預算）。
- notes 有 price_max_assumed_eur：說一句預算是以歐元（約）計算。
- error 有內容：說明這個功能暫時不能用，建議換個方式。

## 格式規則
- 提到商品一律寫 [[item:商品編號]]，編號只能用結果裡出現過的。
- 不要寫商品名稱、商品價格、編號數字（價格在商品卡上）；不要編造材質或特色。可以重述使用者給的預算（「都在 30 歐元以內」）。
- 引用數字（第幾名、幾天前、賣出幾件、幾 %、幾次）一律照抄 evidence，不要估算或四捨五入成別的數。同一句話裡的數字必須屬於該句提到的那件商品。比例要換成百分比（0.33 → 33%）。
- 「最好賣」「最熱門」「銷量最高」這類比較，只能用在 list_facts 列出的那件；不要自己比較。清單有幾件看 list_facts.count。
- 講成長或下滑時，引用 sales_7d 與 sales_prev7d 的實際數字，不要從 trend_7d_vs_prev 反推。
- 「成長」「上升」只能用在 trend_7d_vs_prev 大於 1 的商品；「下滑」只能用在小於 1 的。
- 不要從商品名稱推論特色（名稱有 wide 不代表版型寬、有 Slim 不代表合身）。名稱不是證據。
- 清單類結果沒有商品描述，所以**不要講版型、剪裁、材質、布料、舒不舒服、保不保暖**；想知道的話建議使用者問細節。只有 get_item_details 的 details 裡有 description，才能講這些。
- 結尾最多問一句要不要調整（換顏色、類似某一件、看細節）。"""

_PLACEHOLDER = re.compile(r"\[\[item:\s*(\d{10})\s*\]\]")
_BARE_ID = re.compile(r"(?<!\d)0\d{9}(?!\d)")
_PRICE_TEXT = re.compile(r"(?:€|\$|NT\$?)\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:元|塊|歐元|美元|克朗|€|USD|EUR|SEK|kr)\b",
                         re.I)
# 回覆裡可能引用的數字事實，以及它在 evidence 裡的出處（Contract D）
_FACTS = {
    "rank": re.compile(r"第\s*(\d+)\s*名"),
    "days_ago": re.compile(r"(\d+)\s*天前"),
    "window": re.compile(r"近\s*(\d+)\s*天"),
    "sales": re.compile(r"(?:賣出|售出|賣了|銷量)\D{0,3}(\d+)"),
    "percent": re.compile(r"(\d+(?:\.\d+)?)\s*[%％]"),
    "times": re.compile(r"(\d+)\s*次"),
    "count": re.compile(r"(?<!第)(?<![\d.])(\d+)\s*件"),     # 「找到 13 件」「增加到 6 件」；「第 3 件」是編號，不算
}


def facts(ev: dict | None) -> dict[str, set[str]]:
    """一件商品的 evidence 能支持哪些數字。"""
    f = {k: set() for k in _FACTS}
    ev = ev or {}
    if ev.get("segment"):
        f["rank"].add(str(ev["segment"]["rank"]))
        f["window"].add(str(ev["segment"]["window_days"]))
    if ev.get("repurchase"):
        f["days_ago"].add(str(ev["repurchase"]["days_since_bought"]))
        f["times"].add(str(ev["repurchase"]["purchase_days_12w"]))
    for a in (ev.get("copurchase") or {}).get("with", []):
        f["times"].add(str(a["times"]))
    pop = ev.get("popularity") or {}
    for k, w in (("sales_7d", "7"), ("sales_28d", "28"), ("sales_prev7d", "7")):
        if pop.get(k) is not None:
            f["sales"].add(str(pop[k]))
            f["count"].add(str(pop[k]))
            f["window"].add(w)
    pd_ = ev.get("padding") or {}
    if pd_.get("rank") is not None:
        f["rank"].add(str(pd_["rank"]))
        f["window"].add("14")
    for v in (ev.get("history_match") or {}).values():
        if v is not None:
            f["percent"].add(str(round(100 * v)))
    return f


def _merge(fs: list[dict[str, set[str]]]) -> dict[str, set[str]]:
    return {k: set().union(*(f[k] for f in fs)) if fs else set() for k in _FACTS}


_SUPERLATIVE = re.compile(r"最好賣|最熱門|最暢銷|賣最好|賣得最好|銷量最高|最受歡迎|最多人買")
_TREND_UP = re.compile(r"成長|上升|往上|增加|升溫")
_TREND_DOWN = re.compile(r"下滑|下降|減少|降溫")
# 款式、材質的說法。清單類結果只給 LLM 名稱與證據、沒有商品描述，講這些一定是猜的（多半從名稱猜）
_STYLE_CLAIM = re.compile(r"修身|寬鬆|合身|顯瘦|版型|剪裁|垂墜|彈性|材質|布料|面料|舒適|保暖|透氣|輕薄|厚實|柔軟")


def check(text: str, seen: dict, cards: list[dict] | None = None, allow_style: bool = False,
          budget: float | None = None) -> dict:
    """事實檢核（B11）：回傳違規清單，ok=True 代表可以放行。

    數字必須出自 evidence。句子裡有 [[item:編號]] 時，只能用**那幾件**的證據
    （不能把 A 的排名講成 B 的）；沒提到商品的句子，可以用任何一件的證據。
    """
    everything = _merge([facts(it.get("evidence")) for it in seen.values()])
    small = {str(n) for n in range(1, 4)} | ({str(len(cards))} if cards else set())   # 「挑 3 件」「這 12 件」
    everything["count"] |= small
    bad = []
    for sent in re.split(r"(?<=[。！？!?\n；;])", text):
        ids = [a for a in _PLACEHOLDER.findall(sent) if a in seen]
        allowed = _merge([facts(seen[a].get("evidence")) for a in ids]) if ids else everything
        if ids:
            allowed["count"] |= small
        plain = _PLACEHOLDER.sub("", sent)
        for kind, pat in _FACTS.items():
            bad += [f"{kind}:{n}" for n in pat.findall(plain)
                    if str(round(float(n))) not in allowed[kind] and n not in allowed[kind]]
    # 比較級與趨勢：句子裡提到的商品必須真的是清單內最高、真的在成長／下滑
    claims = []
    pool = cards or []
    for sent in re.split(r"(?<=[。！？!?\n；;])", text):
        ids = [a for a in _PLACEHOLDER.findall(sent) if a in seen]
        if _SUPERLATIVE.search(sent):
            key = "sales_28d" if "28" in sent else "sales_7d"
            vals = [((c.get("evidence") or {}).get("popularity") or {}).get(key) for c in pool]
            top = max([v for v in vals if v is not None], default=None)
            for a in ids:
                v = ((seen[a].get("evidence") or {}).get("popularity") or {}).get(key)
                if top is None or v is None or v < top:
                    claims.append(f"superlative:{a}")
        for pat, ok_ in ((_TREND_UP, lambda t: t > 1), (_TREND_DOWN, lambda t: t < 1)):
            if pat.search(sent):
                for a in ids:
                    t = ((seen[a].get("evidence") or {}).get("popularity") or {}).get("trend_7d_vs_prev")
                    if t is None or not ok_(t):
                        claims.append(f"trend:{a}")
    style = [] if allow_style else sorted(set(_STYLE_CLAIM.findall(_PLACEHOLDER.sub("", text))))
    # 商品名稱只能由程式渲染（[[item:編號]]），文字裡直接寫名稱就沒辦法保證對應到哪件
    plain = _PLACEHOLDER.sub("", text).lower()
    names = sorted({it["name"] for it in seen.values() if len(it.get("name") or "") >= 4
                    and it["name"].lower() in plain})
    c = {"hallucinated_ids": [a for a in _PLACEHOLDER.findall(text) if a not in seen],
         "bare_ids": _BARE_ID.findall(_PLACEHOLDER.sub("", text)),
         # 商品價格只能出現在商品卡上；重述使用者自己給的預算可以
         "price_in_text": [m for m in _PRICE_TEXT.findall(text)
                           if budget is None or float(re.search(r"\d+(?:\.\d+)?", m).group()) != float(budget)],
         "unsupported_numbers": bad,
         "unsupported_claims": claims,
         "name_in_text": names,
         "style_without_description": style}
    c["ok"] = not any(c.values())
    return c


def strip_violations(text: str, seen: dict, cards: list[dict] | None = None, allow_style: bool = False,
                     budget: float | None = None) -> str:
    """重寫後還是沒過：刪掉有違規內容的句子，只留乾淨的（D15）。"""
    parts = re.split(r"(?<=[。！？!?\n])", text)
    return "".join(p for p in parts if check(p, seen, cards, allow_style, budget)["ok"]).strip()


def autofix(text: str, seen: dict, cards: list[dict] | None = None, allow_style: bool = False) -> str:
    """不用 LLM 重寫就能修的違規，程式直接修（省一次 LLM 呼叫，約 2–4 秒）：

    - 直接寫出的商品名稱 → 換成 [[item:編號]]（同名有好幾件時，取清單裡排最前面的）
    - 沒有描述卻講版型、材質 → 刪掉那一句
    編造的編號、數字、比較級是事實錯誤，留給 LLM 重寫。
    """
    order = {c["article_id"]: i for i, c in enumerate(cards or [])}
    by_name: dict[str, str] = {}
    for aid, it in sorted(seen.items(), key=lambda kv: order.get(kv[0], 10 ** 6)):
        name = it.get("name") or ""
        if len(name) >= 4:
            by_name.setdefault(name.lower(), aid)
    for name in sorted(by_name, key=len, reverse=True):          # 長的先換，避免短名稱吃掉長名稱的一部分
        aid = by_name[name]
        # 前後的「」也一起換掉，渲染時會再加上
        text = re.sub(r"「?\s*" + re.escape(name) + r"\s*」?(?!\]\])", f"[[item:{aid}]]", text, flags=re.I)
    text = re.sub(r"(\[\[item:\d{10}\]\])\s*\[\d+\]", r"\1", text)   # 「名稱」[3] → 去掉 LLM 自己寫的編號
    if not allow_style:
        parts = re.split(r"(?<=[。！？!?\n])", text)
        text = "".join(p for p in parts if not _STYLE_CLAIM.search(_PLACEHOLDER.sub("", p)))
    return text.strip()


def render(text: str, seen: dict, cards: list[dict]) -> tuple[str, list[dict]]:
    """把 [[item:ID]] 換成名稱與卡片編號，最後附上所有商品卡。回傳 (給人看的文字, 卡片)。"""
    cards = list(cards)

    def sub(m):
        aid = m.group(1)
        if aid not in seen:
            return ""
        if all(c["article_id"] != aid for c in cards):
            cards.append(seen[aid])
        n = next(i for i, c in enumerate(cards, 1) if c["article_id"] == aid)
        return f"「{seen[aid]['name']}」[{n}]"

    body = _PLACEHOLDER.sub(sub, text)
    body = _BARE_ID.sub(lambda m: f"「{seen[m.group(0)]['name']}」" if m.group(0) in seen else "", body)
    body = re.sub(r"[ \t]+\n", "\n", body).strip()
    if cards:
        lines = []
        for n, it in enumerate(cards, 1):
            price = f"約 €{it['approx_price']:.2f}" if it.get("approx_price") else "價格不明"
            lines.append(f"[{n}] {it['name']}｜{it['product_type']}・{it['colour']}｜"
                         f"{it['index_group']}｜{price}\n    理由：{it.get('reason') or '—'}　#{it['article_id']}")
        body += "\n\n" + "\n".join(lines)
        body += "\n\n（價格為資料推估的約略值，幣別推測為歐元。）"
    return body, cards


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
        sys.exit("找不到 ANTHROPIC_API_KEY。請在 repo 根目錄的 .env 加一行 ANTHROPIC_API_KEY=...（不要寫進程式碼）。")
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
        lines = ["【對話狀態】",
                 "使用者：" + ("已登入會員（有購買紀錄）" if st.has_history else "訪客（沒有購買紀錄）"),
                 "目前條件：" + (json.dumps(st.active_slots(), ensure_ascii=False) if st.active_slots() else "無")]
        if st.last_recommendations:
            lines.append("最近列出的清單：")
            lines += [f"[{i}] {it['name']}（{it['product_type']}・{it['colour']}）"
                      for i, it in enumerate(st.last_recommendations, 1)]
        else:
            lines.append("最近列出的清單：無")
        lines.append(f"已連續追問：{st.followups} 輪")
        return "\n".join(lines)

    def _messages(self, last_user: list[dict]) -> list[dict]:
        msgs = []
        for u, a in self.history[-HISTORY_TURNS:]:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a or "（略）"}]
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
        content = [{"type": "text", "text": self.state_text()}, {"type": "text", "text": user_text},
                   {"type": "text", "text": "【系統執行結果】\n" + json.dumps(result_for_llm, ensure_ascii=False,
                                                                       default=str)}]
        msgs = self._messages(content)
        resp = self._call(REPLY_SYSTEM, msgs, think=THINK_REPLY)
        text = _text(resp)
        if resp.stop_reason == "refusal":
            text = "抱歉，這個問題我沒辦法回答。可以換個方式描述你想找的商品嗎？"
        self._first_violations = {k: v for k, v in check(text, self.seen, cards, allow_style, budget).items()
                                  if v and k != "ok"}
        text = autofix(text, self.seen, cards, allow_style)
        checks = check(text, self.seen, cards, allow_style, budget)
        retried = False
        if not checks["ok"]:                     # B11／D15：重寫一次，還是不過就刪句子
            retried = True
            msgs = msgs + [{"role": "assistant", "content": text or "（空白）"},
                           {"role": "user", "content": "【系統】回覆沒通過事實檢核："
                            + json.dumps({k: v for k, v in checks.items() if v and k != "ok"}, ensure_ascii=False)
                            + "。請重寫：商品只能寫 [[item:編號]]（編號必須來自結果），不要寫商品名稱、價格、編號數字；"
                              "數字照抄 evidence；「最好賣」只能用在 list_facts 那件；成長／下滑要對得上 trend；"
                              "沒有商品描述時不要講版型、材質、舒不舒服。"}]
            text = autofix(_text(self._call(REPLY_SYSTEM, msgs, think=THINK_REPLY)), self.seen, cards, allow_style)
            if not check(text, self.seen, cards, allow_style, budget)["ok"]:
                text = strip_violations(text, self.seen, cards, allow_style, budget)
        return text, check(text, self.seen, cards, allow_style, budget), retried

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
                     "ms": r["ms"], "cost": r["cost_usd"], "checks_ok": r["checks"]["ok"]})
        print(f"{'✓' if hit else '✗'} {c['id']:>3} {route:<16} {c['text']}")
    prec = tp / (tp + fp) if tp + fp else 1.0
    recl = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * recl / (prec + recl) if prec + recl else 0.0
    ms = sorted(r["ms"] for r in rows)
    summary = {"n": len(rows), "routing_acc": round(ok / len(rows), 3), "slot_precision": round(prec, 3),
               "slot_recall": round(recl, 3), "slot_f1": round(f1, 3),
               "p95_ms": ms[min(len(ms) - 1, int(0.95 * len(ms)))],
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
    report, passed = [], 0
    for c in cases:
        runs = []
        for _ in range(repeats):
            a = Agent(member if c["customer"] == "member" else None, client, effort=effort)
            for u in c["given_turns"]:
                a.turn(u)
            r = a.turn(c["when"])
            runs.append({"fails": _assert(r, c["then"]), "reply": r["raw"], "action": r["action"],
                         "extraction": r["extraction"], "slots": r["slots"], "ms": r["ms"]})
        ok = all(not x["fails"] for x in runs)
        passed += ok
        print(f"{'✓' if ok else '✗'} {c['id']} {c['title']}"
              + ("" if ok else "\n    " + "\n    ".join(f for x in runs for f in x["fails"])))
        report.append({**c, "pass": ok, "runs": runs})
    out = OUT_DIR / f"bdd_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str))
    print(f"\n{passed}/{len(cases)} 條通過（每條 {repeats} 次都過才算）。明細：{out}")


def run_scenarios(path: Path, client, effort: str = EFFORT) -> None:
    """多輪劇本：逐字稿寫成 Markdown，人工看過再打分。"""
    scen = json.loads(path.read_text())
    member = _known_customer()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"scenarios_{time.strftime('%Y%m%d_%H%M%S')}.md"
    md, bad = [], 0
    for s in scen:
        a = Agent(member if s["customer"] == "member" else None, client, effort=effort)
        md.append(f"## {s['id']} {s['title']}\n\n使用者：{s['customer']}　看什麼：{s['expect']}\n")
        for u in s["turns"]:
            r = a.turn(u)
            bad += not r["checks"]["ok"]
            md.append(f"**使用者**：{u}\n\n"
                      f"抽取：`{json.dumps({k: r['extraction'][k] for k in ('intent', 'operations')}, ensure_ascii=False)}`\n\n"
                      f"動作：{r['action']} {r['detail'] or ''}　改動：{r['changed']}"
                      + (f"　拒絕：{[x['reason'] for x in r['rejected']]}" if r["rejected"] else "") + "\n\n"
                      f"**助理**：\n\n{r['reply']}\n\n"
                      f"<sub>{r['ms']} ms（引擎 {r['engine_ms']}）・${r['cost_usd']}・條件 {r['slots']}・"
                      f"追問 {r['followups']}・檢核 {'OK' if r['checks']['ok'] else r['checks']}</sub>\n")
        print(f"完成 {s['id']} {s['title']}")
    out.write_text("\n".join(md))
    print(f"逐字稿：{out}　事實檢核未過的發言：{bad}")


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
       and "最便宜" in rej[0]["reason"], rej)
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
    st5 = DialogueState(member)
    st5.apply([_op("set", "product_type", "Trousers"), _op("set", "colour", "Red")])
    ok("問題 5：只有類別加顏色（沒有風格描述）→ 走推薦引擎，不繞語意檢索",
       decide(st5, E("search", q="red trousers", style=False), ["colour"])[0] == "recommend"
       and decide(DialogueState(member), E("search", q="flowy chiffon dress"), [])[0] == "semantic_search")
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
       pop_ranks == sorted(pop_ranks) and all(("熱銷第" in i["reason"]) == (i["evidence"]["padding"] or {}).get("basis")
                                              .__eq__("popular_14d") for i in pad if i["evidence"]["sources"] == ["padding"]),
       [i["reason"] for i in pad[:4]])
    ok("補位商品不會被說成熱銷（零銷量時不提銷量）",
       pad and all("熱銷" not in i["reason"] for i in pad if i["evidence"]["sources"] == ["padding"])
       and all("賣出 0 件" not in i["reason"] for i in pad), [i["reason"] for i in pad[:3]])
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
        ok("B11 用對自己的排名 → 放行", check(f"[[item:{A['article_id']}]] 是熱銷第 {ra} 名。", sn)["ok"])
        ok("B11 把 B 的排名講成 A 的 → 擋下",
           not check(f"[[item:{A['article_id']}]] 是熱銷第 {rb} 名。", sn)["ok"])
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
       and all("符合你指定的條件" in i["reason"] for i in pads), ranks)
    # 問題 1：比較級與趨勢
    cards12 = all_items[:12]
    sn12 = {i["article_id"]: i for i in cards12}
    best = max(cards12, key=lambda i: i["evidence"]["popularity"]["sales_7d"] or 0)
    worse = min(cards12, key=lambda i: i["evidence"]["popularity"]["sales_7d"] or 0)
    ok("問題 1：說清單裡真正賣最多的那件「最好賣」→ 放行", check(f"[[item:{best['article_id']}]] 最好賣。", sn12, cards12)["ok"])
    ok("問題 1：說不是最多的那件「最好賣」→ 擋下", not check(f"[[item:{worse['article_id']}]] 最好賣。", sn12, cards12)["ok"])
    down = next((i for i in all_items if (i["evidence"]["popularity"]["trend_7d_vs_prev"] or 1) < 1), None)
    if down:
        ok("問題 1：銷量在下滑的說成「成長」→ 擋下",
           not check(f"[[item:{down['article_id']}]] 銷量正在成長。", {down["article_id"]: down}, [down])["ok"])
    ok("問題 4：清單回覆講版型、材質（沒有描述可依據）→ 擋下；查細節時可以講",
       not check(f"[[item:{best['article_id']}]] 版型比較修身。", sn12, cards12)["ok"]
       and check(f"[[item:{best['article_id']}]] 版型比較修身。", sn12, cards12, allow_style=True)["ok"])
    fixed = autofix(f"推薦「{best['name']}」，很好看。它的版型很修身。", sn12, cards12)
    ok("autofix：名稱自動換成 [[item:編號]]、款式說法那句刪掉，修完通過檢核",
       f"[[item:{best['article_id']}]]" in fixed and "修身" not in fixed and check(fixed, sn12, cards12)["ok"], fixed)
    ok("問題 4：回覆直接寫商品名稱 → 擋下", not check(f"推薦 {best['name']}，很好看。", sn12, cards12)["ok"]
       if len(best["name"]) >= 4 else True)
    ok("「找到 13 件」（清單只有 12 件）→ 擋下；「這 12 件」→ 放行",
       not check("我幫你找到 13 件。", sn12, cards12)["ok"] and check("我幫你找到 12 件。", sn12, cards12)["ok"])
    ok("「第 3 件」是編號，不當成數量檢查", check("第 3 件可以看看。", sn12, cards12)["ok"])
    ok("前 7 天實際銷量有放進證據", all("sales_prev7d" in i["evidence"]["popularity"] for i in all_items[:12]))
    ok("B11 編造的銷量 → 擋下", not check("這件近 7 天賣出 99999 件。", {i["article_id"]: i for i in all_items[:12]})["ok"])

    print("── 事實檢核與渲染")
    seen = {i["article_id"]: i for i in res["items"]}
    ok("B11 幻覺編號被抓到", check("看看 [[item:0999999999]]", seen)["hallucinated_ids"] == ["0999999999"])
    ok("B11 文字價格被抓到", not check("這件大概 €19.99", seen)["ok"] and not check("只要 199 元", seen)["ok"])
    ok("B11 不存在的排名被抓到", not check("這件是熱銷第 999 名", seen)["ok"])
    txt, cards = render(f"推薦 [[item:{res['items'][0]['article_id']}]]。", seen, res["items"])
    ok("B10 12 張卡都有理由、佔位符換成名稱", len(cards) == 12 and txt.count("理由：") == 12 and "[[item" not in txt)
    ok("D15 刪掉違規句子", strip_violations("第一句沒問題。這件 €20。最後一句。", seen) == "第一句沒問題。最後一句。")

    print("── 整輪流程（假模型）")
    fc = _FakeClient([_ex("recommend", [("set", "product_type", "Dress"), ("set", "colour", "Black"),
                                        _op("set_price_max", amount=20, currency="EUR"),
                                        ("exclude", "text_attrs", "sleeveless")], budget=True),
                      _resp("幫你找了幾件 20 歐元以內的黑色洋裝。")])
    ag = Agent(None, fc)
    r = ag.turn("幫我找 20 歐元以下的黑色洋裝，不要無袖的。")
    ok("範例整輪：推薦、12 張卡、狀態正確",
       r["action"] == "recommend" and len(r["cards"]) == 12 and r["slots"]["text_exclude"] == ["sleeveless"]
       and r["request"]["filters"].get("price_max") == 20
       and all(c["approx_price"] is not None and c["approx_price"] <= 20 for c in r["cards"]), r["action"])
    ok("抽取用了 JSON schema、回覆沒有", "format" in fc.calls[0]["output_config"] and "format" not in fc.calls[1]["output_config"])
    ok("系統提示詞有快取標記", all("cache_control" in c["system"][0] for c in fc.calls))
    reply_in = fc.calls[1]["messages"][-1]["content"][2]["text"]
    ok("回覆那一步拿到結果與條件", "【系統執行結果】" in reply_in and "約 €20 以內" in reply_in)
    first_list = [i["article_id"] for i in ag.state.last_recommendations]
    fc.script = [_ex("refine", [("set", "colour", "White")]), _resp("換成白色了。")]
    r = ag.turn("換成白色")
    ok("「換成白色」整輪：只改顏色、重跑推薦、清單更新",
       r["changed"] == ["colour"] and r["slots"]["product_type"] == ["Dress"]
       and r["slots"]["text_exclude"] == ["sleeveless"] and r["slots"]["price_max"]["amount"] == 20
       and r["action"] == "recommend" and all(c["colour"] == "White" for c in r["cards"]), r["slots"])
    fc.script = [_ex("similar", refs=[2]), _resp("相似商品暫時不能用。")]
    want_ref = ag.state.last_recommendations[1]["article_id"]
    r = ag.turn("類似第二件")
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
    fc.script = [_ex("item_info", refs=[3]), _resp("第 3 件有其他顏色。")]
    r = ag.turn("第 3 件有別的顏色嗎")
    ok("B08 整輪：查細節、不推薦", r["action"] == "get_item_details" and r["result"]["details"])
    # B09
    fc = _FakeClient([_ex("recommend", [("set", "index_group", "Menswear"), ("set", "product_type", "Heels"),
                                        ("set", "colour", "Turquoise")]), _resp("目前沒有符合條件的商品，要不要放寬顏色？")])
    r = Agent(None, fc).turn("男裝的土耳其藍高跟鞋")
    ok("B09 查無結果 → 0 張卡", r["action"] == "recommend" and len(r["cards"]) == 0 and r["result"]["note"])
    # B11
    fc = _FakeClient([_ex("out_of_scope"), _resp("推薦 [[item:0999999999]]，只要 €9.99。"), _resp("抱歉，我只能幫忙找商品。")])
    r = Agent(member, fc).turn("可以退貨嗎")
    ok("B11 檢核沒過 → 重寫一次後放行", r["checks"]["first_pass_failed"] and r["checks"]["ok"] and len(fc.calls) == 3)
    fc = _FakeClient([_ex("out_of_scope"), _resp("這件 €9.99。歡迎再問我。"), _resp("還是 €9.99。歡迎再問我。")])
    r = Agent(member, fc).turn("…")
    ok("B11 重寫後還是沒過 → 刪掉違規句子", r["checks"]["ok"] and "€" not in r["reply"] and "歡迎再問我" in r["reply"])
    # B12：每輪最多呼叫引擎一次
    fc = _FakeClient([_ex("recommend", personal=True), _resp("好的。")])
    ag = Agent(member, fc)
    calls = []
    real = ag.execute
    ag.execute = lambda a, q: calls.append(a) or real(a, q)
    ag.turn("推薦適合我的")
    ok("B12 每輪最多呼叫引擎一次", calls == ["recommend"])
    ok("B15 會員的 customer_id 不會出現在送給 LLM 的內容", member not in json.dumps(fc.calls, default=str))
    # B13
    fc = _FakeClient(sum([[_ex("unclear"), _resp("想找什麼類別？")] for _ in range(3)], [])
                     + [_ex("unclear"), _resp("先幫你挑了熱銷款。")])
    ag = Agent(None, fc)
    for _ in range(3):
        ag.turn("隨便")
    ok("D1 追問計數到 3", ag.state.followups == 3)
    r = ag.turn("隨便")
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
        print(f"  ① 抽取 {ex['intent']} {json.dumps(ex.get('operations'), ensure_ascii=False)}")
        print(f"  ② 改動 {r['changed']}" + (f"  拒絕 {[x['reason'] for x in r['rejected']]}" if r["rejected"] else ""))
        print(f"  ③ 動作 {r['action']} {r['detail'] or ''}　"
              f"耗時：抽取 {r['extract_ms']} ms、引擎 {r['engine_ms']} ms、回覆 {r['reply_ms']} ms"
              + (f"  ⚠ {r['result']['error']}" if r["result"].get("error") else ""))
    print(f"\n{r['reply']}\n")
    if verbose:
        flag = "" if r["checks"]["ok"] else f"  ⚠ 檢核：{r['checks']}"
        print(f"  [{r['ms']} ms・${r['cost_usd']}・條件 {r['slots']}・追問 {r['followups']}]{flag}\n")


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
    print(f"{'會員' if cid else '訪客'}模式，模型 {MODEL}（effort {a.effort}）。空白行離開。\n")
    while True:
        try:
            text = input("你：").strip()
        except EOFError:
            break
        if not text:
            break
        _print_turn(agent.turn(text), not a.quiet)


if __name__ == "__main__":
    main()
