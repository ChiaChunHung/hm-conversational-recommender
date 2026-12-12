"""
事實檢核器（原型）：回覆送到使用者面前之前，確認裡面的商品、價格、名次都來自工具回傳。
提案 §2.2.1 的「事實檢核器」、附錄 B 的「事實檢核規則」、風險表第 7 條。

    python fact_checker.py demo            用假資料跑一次完整流程，印出每一步
    python fact_checker_checks.py          跑全部檢查（不需要資料、不需要 API 金鑰）

    import fact_checker as fc
    ledger = fc.Ledger()
    ledger.call("recommend", recommend.recommend, customer_id=cid, constraints=c)
    reply = fc.respond(generate, ledger)   # generate(feedback) -> 草稿；見 respond()
    reply.text                             # 通過檢核（或兜底）的回覆


【狀態：原型】

W9 的 Agent 還沒做，這裡先照提案的規則把邏輯做出來，用假的工具回傳測試。
跟 Agent 有關、之後可能要改的地方都標了「接 Agent 時」。這個檔案不 import 專案的
其他模組，所以沒有資料也能跑。


【三個元件】

    Ledger     證據帳本。記下這段對話裡所有工具回傳過的商品與欄位，跨輪累積
               （附錄 B：「本輪或前幾輪的回傳」都算數）
    check()    檢核一份草稿，回傳違規清單；清單是空的就是通過
    respond()  產生草稿 → 檢核 → 帶著違規清單重寫（最多 MAX_RETRIES 次）
               → 還是不過就用工具結果套模板兜底，保證送出去的一定沒有捏造


【草稿格式：建議結構化】

    {"text": "開場白、追問", "items": [{"article_id": "0706016001", "reason": "選填"}]}

商品名稱、價格、價格帶由 render() 從帳本填進模板，LLM 不自己寫，所以這幾個欄位
從設計上就不會錯；reason 不填就用工具給的推薦理由。也接受純字串草稿（LLM 整段自由寫），
但那樣只能靠掃文字，抓得到的比較少（見下面「不檢核什麼」）。


【檢核什麼】

    1. unknown_item   items 的 article_id 不在帳本裡
    2. unknown_id     文字裡出現的商品編號（9–10 位數字）不在帳本裡
    3. price          文字裡的歐元金額不等於帳本裡任何一件商品的價格，也不是使用者說的預算
    4. rank / days    「第 N 名」「近 N 天」「N 天前」的數字沒有出現在工具回傳的理由或欄位裡
    5. band           平價／中價／高價對不上

items 裡 LLM 自己寫的 reason 只能用「那一件商品自己的」證據（較嚴）：價格只能是那件的價格，
名次只能是那件理由裡的名次。text 用整本帳本（較寬），因為開場白可能同時提到好幾件。


【不檢核什麼】

- 描述性的說法（「適合戶外婚禮」「不會太正式」）。這類不是數字、對不上欄位，交給評估階段的
  LLM-as-judge（提案 §2.2.4）。
- 純字串草稿裡的商品名稱。名稱是英文（prod_name），回覆是中文，LLM 常會翻譯或簡寫，
  比對很容易誤判。這是建議用結構化草稿的主要原因。
- text 裡的價格是「帳本裡任何一件」的價格就放行，不檢查是不是放在對的那件商品旁邊。
  結構化草稿的價格由 render() 填，不受影響；純字串草稿才有這個漏洞。
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

# ═══════════════════════════ 規則參數 ═══════════════════════════

MAX_RETRIES = 2          # 檢核不過時最多重寫幾次，之後兜底（提案只說「整段重新生成」，上限是這裡定的）
PRICE_TOL = 0.01         # 帶小數的金額要跟工具價格差不到 1 分
ALLOW_ROUNDED = True     # 整數金額等於工具價格四捨五入也算通過：24.99 寫成「25 歐」可以，「24 歐」不行
FALLBACK_N = 5           # 兜底模板列幾件

# 價格帶的中文說法（簡繁都收）。filters.py 的 price_band 只有這三段
BAND_WORDS = {
    "low": ("平價", "平价"),
    "mid": ("中價", "中价"),
    "high": ("高價", "高价"),
}

ID_RE = re.compile(r"(?<![\d.])\d{9,10}(?![\d.])")
PRICE_RE = re.compile(
    r"(?:€|EUR\s?)\s?(\d+(?:\.\d+)?)"                      # €24.99、EUR 25
    r"|(\d+(?:\.\d+)?)\s?(?:€|歐元|欧元|歐|欧|EUR|euros?)",   # 24.99 歐元、30 欧
    re.IGNORECASE)
RANK_RE = re.compile(r"第\s?(\d+)\s?名")
RECENT_RE = re.compile(r"近\s?(\d+)\s?天")
AGO_RE = re.compile(r"(\d+)\s?天前")
BAND_RE = re.compile("|".join(w for ws in BAND_WORDS.values() for w in ws))
WORD_BAND = {w: b for b, ws in BAND_WORDS.items() for w in ws}

# get_item_details 有 sales_7d / sales_28d，回傳過這兩欄就允許說「近 7 天」「近 28 天」
SALES_FIELD_DAYS = {"sales_7d": 7, "sales_28d": 28}


# ═══════════════════════════ 證據帳本 ═══════════════════════════

@dataclass
class Ledger:
    """一段對話的證據帳本。每段對話一本，不要跨顧客共用。

    items    article_id → 合併後的欄位。同一件被不同工具回傳過，欄位合併；
             推薦理由另外累積在 "_reasons"（同一件在不同輪可能有不同理由）
    calls    每次工具呼叫：第幾輪、哪個工具、參數、回傳了哪些 article_id（依原順序）
    budgets  使用者給過的 price_max（從工具參數的 constraints 收集），回覆裡複述預算是合法的
    """
    items: dict[str, dict] = field(default_factory=dict)
    calls: list[dict] = field(default_factory=list)
    budgets: set[float] = field(default_factory=set)
    requested_bands: set[str] = field(default_factory=set)
    turn: int = 0

    def new_turn(self) -> None:
        """使用者每說一句話呼叫一次。目前只用來標記，證據跨輪都有效。"""
        self.turn += 1

    def call(self, tool: str, fn: Callable[..., Any], **kwargs) -> Any:
        """呼叫工具並記帳。接 Agent 時：Agent 的工具分派統一走這裡，就不會漏記。"""
        return self.record(tool, kwargs, fn(**kwargs))

    def record(self, tool: str, args: dict, result: Any) -> Any:
        """記下一次工具呼叫的結果，原樣回傳 result。

        認得的格式：recommend 的 {"items": [...], "meta": {...}}，以及另外三個工具的
        list[dict]。get_item_details 的 other_colours 也一併記帳（那些顏色的價格是工具給的）。
        """
        rows = result.get("items", []) if isinstance(result, dict) else (result or [])
        ids = []
        for r in rows:
            self._add(r)
            ids.append(r["article_id"])
            for sib in r.get("other_colours") or []:
                self._add(sib)
        self._collect_constraints(args.get("constraints"))
        if isinstance(result, dict):
            self._collect_constraints(result.get("meta", {}).get("constraints"))
        self.calls.append({"turn": self.turn, "tool": tool, "args": args, "ids": ids})
        return result

    def _add(self, r: dict) -> None:
        aid = _norm_id(r["article_id"])
        cur = self.items.setdefault(aid, {"article_id": aid, "_reasons": []})
        for key, v in r.items():
            if key in ("article_id", "other_colours", "reason") or v is None:
                continue
            cur[key] = v
        if r.get("reason") and r["reason"] not in cur["_reasons"]:
            cur["_reasons"].append(r["reason"])

    def _collect_constraints(self, c: dict | None) -> None:
        if not c:
            return
        if c.get("price_max") is not None:
            self.budgets.add(float(c["price_max"]))
        bands = c.get("price_band")
        if bands:
            self.requested_bands.update([bands] if isinstance(bands, str) else bands)

    def __contains__(self, article_id: str) -> bool:
        return _norm_id(article_id) in self.items

    def get(self, article_id: str) -> dict | None:
        return self.items.get(_norm_id(article_id))

    def evidence(self, article_id: str | None = None) -> "Evidence":
        """整本帳本的證據（article_id=None），或只屬於某一件商品的證據。"""
        pool = [self.items[_norm_id(article_id)]] if article_id else list(self.items.values())
        ev = Evidence(prices=set(self.budgets), bands=set(self.requested_bands))
        for it in pool:
            if it.get("approx_price") is not None:
                ev.prices.add(float(it["approx_price"]))
            if it.get("price_band"):
                ev.bands.add(it["price_band"])
            for reason in it["_reasons"]:
                ev.ranks.update(int(n) for n in RANK_RE.findall(reason))
                ev.recent_days.update(int(n) for n in RECENT_RE.findall(reason))
                ev.ago_days.update(int(n) for n in AGO_RE.findall(reason))
            for f, d in SALES_FIELD_DAYS.items():
                if f in it:
                    ev.recent_days.add(d)
        return ev


@dataclass
class Evidence:
    prices: set[float] = field(default_factory=set)
    bands: set[str] = field(default_factory=set)
    ranks: set[int] = field(default_factory=set)
    recent_days: set[int] = field(default_factory=set)
    ago_days: set[int] = field(default_factory=set)


def _norm_id(x: Any) -> str:
    """商品編號一律 10 位、補前導零（README：被當成整數時前導零會消失）。"""
    return str(x).strip().zfill(10)


# ═══════════════════════════ 檢核 ═══════════════════════════

@dataclass
class Violation:
    kind: str       # unknown_item / unknown_id / price / rank / days / band / format
    where: str      # "text" 或 "items[0].reason"
    detail: str

    def __str__(self) -> str:
        return f"[{self.kind}] {self.where}：{self.detail}"


def normalize_draft(draft: Any) -> dict:
    """接受 dict、JSON 字串或純文字，統一成 {"text": str, "items": list}。"""
    if isinstance(draft, str):
        s = draft.strip()
        if s.startswith("{"):
            try:
                draft = json.loads(s)
            except json.JSONDecodeError:
                return {"text": draft, "items": []}
        else:
            return {"text": draft, "items": []}
    if not isinstance(draft, dict):
        raise TypeError(f"草稿要是 dict 或字串，收到 {type(draft).__name__}")
    return {"text": draft.get("text") or "", "items": list(draft.get("items") or [])}


def check(draft: Any, ledger: Ledger) -> list[Violation]:
    """檢核一份草稿。回傳違規清單，空清單 = 通過。"""
    d = normalize_draft(draft)
    out: list[Violation] = []
    out += _check_text(d["text"], "text", ledger, ledger.evidence())
    for i, it in enumerate(d["items"]):
        where = f"items[{i}]"
        if not isinstance(it, dict) or "article_id" not in it:
            out.append(Violation("format", where, "每件商品要是含 article_id 的物件"))
            continue
        if it["article_id"] not in ledger:
            out.append(Violation("unknown_item", where,
                                 f"{it['article_id']} 沒有被任何工具回傳過，不能推薦"))
            continue
        if it.get("reason"):
            out += _check_text(it["reason"], f"{where}.reason", ledger,
                               ledger.evidence(it["article_id"]))
    return out


def _check_text(s: str, where: str, ledger: Ledger, ev: Evidence) -> list[Violation]:
    out = []
    for m in ID_RE.finditer(s):
        if m.group() not in ledger:
            out.append(Violation("unknown_id", where, f"商品編號 {m.group()} 沒有被工具回傳過"))
    for m in PRICE_RE.finditer(s):
        p = float(m.group(1) or m.group(2))
        if not _price_ok(p, ev.prices):
            out.append(Violation("price", where,
                                 f"金額 {m.group().strip()} 對不上工具回傳的價格或使用者的預算"))
    for regex, pool, kind, label in (
            (RANK_RE, ev.ranks, "rank", "名次"),
            (RECENT_RE, ev.recent_days, "days", "「近 N 天」"),
            (AGO_RE, ev.ago_days, "days", "「N 天前」")):
        for m in regex.finditer(s):
            if int(m.group(1)) not in pool:
                out.append(Violation(kind, where, f"{label}「{m.group()}」不在工具回傳的理由或欄位裡"))
    for m in BAND_RE.finditer(s):
        if WORD_BAND[m.group()] not in ev.bands:
            out.append(Violation("band", where, f"「{m.group()}」跟工具回傳的價格帶對不上"))
    return out


def _price_ok(p: float, prices: set[float]) -> bool:
    for x in prices:
        if abs(p - x) <= PRICE_TOL:
            return True
        if ALLOW_ROUNDED and p == int(p) and math.floor(x + 0.5) == p:
            return True
    return False


# ═══════════════════════════ 輸出 ═══════════════════════════

def format_price(v: float | None) -> str:
    """跟 query_tools._price 同一種寫法，兩邊顯示一致。"""
    return f"約 €{v:.2f}" if v is not None else "價格未知"


def render(draft: Any, ledger: Ledger) -> str:
    """把通過檢核的結構化草稿排成要給使用者看的文字。商品欄位一律從帳本拿。

    接 Agent 時：如果介面（Streamlit）要畫卡片，改成回傳 dict 清單而不是字串。
    """
    d = normalize_draft(draft)
    lines = [d["text"].strip()] if d["text"].strip() else []
    for n, it in enumerate(d["items"], 1):
        a = ledger.get(it["article_id"])
        band = BAND_WORDS.get(a.get("price_band"), ("",))[0]
        price = format_price(a.get("approx_price")) + (f"，{band}" if band else "")
        kind = " / ".join(x for x in (a.get("index_group"), a.get("product_type")) if x)
        reason = it.get("reason") or (a["_reasons"][-1] if a["_reasons"] else "")
        line = f"{n}. {a.get('name', a['article_id'])}（{kind}，{a.get('colour', '')}，{price}）"
        lines.append(line + (f" — {reason}" if reason else ""))
    return "\n".join(lines)


def fallback(ledger: Ledger, n: int = FALLBACK_N) -> str:
    """重寫幾次都不過時的兜底：直接用最近一次有結果的工具回傳套模板，不經過 LLM。"""
    for c in reversed(ledger.calls):
        if c["ids"]:
            draft = {"text": "以下是我查到的結果：",
                     "items": [{"article_id": a} for a in c["ids"][:n]]}
            return render(draft, ledger)
    return "抱歉，我現在沒辦法確認商品資訊。可以換個說法，或告訴我想找的類別和預算嗎？"


def feedback_for(violations: list[Violation]) -> str:
    """給 LLM 重寫用的說明。接 Agent 時：放進下一次呼叫的 system / user 訊息。"""
    return ("上一份回覆有以下內容對不上工具回傳的資料，請修正後重寫。"
            "商品只能用工具回傳過的 article_id；價格、名次、天數只能照抄工具回傳的數字，"
            "不確定就不要寫數字。\n" + "\n".join(f"- {v}" for v in violations))


@dataclass
class Reply:
    text: str
    passed_first_try: bool                  # 算「幻覺率」用：第一份草稿就通過的比例
    attempts: int                           # 總共產生了幾份草稿
    used_fallback: bool
    history: list[list[Violation]] = field(default_factory=list)   # 每份草稿的違規清單


def respond(generate: Callable[[str | None], Any], ledger: Ledger,
            max_retries: int = MAX_RETRIES) -> Reply:
    """產生 → 檢核 → 重寫 → 兜底。

    generate(feedback) 回傳一份草稿。第一次 feedback 是 None，之後是 feedback_for() 的說明。
    接 Agent 時：generate 就是「帶著對話歷史再呼叫一次 LLM」，重寫時 LLM 也可以再呼叫工具，
    只要工具走 ledger.call() 記帳即可。
    """
    history = []
    feedback = None
    for attempt in range(1, max_retries + 2):
        draft = generate(feedback)
        violations = check(draft, ledger)
        history.append(violations)
        if not violations:
            return Reply(render(draft, ledger), attempt == 1, attempt, False, history)
        feedback = feedback_for(violations)
    return Reply(fallback(ledger), False, len(history), True, history)


def hallucination_rate(replies: list[Reply]) -> float:
    """第一份草稿就有違規的比例（提案風險表第 7 條的「幻覺率」，模擬對話評估時用）。"""
    return sum(not r.passed_first_try for r in replies) / len(replies) if replies else 0.0


# ═══════════════════════════ 示範 ═══════════════════════════

def sample_ledger() -> Ledger:
    """假的工具回傳，欄位與格式照 recommend.py、query_tools.py 的實際輸出。"""
    ledger = Ledger()
    ledger.new_turn()
    ledger.record("recommend",
                  {"customer_id": "c001", "constraints": {"product_type": "Dress", "price_max": 30,
                                                          "colour_exclude": ["Black"]}},
                  {"items": [
                      {"rank": 1, "article_id": "0706016001", "name": "Jade midi dress",
                       "product_type": "Dress", "product_group": "Garment Full body",
                       "colour": "Blue", "index_group": "Ladieswear", "approx_price": 24.99,
                       "price_band": "mid", "sources": ["segment"],
                       "reason": "Ladieswear × 25-34 近 5 天熱銷第 4 名"},
                      {"rank": 2, "article_id": "0751471001", "name": "Gyda dress",
                       "product_type": "Dress", "product_group": "Garment Full body",
                       "colour": "White", "index_group": "Divided", "approx_price": 19.99,
                       "price_band": "low", "sources": ["cooc"],
                       "reason": "常和你最近買的商品一起被購買"},
                      {"rank": 3, "article_id": "0610776002", "name": "Tilly dress",
                       "product_type": "Dress", "product_group": "Garment Full body",
                       "colour": "Pink", "index_group": "Ladieswear", "approx_price": 29.49,
                       "price_band": "mid", "sources": ["repurchase", "segment"],
                       "reason": "你 12 天前買過這件；Ladieswear × 25-34 近 5 天熱銷第 9 名"},
                  ],
                   "meta": {"customer_id": "c001", "constraints": {"price_max": 30}}})
    return ledger


def demo() -> None:
    ledger = sample_ledger()
    drafts = iter([
        # 第一份：捏造一件商品、價格寫錯、名次寫錯
        {"text": "幫你挑了幾件 30 歐元以內的洋裝，第一件只要 €17.99，是同年齡層熱銷第 1 名。",
         "items": [{"article_id": "0706016001"}, {"article_id": "0999999001"}]},
        # 第二份：照回饋修正
        {"text": "幫你挑了三件 30 歐元以內、非黑色的洋裝：",
         "items": [{"article_id": "0706016001"},
                   {"article_id": "0751471001", "reason": "平價，常和你最近買的商品一起被購買"},
                   {"article_id": "0610776002"}]},
    ])

    def generate(feedback):
        if feedback:
            print("── 回饋給 LLM ──\n" + feedback + "\n")
        return next(drafts)

    reply = respond(generate, ledger)
    print("── 最後送出 ──")
    print(reply.text)
    print(f"\n草稿數 {reply.attempts}、第一份就通過 {reply.passed_first_try}、"
          f"兜底 {reply.used_fallback}")


if __name__ == "__main__":
    if sys.argv[1:] == ["demo"]:
        demo()
    else:
        print(__doc__)
