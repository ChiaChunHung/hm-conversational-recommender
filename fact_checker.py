"""
事實檢核器：LLM 寫的回覆送到使用者面前之前，確認裡面提到的商品、數字、說法都有出處。
提案 §2.2.1 的「事實檢核器」、附錄 B 的「事實檢核規則」、風險表第 7 條（幻覺率）。

    from fact_checker import check, autofix, strip_violations, render
    python fact_checker_checks.py        自動檢查（不需要資料、不需要 API 金鑰）

只管「檢核與渲染」：不呼叫 LLM、不碰對話狀態，所以可以單獨測。agent.py 的回覆那一步（⑤）這樣用：

    LLM 寫草稿 → autofix（程式能修的先修）→ check → 沒過就請 LLM 重寫一次
    → 還是沒過就 strip_violations（刪掉違規的句子）→ render（[[item:編號]] 換成名稱、附商品卡）

商品卡由程式從引擎結果產生，不經過 LLM，所以就算句子被刪光，使用者看到的商品與價格還是對的。


【輸入】

    seen    整段對話裡引擎回傳過的商品 {article_id: 商品}。商品有 name、approx_price、price_band
            與 evidence（agent.py 的 Contract D：segment、repurchase、copurchase、popularity…）
    cards   這一輪的商品卡（清單順序）
    budget  使用者給的預算（歐元）；bands  使用者要求的價格帶（low / mid / high）

LLM 的文字只能用 [[item:編號]] 指商品；名稱、價格由 render() 從 seen 填，LLM 不自己寫。


【check() 檢核什麼】（回傳 dict 的鍵，全部是空的才放行）

    hallucinated_ids           [[item:編號]] 的編號沒被引擎回傳過
    bare_ids                   直接寫商品編號（10 位，或少了開頭 0 的 9 位）
    price_in_text              寫了金額。價格只能出現在商品卡；複述使用者的預算可以
    unsupported_numbers        名次、天數、銷量、百分比、次數、件數對不上 evidence。
                               句子裡有 [[item:編號]] 時只能用那幾件的證據（不能把 A 的名次講成 B 的）
    unsupported_claims         「最好賣」不是清單裡真的最高、「成長／下滑」對不上趨勢
    wrong_band                 affordable／mid-range／premium 對不上商品的價格帶。沒提到商品的句子，可以是清單裡
                               任一件的價格帶或使用者要求的價格帶
    name_in_text               直接寫商品名稱（autofix 會換成 [[item:編號]]）
    style_without_description  沒有商品描述卻講版型、材質（只有查細節時手上有描述，allow_style）

聊天機器人一律用英文回覆，規則只認英文。寫法（ranked No. 26、in the last 7 days、sold 168、affordable……）
跟 agent.py 回覆提示詞要求 LLM 的寫法一致；LLM 換了說法就可能漏抓，所以提示詞和這裡要一起改。

描述性的說法（「適合戶外婚禮」）不是數字、對不上欄位，不在這裡檢核，交給評估階段的
LLM-as-judge（提案 §2.2.4）。


【沿革】

原本有兩份：agent.py 內建一份（在用），另一份是獨立的原型（Ledger、respond，沒接上 agent）。
2026-12 合成這一份：以 agent.py 的為主，因為它擋得更多（銷量、比較級、趨勢、款式說法，而且價格
只准出現在商品卡）；從原型補進三項：價格帶用語（wrong_band）、少了開頭 0 的編號、幻覺率統計
（hallucination_rate）。原型的「重寫兩次後改用模板」沒有採用：刪掉違規句子就夠，對話不會中斷，
少一次 LLM 呼叫也比較快。
"""

from __future__ import annotations

import re

_PLACEHOLDER = re.compile(r"\[\[item:\s*(\d{10})\s*\]\]")
# 商品編號：10 位、開頭是 0；LLM 偶爾會把開頭的 0 吃掉，寫成 9 位
_BARE_ID = re.compile(r"(?<![\d.,])(?:0\d{9}|[1-9]\d{8})(?![\d.,])")
_PRICE_TEXT = re.compile(r"(?:€|\$|EUR\s?|USD\s?)\s*\d+(?:\.\d+)?"
                         r"|\d+(?:\.\d+)?\s*(?:€|USD|EUR|SEK|kr|euros?|dollars?|bucks)(?![A-Za-z])", re.I)
# 句子切點：問號、驚嘆號、換行，以及句點後面接空白、再接大寫字母、引號或 [[
#（「19.99」「No. 26」的句點不會被切開）
_STOP = r"(?<=[!?\n])|(?<=\.)(?=\s+[A-Z\[\"'(“])"
_SENT = re.compile(r"(?<=;)|" + _STOP)
_SENT_STRIP = re.compile(_STOP)                                 # 刪句子時不在分號切，免得留下半句

# 數字：常寫千分位（1,868），比對前去掉逗號
_N = r"(\d{1,3}(?:,\d{3})+|\d+)"
# 回覆裡可能引用的數字事實，以及它在 evidence 裡的出處（Contract D）。寫法跟 agent.py 回覆提示詞
# 要求 LLM 的寫法一致（ranked No. 26、in the last 7 days、sold 168……）
_FACTS = {
    "rank": (re.compile(r"\brank(?:ed|s|ing)?\s+(?:No\.?\s*|#\s*|number\s+)?" + _N, re.I),
             re.compile(r"(?:\bNo\.|#)\s*" + _N + r"\s+(?:best[- ]?sell|top[- ]?sell|in (?:sales|popularity))", re.I),
             re.compile(r"\b" + _N + r"(?:st|nd|rd|th)[- ](?:best|top|most)\b", re.I)),
    "days_ago": (re.compile(r"\b" + _N + r"\s*days?\s+ago\b", re.I),),
    "window": (re.compile(r"\b(?:last|past|previous)\s+" + _N + r"\s*days?\b", re.I),),
    "sales": (re.compile(r"\b(?:sold|sales of|selling)\s+(?:about\s+|around\s+|over\s+|nearly\s+)?" + _N, re.I),
              re.compile(r"(?<![\d.,])" + _N + r"\s+(?:units?\s+|pieces?\s+|items?\s+)?sold\b", re.I)),
    "percent": (re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.I),),
    "times": (re.compile(r"(?<![\d.,])" + _N + r"\s*times\b", re.I),),
    "count": (re.compile(r"(?<![\d.,#])" + _N + r"\s+(?:items?|pieces?|products?|options?|picks?|styles?|results?)\b",
                         re.I),),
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


# 價格帶的說法，對應 filters.py 的 price_band（寫法同 agent.py 的 BAND_NAME 與回覆提示詞）
_BAND_WORDS = {"low": ("affordable", "budget-friendly", "inexpensive", "low-priced", "lower-priced"),
               "mid": ("mid-range", "mid-priced", "moderately priced"),
               "high": ("premium", "high-end", "high-priced", "higher-priced")}
_BAND = re.compile(r"(?<![A-Za-z-])(?:" + "|".join(sorted((re.escape(w) for ws in _BAND_WORDS.values() for w in ws),
                                                          key=len, reverse=True)) + r")(?![A-Za-z])", re.I)
_WORD_BAND = {w.lower(): b for b, ws in _BAND_WORDS.items() for w in ws}

_SUPERLATIVE = re.compile(r"\b(?:best|top|strongest|biggest)[- ]?sellers?\b"
                          r"|\b(?:best|top)[- ]selling\s+(?:one|item|piece|pick|option|of)\b"
                          r"|\bmost popular\b|\bsells? the most\b|\bsold the most\b|\bhighest sales\b"
                          r"|\bmost (?:bought|purchased)\b", re.I)
_TREND_UP = re.compile(r"\b(?:growing|grew|rising|increasing|increased|trending up|picking up|climbing|surging"
                       r"|up from)\b", re.I)
_TREND_DOWN = re.compile(r"\b(?:declining|declined|falling|fell|dropping|dropped|decreasing|decreased|slowing|slowed"
                         r"|cooling|down from)\b", re.I)
# 款式、材質的說法。清單類結果只給 LLM 名稱與證據、沒有商品描述，講這些一定是猜的（多半從名稱猜）
_STYLE_CLAIM = re.compile(r"\b(?:slim[- ]fit(?:ting)?|loose[- ]fit(?:ting)?|relaxed[- ]fit|fitted|form[- ]fitting"
                          r"|flattering|silhouette|tailored|draped?|drapey|stretchy|fabric|material|breathable"
                          r"|lightweight|cozy|cosy|comfortable|comfy)\b", re.I)


def _name_re(name: str) -> re.Pattern:
    """商品名稱在文字裡的樣子。前後不能接英數字（Basic 不會吃掉 basics）。
    單字名稱（Sweatshirt、Maxi）只認大小寫完全一樣的：句子裡的 sweatshirt 多半是普通名詞，不是那件商品。"""
    core = r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])"
    return re.compile(core, re.I if " " in name.strip() else 0)


def _num(n: str) -> str:
    return n.replace(",", "")


def check(text: str, seen: dict, cards: list[dict] | None = None, allow_style: bool = False,
          budget: float | None = None, bands: list[str] | None = None) -> dict:
    """事實檢核（B11）：回傳違規清單，ok=True 代表可以放行。

    數字必須出自 evidence。句子裡有 [[item:編號]] 時，只能用**那幾件**的證據
    （不能把 A 的排名講成 B 的）；沒提到商品的句子，可以用任何一件的證據。
    """
    everything = _merge([facts(it.get("evidence")) for it in seen.values()])
    small = {str(n) for n in range(1, 4)} | ({str(len(cards))} if cards else set())   # 「3 picks」「these 12 items」
    everything["count"] |= small
    bad = []
    for sent in _SENT.split(text):
        ids = [a for a in _PLACEHOLDER.findall(sent) if a in seen]
        allowed = _merge([facts(seen[a].get("evidence")) for a in ids]) if ids else everything
        if ids:
            allowed["count"] |= small
        plain = _PLACEHOLDER.sub("", sent)
        for kind, pats in _FACTS.items():
            for pat in pats:
                bad += [f"{kind}:{n}" for n in map(_num, pat.findall(plain))
                        if str(round(float(n))) not in allowed[kind] and n not in allowed[kind]]
    # 比較級與趨勢：句子裡提到的商品必須真的是清單內最高、真的在成長／下滑
    claims = []
    pool = cards or []
    for sent in _SENT.split(text):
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
    # 價格帶：提到商品的句子只能用那幾件的價格帶；沒提到商品的句子，可以是清單裡任一件或使用者要求的
    wrong_band = []
    list_bands = {c.get("price_band") for c in (cards or seen.values())} | set(bands or [])
    for sent in _SENT.split(text):
        ids = [a for a in _PLACEHOLDER.findall(sent) if a in seen]
        ok_bands = {seen[a].get("price_band") for a in ids} if ids else list_bands
        wrong_band += [w for w in _BAND.findall(_PLACEHOLDER.sub("", sent)) if _WORD_BAND[w.lower()] not in ok_bands]
    style = [] if allow_style else sorted({w.lower() for w in _STYLE_CLAIM.findall(_PLACEHOLDER.sub("", text))})
    # 商品名稱只能由程式渲染（[[item:編號]]），文字裡直接寫名稱就沒辦法保證對應到哪件
    plain = _PLACEHOLDER.sub("", text)
    names = sorted({it["name"] for it in seen.values() if len(it.get("name") or "") >= 4
                    and _name_re(it["name"]).search(plain)})
    c = {"hallucinated_ids": [a for a in _PLACEHOLDER.findall(text) if a not in seen],
         "bare_ids": _BARE_ID.findall(_PLACEHOLDER.sub("", text)),
         # 商品價格只能出現在商品卡上；重述使用者自己給的預算可以
         "price_in_text": [m for m in _PRICE_TEXT.findall(text)
                           if budget is None or float(re.search(r"\d+(?:\.\d+)?", m).group()) != float(budget)],
         "unsupported_numbers": bad,
         "unsupported_claims": claims,
         "wrong_band": wrong_band,
         "name_in_text": names,
         "style_without_description": style}
    c["ok"] = not any(c.values())
    return c


def strip_violations(text: str, seen: dict, cards: list[dict] | None = None, allow_style: bool = False,
                     budget: float | None = None, bands: list[str] | None = None) -> str:
    """重寫後還是沒過：刪掉有違規內容的句子，只留乾淨的（D15）。"""
    parts = _SENT_STRIP.split(text)
    return "".join(p for p in parts if check(p, seen, cards, allow_style, budget, bands)["ok"]).strip()


def autofix(text: str, seen: dict, cards: list[dict] | None = None, allow_style: bool = False) -> str:
    """不用 LLM 重寫就能修的違規，程式直接修（省一次 LLM 呼叫，約 2–4 秒）：

    - 直接寫出的商品名稱 → 換成 [[item:編號]]
    - 沒有描述卻講版型、材質 → 刪掉那一句
    編造的編號、數字、比較級是事實錯誤，留給 LLM 重寫。

    **同名商品**：H&M 同一款不同顏色是不同編號、同一個名稱（兩件都叫 Ohlsson）。一句話裡已經用
    [[item:編號]] 提到其中一件時，同一句的名稱指的就是那一件（「[[item:A]] is the Ohlsson sweater
    in Mole」）；句子裡沒提到同名的商品，才取清單裡排最前面的那件。以前一律取最前面的，同一句就會
    變成兩件不同的商品（Ohlsson [12] is the Ohlsson [10]…）。
    """
    order = {c["article_id"]: i for i, c in enumerate(cards or [])}
    by_name: dict[str, tuple[str, str]] = {}
    for aid, it in sorted(seen.items(), key=lambda kv: order.get(kv[0], 10 ** 6)):
        name = it.get("name") or ""
        if len(name) >= 4:
            by_name.setdefault(name.lower(), (aid, name))
    keys = sorted(by_name, key=len, reverse=True)               # 長的先換，避免短名稱吃掉長名稱的一部分
    parts = []
    for part in _SENT_STRIP.split(text):
        here = [a for a in _PLACEHOLDER.findall(part) if a in seen]
        for key in keys:
            aid, name = by_name[key]
            aid = next((a for a in here if (seen[a].get("name") or "").lower() == key), aid)
            core = _name_re(name)
            # 前後的引號也一起換掉
            pat = re.compile(r"(?:[\"“]\s*)?" + core.pattern + r"(?:\s*[\"”])?(?!\]\])", core.flags)
            part = pat.sub(f"[[item:{aid}]]", part)
        parts.append(part)
    text = "".join(parts)
    text = re.sub(r"(\[\[item:\d{10}\]\])\s*\[\d+\]", r"\1", text)   # 名稱 [3] → 去掉 LLM 自己寫的編號
    # LLM 同時寫了 [[item:X]] 和名稱時，名稱換完會變成同一件出現兩次：並排（X X）或括號裡再講一次
    #（X (X, yellow)），只留第一個
    text = re.sub(r"(\[\[item:(\d{10})\]\])(\s*\(?\s*)\[\[item:\2\]\]\s*,?\s*", r"\1\3", text)
    if not allow_style:
        parts = _SENT_STRIP.split(text)
        text = "".join(p for p in parts if not _STYLE_CLAIM.search(_PLACEHOLDER.sub("", p)))
    return text.strip()


def render(text: str, seen: dict, cards: list[dict]) -> tuple[str, list[dict]]:
    """把 [[item:ID]] 換成名稱與卡片編號，最後附上所有商品卡。回傳 (給人看的文字, 卡片)。

    同一件商品在同一句裡第二次出現時只寫名稱、不再加編號：「Ohlsson [12] is the Ohlsson sweater in
    Mole」，而不是「Ohlsson [12] is the Ohlsson [12] sweater」。
    """
    cards = list(cards)
    shown: set[str] = set()                      # 這一句已經寫過編號的商品

    def sub(m):
        aid = m.group(1)
        if aid not in seen:
            return ""
        if aid in shown:
            return seen[aid]["name"]
        shown.add(aid)
        if all(c["article_id"] != aid for c in cards):
            cards.append(seen[aid])
        n = next(i for i, c in enumerate(cards, 1) if c["article_id"] == aid)
        return f"{seen[aid]['name']} [{n}]"

    def per_sentence(part: str) -> str:
        shown.clear()
        return _PLACEHOLDER.sub(sub, part)

    def bare(m):
        aid = m.group(0).zfill(10)
        return seen[aid]["name"] if aid in seen else ""

    body = "".join(per_sentence(p) for p in _SENT_STRIP.split(text))
    body = _BARE_ID.sub(bare, body)
    body = re.sub(r"[ \t]+\n", "\n", body).strip()
    if cards:
        lines = []
        for n, it in enumerate(cards, 1):
            p = it.get("approx_price")
            price = f"approx. €{p:.2f}" if p else "price unknown"
            lines.append(f"[{n}] {it['name']} | {it['product_type']} · {it['colour']} | "
                         f"{it['index_group']} | {price}\n    Why: {it.get('reason') or '—'}  #{it['article_id']}")
        body += "\n\n" + "\n".join(lines)
        body += "\n\n(Prices are approximate, estimated from the data; the currency is assumed to be euros.)"
    return body, cards


# ═══════════════════════════ 幻覺率 ═══════════════════════════

# 算「幻覺」的違規：事實錯了。直接寫名稱、編號、價格是格式問題（寫的可能是對的），不算進來
FACTUAL = ("hallucinated_ids", "unsupported_numbers", "unsupported_claims", "wrong_band",
           "style_without_description")


def hallucination_rate(first_drafts: list[dict]) -> float:
    """第一稿就有事實錯誤的回覆比例（風險表第 7 條的「幻覺率」）。

    first_drafts 是每一則回覆第一稿的違規（check() 的結果，或 agent 記的 first_pass）。
    量的是 LLM 本身的幻覺程度；送到使用者面前的回覆已經過檢核，應該是 0。
    """
    if not first_drafts:
        return 0.0
    return sum(any(d.get(k) for k in FACTUAL) for d in first_drafts) / len(first_drafts)
