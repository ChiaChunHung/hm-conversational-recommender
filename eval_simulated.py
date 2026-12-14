"""
模擬對話評估：對話層（B3）有沒有讓推薦更準。

做法
  1. 從保留週（2020-09-16 ~ 09-22）抽 N 位「09-16 前有購買紀錄的會員」，每人隨機一件這週真的買的商品當目標。
  2. 另一個 LLM（同為 Claude Haiku 5.5）扮演這位顧客，只知道目標的類別與顏色，不知道名稱和編號。
     第 1 句只說類別，之後說顏色，其他一律「不介意」，共 3 輪。
  3. 三組都是同一位顧客、同一件目標，逐人配對比較：
       B3   推薦引擎 + 對話：對話中任一份清單（或最後一份）出現目標就算命中
       B2   推薦引擎、不對話、無條件：recommend(customer, None)
       B2+  推薦引擎、不對話、直接給正確的類別與顏色當條件（「條件完全填對」的參照）
     配對差異用雙尾符號檢定（只看兩組結果不同的顧客）。
  4. 所有資料都用「今天 = 2020-09-16」的版本，引擎看不到保留週的購買紀錄（防止偷看答案）。
     不改 recommend / query_tools / agent：在這裡把它們用的日期從 09-23 換成 09-16。

限制：只比較不同推薦方式之間的準確度，不量測「有推薦 vs 沒推薦」的增量營收，那要靠線上 A/B 測試。
結果與說明：docs/simulated_dialogue_eval.md

用法（需要 .env 的 ANTHROPIC_API_KEY；100 段約 US$0.22、30 分鐘）：
    python eval_simulated.py --n 100 --seed 585
"""
from __future__ import annotations

import argparse
import functools
import inspect
import json
import math
import random
import sys
import time

import dataset  # noqa: E402
import recommend as rec  # noqa: E402
import query_tools as qt  # noqa: E402

AS_OF = dataset.HOLDOUT_START          # 2020-09-16
HOLD_END = dataset.HOLD_END            # 2020-09-23（不含）

# ---- 把「今天」換成 09-16 ----
rec.AS_OF = AS_OF
qt.AS_OF = AS_OF
for _name in ("recommend", "candidates", "features"):
    _orig = getattr(rec, _name)

    @functools.wraps(_orig)
    def _wrapped(*a, _orig=_orig, _sig=inspect.signature(_orig), **k):
        if "as_of" not in _sig.bind_partial(*a, **k).arguments:   # 呼叫端沒指定日期才補上 09-16
            k["as_of"] = AS_OF
        return _orig(*a, **k)
    setattr(rec, _name, _wrapped)

import agent  # noqa: E402  （在換日期之後才載入）

OUT_DIR = dataset.DATA_DIR / "sim_eval"
TURNS = 3

SIM_SYSTEM = """You are role-playing an online shopper talking to the H&M shopping assistant. Write in English.

This week you bought one specific item. What you know about it:
{attrs}

Rules:
- You never know or say the product name or ID, and you know nothing about it beyond its type and colour.
- Turn 1: say only what kind of item you want (its type), in one short, natural sentence. No colour yet.
- Later turns: if the assistant asked you a question, answer it using only the type and colour (say you don't mind about anything else). If it showed products and you have not said the colour yet, say the colour. If you already said both, say the list looks fine or ask to see a few more options of the same kind.
- Never ask about returns, delivery or anything else. One or two short sentences. Output only your message."""


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _sign_test(a: int, b: int) -> float:
    """雙尾符號檢定：a、b 是兩組結果不同的顧客數（只有甲命中 / 只有乙命中）。"""
    n = a + b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def sample(n: int, seed: int) -> list[dict]:
    """保留週買家中、09-16 之前有購買紀錄的會員，每人隨機一件這週買的商品。"""
    con = dataset.connect()
    rows = con.execute(f"""
        WITH buyers AS (
            SELECT DISTINCT customer_id FROM tx
            WHERE t_dat >= '{AS_OF}' AND t_dat < '{HOLD_END}'),
        members AS (
            SELECT b.customer_id FROM buyers b
            WHERE EXISTS (SELECT 1 FROM tx t WHERE t.customer_id = b.customer_id AND t.t_dat < '{AS_OF}'))
        SELECT customer_id FROM members ORDER BY hash(customer_id || '{seed}') LIMIT {n}""").fetchall()
    rnd = random.Random(seed)
    out = []
    for (cid,) in rows:
        items = con.execute(f"""
            SELECT DISTINCT t.article_id, a.product_code, a.prod_name, a.product_type_name,
                   a.product_group_name, a.perceived_colour_master_name, a.index_group_name,
                   a.graphical_appearance_name, a.detail_desc
            FROM tx t JOIN art_c a USING (article_id)
            WHERE t.customer_id = ? AND t.t_dat >= '{AS_OF}' AND t.t_dat < '{HOLD_END}'
            ORDER BY t.article_id""", [cid]).fetchall()
        bought = {r[0] for r in items}
        r = rnd.choice(items)
        out.append({"customer_id": cid, "article_id": r[0], "product_code": r[1], "name": r[2],
                    "product_type": r[3], "product_group": r[4], "colour": r[5], "index_group": r[6],
                    "pattern": r[7], "desc": (r[8] or "")[:300], "all_bought": sorted(bought)})
    return out


def attrs_text(t: dict) -> str:
    return f"- Type: {t['product_type']}\n- Colour: {t['colour']}"


def _hit(ids: list[str], t: dict) -> tuple[bool, bool]:
    exact = t["article_id"] in ids
    style = any(a[:7] == t["product_code"] for a in ids) if not exact else True
    return exact, style


def run_one(t: dict, client) -> dict:
    a = agent.Agent(t["customer_id"], client)
    transcript, sim_usage, agent_usage, lists, first_list_turn = [], {}, {}, [], None
    system = SIM_SYSTEM.format(attrs=attrs_text(t))
    for turn in range(1, TURNS + 1):
        convo = "\n\n".join(transcript) or "(The conversation has not started.)"
        resp = client.messages.create(
            model=agent.MODEL, max_tokens=400, system=system, thinking={"type": "disabled"},
            messages=[{"role": "user", "content": f"Conversation so far:\n{convo}\n\nWrite your message for turn {turn}."}])
        agent._add_usage(sim_usage, resp.usage)
        msg = agent._text(resp).strip().strip('"')
        if not msg:
            raise RuntimeError(f"simulator returned no text (stop_reason={resp.stop_reason})")
        r = a.turn(msg)
        for k, v in r["usage"].items():
            agent_usage[k] = agent_usage.get(k, 0) + v
        items = (r.get("result") or {}).get("items") or []
        ids = [it["article_id"] for it in items]
        if ids:
            lists.append(ids)
            first_list_turn = first_list_turn or turn
        shown = "; ".join(f"[{i + 1}] {it['name']} ({it['product_type']}, {it['colour']})"
                          for i, it in enumerate(items[:12]))
        reply = r["reply"].split("\n[1]")[0][:700]
        transcript.append(f"Customer: {msg}\nAssistant: {reply}" + (f"\n(Products shown: {shown})" if shown else ""))
    final = lists[-1] if lists else []
    b3_exact, b3_style = _hit(final, t)
    any_exact = any(_hit(l, t)[0] for l in lists)
    b2_ids = [it["article_id"] for it in rec.recommend(t["customer_id"], None, k=12)["items"]]
    b2_exact, b2_style = _hit(b2_ids, t)
    # B2+：不對話，直接把顧客會說的類別與顏色當硬性條件交給推薦引擎
    try:
        b2p_ids = [it["article_id"] for it in rec.recommend(
            t["customer_id"], {"product_type": [t["product_type"]], "colour": [t["colour"]]}, k=12)["items"]]
    except Exception:
        b2p_ids = []
    b2p_exact, b2p_style = _hit(b2p_ids, t)
    return {"customer_id": t["customer_id"][:12], "target": t["article_id"], "target_desc":
            f"{t['product_type']} / {t['colour']} / {t['index_group']}",
            "b3_exact": b3_exact, "b3_style": b3_style, "b3_any_exact": any_exact,
            "b2_exact": b2_exact, "b2_style": b2_style, "b2p_exact": b2p_exact, "b2p_style": b2p_style, "b2_any_bought": bool(set(b2_ids) & set(t["all_bought"])),
            "first_list_turn": first_list_turn, "lists": len(lists),
            "agent_usage": agent_usage, "sim_usage": sim_usage,
            "agent_cost": agent._cost(agent_usage), "sim_cost": agent._cost(sim_usage),
            "transcript": transcript}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=585)
    args = ap.parse_args()
    client = agent.make_client()
    targets = sample(args.n, args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rows, t0 = [], time.time()
    for i, t in enumerate(targets, 1):
        try:
            r = run_one(t, client)
        except Exception as e:  # 單段失敗不中斷
            print(f"[{i}/{len(targets)}] ERROR {type(e).__name__}: {e}")
            continue
        rows.append(r)
        print(f"[{i}/{len(targets)}] {r['target_desc']:<45} B3 {'HIT' if r['b3_style'] else '-':<3} "
              f"B2 {'HIT' if r['b2_style'] else '-':<3} B2+ {'HIT' if r['b2p_style'] else '-':<3} ${r['agent_cost'] + r['sim_cost']:.4f}", flush=True)
    (OUT_DIR / f"sim_{stamp}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    n = len(rows)
    tok = {k: sum(r["agent_usage"].get(k, 0) + r["sim_usage"].get(k, 0) for r in rows)
           for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
    cost = sum(r["agent_cost"] + r["sim_cost"] for r in rows)
    print(f"\n完成 {n} 段，{time.time() - t0:.0f} 秒")
    for key, label in [("b3_exact", "B3 命中（同一件）"), ("b3_style", "B3 命中（同款含其他顏色）"),
                       ("b3_any_exact", "B3 任一輪清單命中（同一件）"),
                       ("b2_exact", "B2 命中（同一件）"), ("b2_style", "B2 命中（同款含其他顏色）"),
                       ("b2p_exact", "B2+ 命中（同一件）"), ("b2p_style", "B2+ 命中（同款含其他顏色）")]:
        k = sum(r[key] for r in rows)
        lo, hi = _wilson(k, n)
        print(f"  {label:<28} {k}/{n} = {k / max(n, 1):.1%}  95% CI [{lo:.1%}, {hi:.1%}]")
    print("  配對比較（只有前者命中 / 只有後者命中，雙尾符號檢定）：")
    for x, y, label in [("b3_any_exact", "b2_exact", "B3 任一輪 vs B2"), ("b3_exact", "b2_exact", "B3 最後清單 vs B2"),
                        ("b3_any_exact", "b2p_exact", "B3 任一輪 vs B2+")]:
        a = sum(r[x] and not r[y] for r in rows)
        b = sum(r[y] and not r[x] for r in rows)
        print(f"    {label:<18} {a} / {b}  p = {_sign_test(a, b):.2g}")
    ft = sorted(r["first_list_turn"] for r in rows if r["first_list_turn"])
    if ft:
        print(f"  第一次給清單的輪數：中位數 {ft[len(ft) // 2]}（{len(ft)}/{n} 段有給清單）")
    print(f"  tokens：輸入 {tok['input_tokens']:,}（快取讀 {tok['cache_read_input_tokens']:,}、"
          f"快取寫 {tok['cache_creation_input_tokens']:,}），輸出 {tok['output_tokens']:,}")
    print(f"  費用 ${cost:.4f}（每段 ${cost / max(n, 1):.4f}；助理 ${sum(r['agent_cost'] for r in rows):.4f}，"
          f"模擬顧客 ${sum(r['sim_cost'] for r in rows):.4f}）")
    print(f"  明細：{OUT_DIR / f'sim_{stamp}.jsonl'}")


if __name__ == "__main__":
    main()
