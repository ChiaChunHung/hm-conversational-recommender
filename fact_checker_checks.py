"""
事實檢核器（fact_checker.py）的自動檢查。改了檢核規則之後都要重跑。

    python fact_checker_checks.py

不需要資料、不需要 API 金鑰：商品用下面 SEEN 的假資料，欄位與 evidence 的格式照 agent.py 的
Contract D。每個 test_ 函式也能用 pytest 跑。agent.py selftest 另外用真的引擎結果測同一套規則。

聊天機器人一律用英文回覆，所以案例都是英文句子，寫法照 agent.py 回覆提示詞要求的
（ranked No. 26、in the last 7 days、sold 168、affordable / mid-range / premium）。

一半的案例是「該擋的要擋下來」（捏造的編號、錯的名次、錯的價格帶……），
一半是「該放行的不能誤擋」（前幾輪的商品、複述使用者的預算、清單裡真的最好賣……）。
誤擋一樣是問題：會讓 LLM 一直重寫，最後句子被刪光，回覆只剩商品卡。

全部通過才印 PASS，否則以非零狀態結束。
"""

from __future__ import annotations

import sys

import fact_checker as fc

A1, A2, A3, OLD = "0706016001", "0751471001", "0610776002", "0599580001"


def _item(aid, name, band, price, ev):
    return {"article_id": aid, "name": name, "product_type": "Dress", "colour": "Black",
            "index_group": "Ladieswear", "approx_price": price, "price_band": band,
            "reason": "(reason written by the program)", "evidence": ev}


def _pop(s7, s28, prev):
    return {"sales_7d": s7, "sales_28d": s28, "sales_prev7d": prev, "trend_7d_vs_prev": round((s7 + 1) / (prev + 1), 2)}


SEEN = {
    A1: _item(A1, "Elizabeth dress", "mid", 29.99,
              {"segment": {"group": "50-59 × Ladieswear", "window_days": 5, "rank": 26}, "popularity": _pop(168, 600, 120)}),
    A2: _item(A2, "Gyda dress", "low", 19.99,
              {"repurchase": {"days_since_bought": 12, "purchase_days_12w": 2}, "popularity": _pop(240, 500, 89)}),
    A3: _item(A3, "Haley dress", "high", 49.99,
              {"copurchase": {"with": [{"article_id": "0123456789", "name": "Sandal", "times": 7, "same_product": False}]},
               "popularity": _pop(537, 1868, 1283)}),
    OLD: _item(OLD, "Becka hoodie", "low", 24.99, {"popularity": _pop(30, 90, 25)}),   # 前幾輪的清單
}
CARDS = [SEEN[A1], SEEN[A2], SEEN[A3]]          # 這一輪的清單


def bad(text, cards=CARDS, seen=SEEN, **kw) -> list[str]:
    """沒過的檢核項目（空清單 = 放行）。"""
    return [k for k, v in fc.check(text, seen, cards, **kw).items() if v and k != "ok"]


# ── 該放行的 ──

def test_own_evidence_passes():
    assert bad(f"[[item:{A1}]] is ranked No. 26 in 50-59 Ladieswear sales over the last 5 days.") == []
    assert bad(f"You bought [[item:{A2}]] 12 days ago.") == []
    assert bad(f"[[item:{A3}]] sold 1,868 in the last 28 days.") == []        # 千分位
    assert bad(f"[[item:{A3}]] is often bought with a sandal you bought, 7 times so far.") == []


def test_sentence_without_item_can_use_any_evidence():
    assert bad("One of them sold 240 in the last 7 days.") == []


def test_sentences_are_checked_separately():
    # 兩句各講各的商品：A1 的名次在第一句、A2 的天數在第二句，都對
    assert bad(f"[[item:{A1}]] is ranked No. 26 in sales. You bought [[item:{A2}]] 12 days ago.") == []


def test_earlier_turn_item_passes():
    assert bad(f"[[item:{OLD}]] from the last list would go well too.") == []


def test_budget_echo_and_count_pass():
    assert bad("I found 3 dresses, all under 30 euros.", budget=30) == []
    assert bad("Here are 3 items for you.") == []
    assert bad("All 3 items are worth a look.") == []


def test_requested_band_echo_passes():
    assert bad("Here are some affordable dresses.", cards=[SEEN[A1]], bands=["low"]) == []


def test_correct_band_passes():
    assert bad(f"[[item:{A2}]] is an affordable pick.") == []


def test_real_best_seller_passes():
    assert bad(f"[[item:{A3}]] is the best-selling one.") == []
    assert bad(f"[[item:{A3}]] is the top seller here.") == []


def test_style_allowed_when_describing_details():
    assert bad(f"[[item:{A1}]] has a flattering, slim-fit cut.", allow_style=True) == []


# ── 該擋的 ──

def test_hallucinated_id_blocked():
    assert bad("Have a look at [[item:0999999999]].") == ["hallucinated_ids"]


def test_bare_id_blocked():
    assert "bare_ids" in bad(f"Item {A1} is nice.")


def test_bare_id_without_leading_zero_blocked():
    assert "bare_ids" in bad(f"Item {A1.lstrip('0')} is nice.")


def test_price_in_text_blocked():
    assert "price_in_text" in bad("It costs about €19.99.")
    assert "price_in_text" in bad("Only 20 euros.")


def test_other_items_rank_blocked():
    assert "unsupported_numbers" in bad(f"[[item:{A2}]] is ranked No. 26 in sales over the last 5 days.")   # A1 的名次


def test_abbreviation_does_not_split_a_sentence():
    # 「No. 26」的句點不是句尾：切開的話「26」會變成沒有商品的句子，A2 的名次就能混過去
    assert "unsupported_numbers" in bad(f"[[item:{A2}]] is ranked No. 26 in sales.")


def test_made_up_numbers_blocked():
    assert "unsupported_numbers" in bad("One of them sold 99,999 in the last 7 days.")
    assert "unsupported_numbers" in bad("I found 13 items.")
    assert "unsupported_numbers" in bad(f"You bought [[item:{A2}]] 40 days ago.")


def test_wrong_band_blocked():
    assert bad(f"[[item:{A3}]] is an affordable pick.") == ["wrong_band"]                # A3 是 premium
    assert bad("These are all premium pieces.", cards=[SEEN[A1], SEEN[A2]]) == ["wrong_band"]   # 清單裡沒有 premium


def test_false_best_seller_blocked():
    assert "unsupported_claims" in bad(f"[[item:{A1}]] is the best-selling one.")
    assert "unsupported_claims" in bad(f"[[item:{A1}]] is the strongest seller on this list.")


def test_false_trend_blocked():
    assert "unsupported_claims" in bad(f"Sales of [[item:{A3}]] are growing.")         # A3 近 7 天比前 7 天少


def test_style_without_description_blocked():
    assert "style_without_description" in bad(f"[[item:{A1}]] has a flattering, slim-fit cut.")


def test_name_in_text_blocked():
    assert "name_in_text" in bad("I recommend the Elizabeth dress.")


def test_single_word_name_needs_exact_case():
    seen = {**SEEN, "0123450001": _item("0123450001", "Sweatshirt", "low", 14.99, {"popularity": _pop(5, 9, 4)})}
    assert "name_in_text" not in bad("A cozy sweatshirt goes well with it.", seen=seen, allow_style=True)
    assert "name_in_text" in bad("The Sweatshirt goes well with it.", seen=seen)


# ── 修正與渲染 ──

def test_autofix_name_and_style():
    out = fc.autofix('I recommend "Elizabeth dress". It has a flattering cut.', SEEN, CARDS)
    assert out == f"I recommend [[item:{A1}]].", out
    assert bad(out) == []


def test_autofix_collapses_duplicate_item():
    out = fc.autofix(f"I recommend [[item:{A1}]] Elizabeth dress for you.", SEEN, CARDS)
    assert out.count(f"[[item:{A1}]]") == 1, out


def test_autofix_collapses_name_repeated_in_parentheses():
    out = fc.autofix(f"[[item:{A1}]] (Elizabeth dress, black) is a good start.", SEEN, CARDS)
    assert out == f"[[item:{A1}]] (black) is a good start.", out


# 同名不同色（同一款兩個顏色）：12-14 實際對話出現「Ohlsson [12] is the Ohlsson [10] sweater in Mole」
SW1, SW2 = "0730683050", "0730683001"
TWINS = {SW1: {**_item(SW1, "Ohlsson", "mid", 24.99, {}), "colour": "Black"},
         SW2: {**_item(SW2, "Ohlsson", "mid", 24.99, {}), "colour": "Mole"}}
TWIN_CARDS = [TWINS[SW1], TWINS[SW2]]                      # 黑色排在前面


def test_autofix_same_name_points_to_item_in_sentence():
    out = fc.autofix(f"[[item:{SW2}]] is the Ohlsson sweater in Mole.", TWINS, TWIN_CARDS)
    assert SW1 not in out, out                             # 不能變成清單第一件（黑色）
    assert out.count(f"[[item:{SW2}]]") == 2, out


def test_autofix_same_name_without_item_in_sentence_uses_first_card():
    out = fc.autofix("Have a look at Ohlsson.", TWINS, TWIN_CARDS)
    assert out == f"Have a look at [[item:{SW1}]].", out


def test_render_names_repeated_item_once_per_sentence():
    fixed = fc.autofix(f"[[item:{SW2}]] is the Ohlsson sweater in Mole. [[item:{SW2}]] is also mid-range.",
                       TWINS, TWIN_CARDS)
    text, _ = fc.render(fixed, TWINS, TWIN_CARDS)
    body = text.split("\n\n")[0]
    assert body == "Ohlsson [2] is the Ohlsson sweater in Mole. Ohlsson [2] is also mid-range.", body


def test_strip_violations_keeps_clean_sentences():
    out = fc.strip_violations("The first sentence is fine. This one costs €20. The last one is fine too.", SEEN, CARDS)
    assert out == "The first sentence is fine. The last one is fine too.", out


def test_render_fills_names_and_cards():
    text, cards = fc.render(f"Have a look at [[item:{A2}]].", SEEN, CARDS)
    assert "Gyda dress [2]" in text and "approx. €19.99" in text and "Why:" in text and len(cards) == 3


def test_render_replaces_bare_id_without_leading_zero():
    text, _ = fc.render(f"Item {A2.lstrip('0')} is nice.", SEEN, CARDS)
    body = text.split("\n\n")[0]                          # 商品卡上本來就有完整編號，只看回覆本文
    assert "Gyda dress" in body and A2.lstrip("0") not in body, body


def test_hallucination_rate():
    drafts = [{}, {"name_in_text": ["x"]}, {"unsupported_numbers": ["rank:9"]}, {"wrong_band": ["affordable"]}]
    assert fc.hallucination_rate(drafts) == 0.5            # 直接寫名稱是格式問題，不算幻覺
    assert fc.hallucination_rate([]) == 0.0


def main() -> None:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    fails = []
    for name, f in tests:
        try:
            f()
            print(f"  ok    {name}")
        except AssertionError as e:
            fails.append(name)
            print(f"  FAIL  {name}  {e}")
    print(f"\n{len(tests) - len(fails)}/{len(tests)} 通過")
    if fails:
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
