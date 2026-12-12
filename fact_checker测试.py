"""
事實檢核器的自動檢查。改 fact_checker.py 的規則之後都要重跑。

    python fact_checker_checks.py

不需要資料、不需要 API 金鑰：工具回傳用 fact_checker.sample_ledger() 的假資料，
欄位與格式照 recommend.py、query_tools.py 的實際輸出。每個 test_ 函式也能用 pytest 跑。

一半的案例是「該擋的要擋下來」（捏造商品、錯的價格、錯的名次……），
一半是「該放行的不能誤擋」（前幾輪的商品、四捨五入的價格、複述使用者預算……）。
誤擋一樣是問題：會讓 LLM 一直重寫，最後全部掉到兜底模板。

全部通過才印 PASS，否則以非零狀態結束。
"""

from __future__ import annotations

import sys

import fact_checker as fc

A1, A2, A3 = "0706016001", "0751471001", "0610776002"   # sample_ledger() 裡的三件


def kinds(draft, ledger=None) -> list[str]:
    return [v.kind for v in fc.check(draft, ledger or fc.sample_ledger())]


# ── 該放行的 ──

def test_structured_draft_passes():
    d = {"text": "幫你挑了三件 30 歐元以內的洋裝：",
         "items": [{"article_id": A1}, {"article_id": A2}, {"article_id": A3}]}
    assert kinds(d) == []


def test_render_takes_fields_from_ledger():
    out = fc.render({"text": "看看這些：", "items": [{"article_id": A2}]}, fc.sample_ledger())
    assert "Gyda dress" in out and "約 €19.99" in out and "平價" in out
    assert "常和你最近買的商品一起被購買" in out       # 沒寫 reason 就用工具的理由


def test_tool_facts_in_text_pass():
    assert kinds("第一件是近 5 天熱銷第 4 名，約 €24.99；第三件你 12 天前買過。") == []


def test_rounded_price_passes():
    assert kinds("大約 25 歐。") == []                  # 24.99 四捨五入


def test_user_budget_echo_passes():
    assert kinds("都在 30 欧元以内。") == []            # price_max=30 是使用者說的


def test_earlier_turn_item_passes():
    ledger = fc.sample_ledger()
    ledger.new_turn()
    ledger.record("search_catalog", {"constraints": {"product_type": "Sweater"}},
                  [{"article_id": "0108775015", "name": "Strap top", "approx_price": 4.99,
                    "price_band": "low"}])
    assert kinds({"text": "", "items": [{"article_id": A1}]}, ledger) == []


def test_other_colours_are_evidence():
    ledger = fc.Ledger()
    ledger.record("get_item_details", {"article_ids": [A1]},
                  [{"article_id": A1, "name": "Jade", "approx_price": 24.99, "price_band": "mid",
                    "sales_7d": 31, "sales_28d": 120,
                    "other_colours": [{"article_id": "0706016002", "colour": "Black",
                                       "approx_price": 22.99, "price_band": "mid"}]}])
    assert kinds({"text": "黑色款約 €22.99，近 28 天也賣得不錯。",
                  "items": [{"article_id": "0706016002"}]}, ledger) == []


def test_id_without_leading_zero_matches():
    assert kinds({"text": "", "items": [{"article_id": "706016001"}]}) == []


def test_json_string_draft():
    assert kinds('{"text": "看看這件", "items": [{"article_id": "%s"}]}' % A1) == []


# ── 該擋的 ──

def test_unknown_item_blocked():
    assert kinds({"text": "", "items": [{"article_id": "0999999001"}]}) == ["unknown_item"]


def test_unknown_id_in_text_blocked():
    assert kinds("也可以看看 0999999001 這件。") == ["unknown_id"]


def test_wrong_price_blocked():
    assert kinds("只要 €17.99。") == ["price"]
    assert kinds("大約 24 歐。") == ["price"]           # 24.99 四捨五入是 25，不是 24


def test_wrong_rank_and_days_blocked():
    assert kinds("熱銷第 1 名") == ["rank"]
    assert kinds("近 3 天熱銷") == ["days"]
    assert kinds("你 30 天前買過") == ["days"]


def test_wrong_band_blocked():
    assert kinds("都是高價款。") == ["band"]


def test_item_reason_uses_only_its_own_evidence():
    # €19.99 是 A2 的價格，寫在 A1 的理由裡就不對；整段 text 層級則會放行（已知限制）
    d = {"text": "", "items": [{"article_id": A1, "reason": "只要 €19.99"}]}
    assert kinds(d) == ["price"]
    d = {"text": "", "items": [{"article_id": A1, "reason": "平價又好搭"}]}
    assert kinds(d) == ["band"]                          # A1 是中價


# ── 重寫與兜底 ──

def test_respond_retries_then_passes():
    drafts = iter([{"text": "", "items": [{"article_id": "0999999001"}]},
                   {"text": "", "items": [{"article_id": A1}]}])
    seen = []

    def gen(feedback):
        seen.append(feedback)
        return next(drafts)

    r = fc.respond(gen, fc.sample_ledger())
    assert r.attempts == 2 and not r.passed_first_try and not r.used_fallback
    assert seen[0] is None and "0999999001" in seen[1]  # 第二次有收到違規說明
    assert "Jade" in r.text


def test_respond_falls_back_after_max_retries():
    r = fc.respond(lambda fb: "第一名只要 €1！", fc.sample_ledger())
    assert r.used_fallback and r.attempts == fc.MAX_RETRIES + 1
    assert "Jade" in r.text and "€1！" not in r.text


def test_fallback_without_any_tool_result():
    r = fc.respond(lambda fb: "€1", fc.Ledger())
    assert r.used_fallback and "沒辦法確認" in r.text


def test_hallucination_rate():
    ok = fc.Reply("x", True, 1, False)
    bad = fc.Reply("x", False, 2, False)
    assert fc.hallucination_rate([ok, ok, bad, bad]) == 0.5


def main() -> None:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, f in tests:
        try:
            f()
            print(f"  ok    {name}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {name} {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} 通過")
    print("PASS" if not failed else "FAIL")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
