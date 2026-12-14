"""
Web chat demo (proposal W11: Streamlit). All dialogue logic is in agent.py; this file only draws
the chat box.

    streamlit run app.py                  as a first-time visitor
    streamlit run app.py -- --member      as a returning customer (personalised recommendations)

Needs ANTHROPIC_API_KEY in .env at the repo root (same as `python main.py chat`) and the serving
database from `python recommend.py build`. Each reply is the text agent.turn() renders: the
assistant's comments followed by the product list (prices and reasons come from the program).
"""
from __future__ import annotations

import sys
from html import escape as esc

import streamlit as st

import agent as A

st.set_page_config(page_title="H&M Shopping Assistant", page_icon="🛍️")


@st.cache_resource(show_spinner="Loading…")
def make_agent_parts():
    try:
        client = A.make_client()
    except SystemExit as e:          # make_client exits when the key is missing
        return None, str(e)
    member = A._known_customer() if "--member" in sys.argv else None
    return client, member


client, member = make_agent_parts()
if client is None:
    st.error("ANTHROPIC_API_KEY not found. Add a line ANTHROPIC_API_KEY=... to the .env file in the repo root "
             "and restart.")
    st.stop()

def new_conversation() -> None:
    """A fresh agent forgets the criteria and lists; the chat history is cleared too."""
    st.session_state.agent = A.Agent(member, client)
    st.session_state.messages = []


if "agent" not in st.session_state:
    new_conversation()

title, button = st.columns([4, 1], vertical_alignment="center")
title.title("🛍️ H&M Shopping Assistant")
button.button("↻ New chat", on_click=new_conversation, use_container_width=True,
              disabled=not st.session_state.messages, help="Start over: clears the chat and all criteria")


def show(text: str) -> None:
    """Keep line breaks; show * and _ literally, not as markdown."""
    st.markdown(text.replace("*", "\\*").replace("_", "\\_").replace("\n", "  \n"))


BAND = {"low": "💚 affordable", "mid": "💛 mid-price", "high": "💜 premium"}

# One row of same-size cards that scrolls sideways. Long names and reasons are cut with "…"
# so every card keeps the same width and height.
CARD_CSS = """<style>
.hm-row{display:flex;gap:12px;overflow-x:auto;padding:4px 2px 12px;scroll-snap-type:x mandatory}
.hm-card{flex:0 0 220px;height:250px;box-sizing:border-box;padding:14px;border-radius:10px;
  border:1px solid rgba(128,128,128,.35);display:flex;flex-direction:column;gap:6px;
  scroll-snap-align:start;overflow:hidden}
.hm-name{font-weight:600;line-height:1.3;display:-webkit-box;-webkit-line-clamp:2;
  -webkit-box-orient:vertical;overflow:hidden;min-height:2.6em}
.hm-meta,.hm-why,.hm-id{font-size:.82rem;opacity:.7}
.hm-meta{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.hm-price{font-weight:600}
.hm-why{flex:1;display:-webkit-box;-webkit-line-clamp:4;-webkit-box-orient:vertical;overflow:hidden}
.hm-note{font-size:.8rem;opacity:.6}
</style>"""


def show_cards(cards: list[dict]) -> None:
    """All cards in one sideways-scrolling row. Numbers match the [n] in the reply."""
    if not cards:
        return
    out = []
    for n, it in enumerate(cards, 1):
        p = it.get("approx_price")
        price = f"~€{p:.2f} {BAND.get(it.get('price_band') or '', '')}" if p else "price unknown"
        why = it.get("reason") or "—"
        out.append(
            f'<div class="hm-card" title="{esc(it["name"])} — {esc(why)}">'
            f'<div class="hm-name">[{n}] {esc(it["name"])}</div>'
            f'<div class="hm-meta">{esc(it["product_type"])} · {esc(it["colour"])} · {esc(it["index_group"])}</div>'
            f'<div class="hm-price">{esc(price)}</div>'
            f'<div class="hm-why">Why: {esc(why)}</div>'
            f'<div class="hm-id">#{esc(it["article_id"])}</div></div>')
    st.html(CARD_CSS + '<div class="hm-row">' + "".join(out) + "</div>"
            '<div class="hm-note">Scroll sideways to see all. Prices are approximate, estimated from the data; '
            "the currency is assumed to be euros.</div>")


def show_message(m: dict) -> None:
    show(m["text"])
    show_cards(m.get("cards") or [])


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        show_message(m)

if text := st.chat_input("What are you looking for? e.g. recommend me some tops"):
    st.session_state.messages.append({"role": "user", "text": text})
    with st.chat_message("user"):
        show(text)
    with st.chat_message("assistant"):
        with st.spinner("Looking…"):
            try:
                r = st.session_state.agent.turn(text)
                cards = r["cards"]
                # render() appends a text list of the cards after the reply; the cards replace it here
                body = r["reply"].split("\n\n[1] ")[0] if cards else r["reply"]
                m = {"role": "assistant", "text": body, "cards": cards}
            except Exception as e:          # one failed turn should not take down the demo
                m = {"role": "assistant", "text": f"Sorry, something went wrong this turn: {type(e).__name__}: {e}"}
        show_message(m)
    st.session_state.messages.append(m)
