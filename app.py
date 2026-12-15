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

import base64
import io
import sys
from html import escape as esc

import streamlit as st
from PIL import Image

import agent as A
import dataset

st.set_page_config(page_title="H&M Shopping Assistant", page_icon="🛍️", layout="wide")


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


@st.cache_resource(show_spinner="Loading the search models…")
def warm_search() -> None:
    """Load the description and photo search models once at start-up (about 8 s on an M4 Pro),
    so the first question does not wait for them. Without the search vectors the assistant falls
    back on its own (see agent.run_semantic), so nothing is required here."""
    try:
        import semantic
    except ModuleNotFoundError:
        return
    semantic.warm()


warm_search()


def new_conversation() -> None:
    """A fresh agent forgets the criteria and lists; the chat history is cleared too."""
    st.session_state.agent = A.Agent(member, client)
    st.session_state.messages = []


if "agent" not in st.session_state:
    new_conversation()

# Page-wide style: editorial look (see .streamlit/config.toml for colours and fonts). Google Fonts is only a
# nicer fallback for computers without Bodoni / Inter; without internet the page uses the system fonts.
PAGE_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Bodoni+Moda:opsz,wght@6..96,400;6..96,500&family=Inter:wght@400;500;600&display=swap');
:root{--hm-red:#C8102E;--hm-ink:#141414;--hm-muted:#6B6B6B;--hm-line:#D9D5CE;--hm-paper:#F4F2EE;--hm-stone:#EAE7E1;
  --hm-serif:'Bodoni 72','Bodoni Moda',Didot,Georgia,serif}
.block-container,[data-testid="stBottomBlockContainer"]{max-width:1100px}
.block-container{padding-top:4.2rem}
.hm-eyebrow{color:var(--hm-red);font-size:.72rem;font-weight:600;letter-spacing:.18em;text-transform:uppercase}
.hm-title{font-family:var(--hm-serif);font-weight:400;font-size:3.1rem;line-height:1.05;margin:.35rem 0 .9rem;color:var(--hm-ink)}
.hm-rule{border:0;border-top:1px solid var(--hm-ink);margin:0 0 .6rem;width:min(420px,100%)}
.hm-sub{font-size:.7rem;font-weight:600;letter-spacing:.16em;text-transform:uppercase;color:var(--hm-ink);margin-bottom:1.6rem}
.hm-sub span{color:var(--hm-muted);font-weight:500}
.hm-hint{font-family:var(--hm-serif);font-size:1.25rem;color:var(--hm-muted);margin:1.6rem 0 .4rem}
[data-testid="stChatMessage"]{background:transparent;padding:.4rem 0}
[data-testid="stChatInput"] textarea{font-size:.95rem}
.stButton button{border:1px solid var(--hm-ink);background:transparent;color:var(--hm-ink);font-size:.72rem;
  font-weight:600;letter-spacing:.14em;text-transform:uppercase;padding:.55rem 1rem}
.stButton button:hover{background:var(--hm-ink);color:var(--hm-paper);border-color:var(--hm-ink)}
.stButton button:disabled{opacity:.35}
[class*="st-key-ex"] button{text-transform:none;letter-spacing:0;font-size:.9rem;font-weight:500;
  min-height:3.4rem;line-height:1.3}
[class*="st-key-ex"] button *{white-space:normal!important;overflow:visible!important;text-overflow:clip!important}
</style>"""
st.html(PAGE_CSS)

title, button = st.columns([5, 1], vertical_alignment="bottom")
who = "Returning member · personalised picks" if member else "Guest · picks from what is selling now"
title.html(f'<div class="hm-eyebrow">H&amp;M · Shopping Assistant</div>'
           f'<div class="hm-title">What are you looking for?</div><hr class="hm-rule">'
           f'<div class="hm-sub">Describe it in your own words <span>— {esc(who)}</span></div>')
button.button("New chat", on_click=new_conversation, use_container_width=True,
              disabled=not st.session_state.messages, help="Start over: clears the chat and all criteria")


def show(text: str) -> None:
    """Keep line breaks; show * and _ literally, not as markdown."""
    st.markdown(text.replace("*", "\\*").replace("_", "\\_").replace("\n", "  \n"))


THUMB_W = 300   # thumbnail width in px; the card shows it about 190 px wide, so it stays sharp on retina screens


@st.cache_data(show_spinner=False, max_entries=5000)
def thumbnail(article_id: str) -> str | None:
    """The product photo as a small JPEG data: URI, or None when there is no photo.

    Photos are optional (see dataset.IMAGES_DIR). The originals are about 1166 x 1750 px and
    150-250 KB; the 300 px copy is about 12 KB, so a 12-card reply stays small. Cached, so a
    product shown again in a later turn is not re-read from disk.
    """
    path = dataset.image_path(article_id)
    if path is None:
        return None
    try:
        with Image.open(path) as im:
            im.draft("RGB", (THUMB_W, THUMB_W * 2))     # JPEG: decode at reduced size, about 3x faster
            im = im.convert("RGB")
            im.thumbnail((THUMB_W, THUMB_W * 2))        # keeps the aspect ratio
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80, optimize=True)
    except OSError:                                     # unreadable file: treat it as missing
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


BAND = {"low": "Affordable", "mid": "Mid-range", "high": "Premium"}

# One row of same-size cards that scrolls sideways. Long names and reasons are cut with "…"
# so every card keeps the same width and height. The photo box has a fixed size: H&M photos are
# portrait (about 2:3); the box is 2:3 too, so the photo fills it whole (object-fit: contain); a product without a photo gets a
# box of the same size saying "No photo" instead of a broken-image icon.
CARD_CSS = """<style>
.hm-row{display:flex;gap:14px;overflow-x:auto;padding:6px 2px 14px;scroll-snap-type:x mandatory}
.hm-card{flex:0 0 220px;height:566px;box-sizing:border-box;background:#fff;border:1px solid #D9D5CE;
  display:flex;flex-direction:column;scroll-snap-align:start;overflow:hidden}
.hm-img{flex:0 0 327px;width:100%;height:327px;background:#fff;border-bottom:1px solid #EAE7E1}
img.hm-img{display:block;object-fit:contain}
.hm-noimg{display:flex;align-items:center;justify-content:center;font-size:.7rem;letter-spacing:.14em;
  text-transform:uppercase;color:#6B6B6B}
.hm-body{padding:12px 14px 14px;display:flex;flex-direction:column;gap:5px;flex:1;min-height:0}
.hm-no{color:#C8102E;font-size:.7rem;font-weight:600;letter-spacing:.16em}
.hm-name{font-family:'Bodoni 72','Bodoni Moda',Didot,Georgia,serif;font-size:1.15rem;line-height:1.2;color:#141414;
  display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;min-height:2.4em}
.hm-meta{font-size:.64rem;font-weight:600;letter-spacing:.12em;text-transform:uppercase;color:#6B6B6B;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.hm-price{font-size:.9rem;font-weight:600;color:#141414}
.hm-price span{font-size:.64rem;font-weight:600;letter-spacing:.12em;text-transform:uppercase;color:#6B6B6B;margin-left:6px}
.hm-why{flex:1;font-size:.78rem;line-height:1.35;color:#3A3A3A;border-top:1px solid #EAE7E1;padding-top:6px;
  display:-webkit-box;-webkit-line-clamp:4;-webkit-box-orient:vertical;overflow:hidden}
.hm-id{font-size:.62rem;letter-spacing:.08em;color:#9A9A9A}
.hm-note{font-size:.68rem;letter-spacing:.04em;color:#6B6B6B}
</style>"""


def show_cards(cards: list[dict]) -> None:
    """All cards in one sideways-scrolling row. Numbers match the [n] in the reply."""
    if not cards:
        return
    out = []
    for n, it in enumerate(cards, 1):
        p = it.get("approx_price")
        band = BAND.get(it.get("price_band") or "", "")
        price = f"~€{p:.2f}<span>{esc(band)}</span>" if p else "Price unknown"
        why = it.get("reason") or "—"
        src = thumbnail(it["article_id"])
        img = (f'<img class="hm-img" src="{src}" alt="{esc(it["name"])}">' if src
               else '<div class="hm-img hm-noimg">No photo</div>')
        out.append(
            f'<div class="hm-card" title="{esc(it["name"])} — {esc(why)}">{img}<div class="hm-body">'
            f'<div class="hm-no">[{n}]</div>'
            f'<div class="hm-name">{esc(it["name"])}</div>'
            f'<div class="hm-meta">{esc(it["product_type"])} · {esc(it["colour"])} · {esc(it["index_group"])}</div>'
            f'<div class="hm-price">{price}</div>'
            f'<div class="hm-why">{esc(why)}</div>'
            f'<div class="hm-id">#{esc(it["article_id"])}</div></div></div>')
    st.html(CARD_CSS + '<div class="hm-row">' + "".join(out) + "</div>"
            '<div class="hm-note">Scroll sideways to see all. Prices are approximate, estimated from the data; '
            "the currency is assumed to be euros.</div>")


def show_message(m: dict) -> None:
    show(m["text"])
    show_cards(m.get("cards") or [])


EXAMPLES = ["Find me a floral summer dress for women for a beach holiday",
            "A warm winter coat, not black",
            "Recommend me some tops"]


def queue(text: str) -> None:
    """An example button was clicked: send its text as if the customer had typed it."""
    st.session_state.queued = text


AVATAR = {"user": ":material/person:", "assistant": ":material/checkroom:"}   # line icons in the theme colours

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar=AVATAR[m["role"]]):
        show_message(m)

text = st.chat_input("What are you looking for? e.g. recommend me some tops") or st.session_state.pop("queued", None)

if not st.session_state.messages and not text:
    st.html('<div class="hm-hint">Not sure where to start? Try one of these.</div>')
    for i, (col, ex) in enumerate(zip(st.columns(len(EXAMPLES)), EXAMPLES)):
        col.button(ex, on_click=queue, args=(ex,), use_container_width=True, key=f"ex{i}")

if text:
    st.session_state.messages.append({"role": "user", "text": text})
    with st.chat_message("user", avatar=AVATAR["user"]):
        show(text)
    with st.chat_message("assistant", avatar=AVATAR["assistant"]):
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
    st.rerun()                              # redraw the header so "New chat" is enabled after the first message
