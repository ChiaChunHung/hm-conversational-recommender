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

RED = "#CC071E"          # the red of the H&M logo
LOGO = dataset.DATA_DIR / "brand" / "H&M-Logo.svg"


@st.cache_data(show_spinner=False)
def logo_html() -> str:
    """The H&M logo as an <img>, or the letters in red when the file is missing.

    The logo is H&M's trademark, so it is not in the repo: it lives next to the data in data/brand/
    (downloaded from Wikimedia Commons). Without it the page shows a text version and works the same.
    """
    try:
        svg = LOGO.read_bytes()
    except OSError:
        return f'<span class="hm-logo-text">H&amp;M</span>'
    return f'<img class="hm-logo" alt="H&amp;M" src="data:image/svg+xml;base64,{base64.b64encode(svg).decode()}">'


# Page-wide style: hm.com's red, white and uppercase navigation, mixed with the editorial template of the team
# slides (serif product names, thin rules). Colours and fonts are also set in .streamlit/config.toml. Google
# Fonts is only a fallback for computers without Bodoni / Inter; without internet the page uses system fonts.
PAGE_CSS = f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Bodoni+Moda:opsz,wght@6..96,400;6..96,500&family=Inter:wght@400;500;600;800&display=swap');
:root{{--hm-red:{RED};--hm-ink:#141414;--hm-muted:#6B6B6B;--hm-line:#E3E0DA;--hm-paper:#F4F2EE;
  --hm-serif:'Bodoni 72','Bodoni Moda',Didot,Georgia,serif;
  --hm-heavy:'Helvetica Neue',Inter,Arial,sans-serif}}
.block-container,[data-testid="stBottomBlockContainer"]{{max-width:1180px}}
.block-container{{padding-top:3.4rem}}
.hm-promo{{display:flex;justify-content:space-between;align-items:center;gap:12px;color:var(--hm-red);
  font-size:.78rem;letter-spacing:.04em;text-transform:uppercase;padding:.2rem 0 .7rem;border-bottom:1px solid var(--hm-line)}}
.hm-promo b{{font-weight:600}}
.hm-promo .sq{{display:inline-block;width:8px;height:8px;background:var(--hm-red);margin-right:8px}}
.hm-logo{{height:38px;display:block}}
.hm-logo-text{{color:var(--hm-red);font:italic 800 2rem/1 var(--hm-heavy)}}
[class*="st-key-nav"] button{{border:0!important;background:transparent!important;color:#555!important;padding:.3rem .2rem;
  font-size:.86rem;font-weight:500;letter-spacing:.04em;text-transform:uppercase;min-height:0}}
[class*="st-key-nav"] button *{{white-space:nowrap!important;overflow:visible!important;text-overflow:clip!important}}
[class*="st-key-nav"] button:hover{{color:var(--hm-ink)!important;text-decoration:underline;text-underline-offset:6px}}
.hm-rule-full{{border:0;border-top:1px solid var(--hm-line);margin:.2rem 0 1rem}}
.hm-hero{{display:grid;grid-template-columns:1.15fr 1fr;background:#0E0E0E;height:340px;overflow:hidden}}
.hm-hero-text{{padding:32px 40px;display:flex;flex-direction:column;justify-content:flex-end;gap:14px}}
.hm-hero h1{{color:var(--hm-red);font:800 3.3rem/.95 var(--hm-heavy);letter-spacing:-.02em;text-transform:uppercase;margin:0;padding:0}}
.hm-hero p{{color:#F4F2EE;font:400 1.3rem/1.35 var(--hm-serif);margin:0}}
.hm-hero small{{color:#A8A8A8;font-size:.72rem;letter-spacing:.14em;text-transform:uppercase}}
.hm-hero-pics{{display:grid;grid-template-columns:repeat(3,1fr);gap:2px;background:#0E0E0E}}
.hm-hero-pics img{{width:100%;height:340px;object-fit:cover;display:block}}
.hm-hint{{font-family:var(--hm-serif);font-size:1.25rem;color:var(--hm-muted);margin:1.4rem 0 .4rem}}
[data-testid="stChatMessage"]{{background:transparent;padding:.4rem 0}}
[data-testid="stChatInput"] textarea{{font-size:.95rem}}
.stButton button{{border:1px solid var(--hm-ink);background:transparent;color:var(--hm-ink);font-size:.72rem;
  font-weight:600;letter-spacing:.14em;text-transform:uppercase;padding:.55rem 1rem}}
.stButton button:hover{{background:var(--hm-ink);color:#fff;border-color:var(--hm-ink)}}
.stButton button:disabled{{opacity:.35}}
[class*="st-key-ex"] button{{text-transform:none;letter-spacing:0;font-size:.9rem;font-weight:500;min-height:3.4rem;line-height:1.3}}
[class*="st-key-ex"] button *{{white-space:normal!important;overflow:visible!important;text-overflow:clip!important}}
.hm-foot{{font-size:.66rem;color:#8A8A8A;letter-spacing:.03em;margin-top:2rem;border-top:1px solid var(--hm-line);padding-top:.6rem}}
</style>"""
st.html(PAGE_CSS)


def queue(text: str) -> None:
    """A navigation or example button was clicked: send its sentence as if the customer had typed it."""
    st.session_state.queued = text


who = "Signed in as a returning member" if member else "Browsing as a guest"
st.html(f'<div class="hm-promo"><span><b>AI shopping assistant</b> · class demo on the H&amp;M Kaggle dataset</span>'
        f'<span><span class="sq"></span>{esc(who)}</span></div>')

# Like hm.com's top bar: logo, departments, and on the right "New chat". A department sends a plain request,
# so it goes through the same assistant as typed text (no separate filter logic here).
NAV = [("Women", "Recommend me some women's clothes"), ("Men", "Recommend me some men's clothes"),
       ("Kids", "Recommend me some kids' clothes"), ("Divided", "Recommend me something from Divided"),
       ("Sport", "Recommend me some sportswear")]
logo, *navs, end = st.columns([1.2] + [0.95] * len(NAV) + [2.2], vertical_alignment="center")
logo.html(logo_html())
for i, (col, (label, ask)) in enumerate(zip(navs, NAV)):
    col.button(label, on_click=queue, args=(ask,), key=f"nav{i}", help=f"Sends: \u201c{ask}\u201d")
_, new_btn = end.columns([1, 1.2])
new_btn.button("New chat", on_click=new_conversation, use_container_width=True,
               disabled=not st.session_state.messages, help="Start over: clears the chat and all criteria")
st.html('<hr class="hm-rule-full">')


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
.hm-no{color:#CC071E;font-size:.7rem;font-weight:600;letter-spacing:.16em}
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


AVATAR = {"user": ":material/person:", "assistant": ":material/checkroom:"}   # line icons in the theme colours

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar=AVATAR[m["role"]]):
        show_message(m)

text = st.chat_input("What are you looking for? e.g. recommend me some tops") or st.session_state.pop("queued", None)

HERO_ITEMS = ["0547625003", "0685278004", "0750052001"]   # three floral dresses from the catalog, for the banner

if not st.session_state.messages and not text:
    pics = "".join(f'<img src="{src}" alt="">' for src in map(thumbnail, HERO_ITEMS) if src)
    st.html('<div class="hm-hero"><div class="hm-hero-text"><small>Talk to the catalog</small>'
            "<h1>Tell us what you're looking for</h1>"
            "<p>Describe it in your own words. We pick from 105,542 real H&amp;M products.</p></div>"
            + (f'<div class="hm-hero-pics">{pics}</div>' if pics else "") + "</div>")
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

st.html('<div class="hm-foot">Student project for DSO585, not affiliated with or endorsed by H&amp;M. The H&amp;M logo is a '
        "trademark of H &amp; M Hennes &amp; Mauritz AB. Products and prices come from the 2018–2020 Kaggle dataset.</div>")
