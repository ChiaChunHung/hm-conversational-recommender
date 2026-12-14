"""
語意檢索：使用者用一句話描述想要的東西，從 10.5 萬件商品裡找出意思最接近的 k 件。
提案附錄 B 的 semantic_search。

======================================================================
 寫 W9 對話 LLM 提示詞之前，先讀這兩點
======================================================================

 1. **情境詞要由對話 LLM 先改寫，這個工具本身不改寫。**
    H&M 的商品描述只寫材質和剪裁，幾乎不寫場合：10.5 萬件裡出現 wedding 的只有 1 件、
    camping 0 件、office 0 件。「朋友婚禮要穿的」直接拿來查幾乎找不到對的商品。
    對話 LLM 呼叫這個工具前，要先改寫成商品描述會用的英文字，例如
        「朋友婚禮要穿的」→ "elegant midi dress in chiffon or satin, flowy"
    改寫規則：寫商品描述會出現的材質、剪裁、風格，不寫場合本身。提示詞在 W9 定稿；
    改寫有沒有用，eval_semantic.py 量過（text 模式：原句相關率 60.8%，改寫後 90.0%；
    預設的 hybrid：原句 65.4%，改寫後 90.0%，見 DEFAULT_MODE）。

 2. **價格走條件表格，不要寫進查詢句。** 商品文字裡沒有價格，寫了也比對不到。
    「30 歐元以內」填 price_max=30、「平價」填 price_band="low"，規則見 filters.py。

======================================================================

**這份程式和組員版 catalog.py 的關係**

骨架沿用組員的設計：事先把每件商品轉成向量、查詢時只轉使用者的話；每個顏色一組向量，
查詢時同款只留最像的顏色；商品文字不放名稱、缺描述就留空；用 DuckDB 跟每件商品都比一次。
前三項的理由寫在 semantic_search() 與 item_texts() 的說明裡；最後一項是因為 10.5 萬件
逐件比一次只要約 0.2 秒，不需要另架向量資料庫（提案原訂的 ChromaDB 因此沒有用）。

改動的地方：
  - 硬性條件改用 filters.py 的固定表格，所有工具共用（理由見 filters.py 開頭）
  - 修好「中途換模型會拿錯向量」：每個模型各自載入、各自快取（見 _search_con()）
  - 模型的查詢前綴與商品前綴跟著模型走，之後比較 bge-base、e5-base 不用改程式（見 MODELS）
  - 「只留還在賣的」改成 filters.sellable_condition() 的保留位置，目前不啟用（理由見該函式）

**怎麼跑**

    pip install -r requirements.txt           含 sentence-transformers（會裝 PyTorch，下載量較大）
    python main.py build                      先要有 Parquet
    python semantic.py build                  建向量（M4 Pro 幾分鐘）
    python semantic.py search "elegant midi dress in chiffon" --where '{"colour_exclude": "Black"}'

或在 Python 裡：

    import semantic
    semantic.semantic_search("elegant midi dress in chiffon",
                             constraints={"product_type": "Dress", "colour_exclude": ["Black"]})

向量放在 repo 外面的 data/semantic/<模型>.parquet，跟其他資料一樣不進版控，刪掉可以重建。
模型本身由 sentence-transformers 下載到 ~/.cache/huggingface。

**看照片的檢索（mode="image" / "hybrid"，選用）**

    python semantic.py build-images           把每張商品照片轉成向量（要有 data/images/，M4 Pro 約 5 分鐘）
    python semantic.py search "floral summer dress" --mode hybrid

商品描述只寫材質和剪裁，「極簡」「復古」「碎花感」這類風格常常沒寫，卻看得出來。
所以另外用 CLIP（FashionCLIP，見 IMAGE_MODEL）把照片轉成向量；CLIP 把文字和圖片放在同一個
空間，查詢句用它的文字那一半轉，就能直接跟照片比。照片向量放在 data/semantic/<模型>__images.parquet。
對話助理預設用 "hybrid"（理由見 DEFAULT_MODE）；照片沒下載、沒建照片向量的組員不用做什麼，
會自動退回 "text"，印一行說明。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import duckdb

import dataset
import filters

# 能用的模型，以及各自要求的前綴。
#
# 前綴是模型訓練時的規矩：bge 學的是「一句短問題」配「一段長文章」，問題前面要加一句
# 說明告訴它「這是要拿去找東西的問題」，文章不加。e5 則是兩邊都要加，各加各的。
# 前綴加錯，相似度會整體偏掉。換模型時前綴一定要跟著換，所以綁在一起寫。
#
# 第一個是預設。另外三個是之後比較模型的候選名單。
MODELS = {
    "BAAI/bge-small-en-v1.5": {
        "query": "Represent this sentence for searching relevant passages: ", "doc": ""},
    "BAAI/bge-base-en-v1.5": {
        "query": "Represent this sentence for searching relevant passages: ", "doc": ""},
    "BAAI/bge-large-en-v1.5": {
        "query": "Represent this sentence for searching relevant passages: ", "doc": ""},
    "intfloat/e5-base-v2": {"query": "query: ", "doc": "passage: "},
}
DEFAULT_MODEL = next(iter(MODELS))

VEC_DIR = dataset.DATA_DIR / "semantic"

# 看照片的模型。FashionCLIP 是拿服飾商品照片和商品說明再訓練過的 CLIP。
# 用 transformers 載入（裝 sentence-transformers 時就一起裝了，不用另外裝套件）。
IMAGE_MODELS = ("patrickjohncyh/fashion-clip",)
IMAGE_MODEL = IMAGE_MODELS[0]

# 檢索方式，見 semantic_search()。
MODES = ("text", "image", "hybrid")
RRF_K = 60

# 沒指定 mode 時用哪一種（對話助理就是這樣呼叫）。2026-12-14 用 eval_semantic.py 驗收，
# 20 個情境 × 前 12 件，相關率：
#              原句     改寫後
#   text      60.8%    90.0%
#   image     62.5%    82.9%
#   hybrid    65.4%    90.0%
# 對話助理送出的一定是改寫後的查詢：hybrid 跟 text 一樣，原句 hybrid 較高，所以預設 hybrid。
# 這台電腦沒有照片或照片向量時自動退回 text，見 _default_mode()。
DEFAULT_MODE = "hybrid"


def _vec_path(model: str):
    """一個模型一個檔，換模型不會蓋掉舊的，可以並排比較。照片向量的檔名多一段 __images。"""
    if model in IMAGE_MODELS:
        return VEC_DIR / (model.replace("/", "__") + "__images.parquet")
    return VEC_DIR / (model.replace("/", "__") + ".parquet")


def _check_model(model: str) -> dict:
    if model not in MODELS:
        raise ValueError(f"沒有登記 {model!r} 的前綴。能用的模型：{list(MODELS)}")
    return MODELS[model]


_encoders: dict = {}


def _load_lightgbm_first() -> None:
    """在 PyTorch 之前先載入 LightGBM，避免同一個程式裡兩者並用時當掉。

    PyTorch 和 LightGBM 各自帶一份 OpenMP（讓多顆 CPU 核心分工的 C 函式庫：
    torch/lib/libomp.dylib 與 brew 裝的 libomp）。macOS 上實測：先載入 PyTorch，
    之後 LightGBM 讀模型時會 segmentation fault；先載入 LightGBM 就正常。
    對話 agent 會在同一個程式裡，依對話任意先後呼叫 semantic_search 與 recommend，
    所以在 PyTorch 載入前把順序固定下來。

    只是 import，不做別的。沒裝 LightGBM、或缺 libomp 載入失敗就略過：那代表這個
    程式本來就用不了 recommend，不會撞到。升級 torch 或 lightgbm 後要重測：

        python -c "import semantic, recommend; semantic.semantic_search('dress', k=1);
                   recommend.recommend('x'); print('ok')"
    """
    try:
        import lightgbm  # noqa: F401
    except (ImportError, OSError):
        pass


def _encoder(model: str):
    """模型一個行程只載入一次：載入要幾秒，轉一句話只要幾毫秒。"""
    if model not in _encoders:
        _load_lightgbm_first()
        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                f"語意檢索需要 sentence-transformers（缺少 {e.name}）。"
                "請執行：pip install sentence-transformers") from e
        _encoders[model] = SentenceTransformer(model)
    return _encoders[model]


def _clip(image_model: str = IMAGE_MODEL):
    """CLIP 模型一個行程只載入一次，回傳 (模型, 前處理器, 裝置)。Mac 有 GPU（MPS）就用，否則用 CPU。"""
    if image_model not in IMAGE_MODELS:
        raise ValueError(f"沒有登記 {image_model!r}。能用的照片模型：{list(IMAGE_MODELS)}")
    if image_model not in _encoders:
        _load_lightgbm_first()
        import torch
        from transformers import CLIPModel, CLIPProcessor

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        m = CLIPModel.from_pretrained(image_model).eval().to(device)
        _encoders[image_model] = (m, CLIPProcessor.from_pretrained(image_model), device)
    return _encoders[image_model]


def _unit(x) -> "np.ndarray":
    """取出 CLIP 的輸出向量並正規化成長度 1（內積 = cosine）。

    transformers 5 的 get_*_features 回傳物件，向量在 pooler_output；舊版直接回傳向量。
    """
    import torch

    x = getattr(x, "pooler_output", x)
    return torch.nn.functional.normalize(x, dim=-1).float().cpu().numpy()


def _clip_text(query_text: str, image_model: str = IMAGE_MODEL) -> "np.ndarray":
    """查詢句用 CLIP 的文字那一半轉成向量，才能跟照片向量比。CLIP 一句最多 77 個 token，超過截掉。"""
    import torch

    m, proc, device = _clip(image_model)
    t = proc(text=[query_text], return_tensors="pt", padding=True, truncation=True, max_length=77)
    with torch.no_grad():
        return _unit(m.get_text_features(**{k: v.to(device) for k, v in t.items()}))[0]


def item_texts(con: duckdb.DuckDBPyConnection) -> "pd.DataFrame":
    """每件商品的「自我介紹」，也就是要轉成向量的那段文字。

    順序是「類型、色系、圖樣 → 分區、品牌線 → 文字描述」，最能區分商品的放最前面。

    **不放商品名稱。** H&M 的名稱常跟商品無關：一套睡衣叫「CAMP …」，搜露營會撈到它。
    使用者用名稱找商品，交給 search_catalog 的關鍵字比對。

    **描述讀原始的 art，不讀 art_c。** art_c 把缺描述的 416 件補成「名稱、類型、色系」，
    等於把名稱塞回來。這裡缺描述就留空（concat_ws 會跳過 NULL），靠類型和顏色一樣找得到。
    這 416 件所屬的款式，其他顏色也都沒有描述，沒得借。
    """
    return con.execute("""
        SELECT a.article_id,
               concat_ws('. ',
                   concat_ws(', ', a.product_type_name, a.colour_group_name,
                                   a.graphical_appearance_name),
                   concat_ws(', ', a.section_name, a.index_group_name),
                   raw.detail_desc) AS text
        FROM art_c a
        JOIN art raw USING (article_id)
        ORDER BY a.article_id
    """).df()


def build_index(model: str = DEFAULT_MODEL, rebuild: bool = False) -> None:
    """把每件商品轉成向量，存成 (article_id, v) 的 Parquet。已存在就跳過，除非 rebuild。

    只存編號和向量。名稱、顏色這些查詢時再從 art_c 拿，只有一份，不會兩份對不上。
    """
    prefix = _check_model(model)["doc"]
    path = _vec_path(model)
    if path.exists() and not rebuild:
        print(f"  跳過：{path.name} 已存在（{path.stat().st_size / 1e6:.0f} MB）")
        return

    con = dataset.connect()
    df = item_texts(con)
    print(f"建向量：{len(df):,} 件商品，模型 {model}")

    t0 = time.perf_counter()
    # 一字不差的自我介紹只轉一次：10.5 萬件商品只有約 9.5 萬段不同的文字。
    # 向量正規化成長度 1，兩個向量的內積就直接等於 cosine 相似度。
    uniq = df["text"].drop_duplicates().tolist()
    pos = {t: i for i, t in enumerate(uniq)}
    vec = _encoder(model).encode([prefix + t for t in uniq], batch_size=256,
                                 normalize_embeddings=True, show_progress_bar=True)
    df["v"] = list(vec[df["text"].map(pos).to_numpy()].astype("float32"))
    print(f"  轉換花了 {time.perf_counter() - t0:.0f} 秒")

    VEC_DIR.mkdir(parents=True, exist_ok=True)
    con.register("vec_df", df[["article_id", "v"]])
    con.execute(f"COPY vec_df TO '{path}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    con.unregister("vec_df")
    print(f"  寫入 {path}（{path.stat().st_size / 1e6:.0f} MB）")


def _load_photos(items: list[tuple[str, "Path"]], proc) -> tuple[list[str], object, list[str]]:
    """讀一批照片並做成 CLIP 的輸入。回傳 (讀成功的編號, 像素張量, 讀不了的編號)。

    draft() 讓 JPEG 解碼時就縮小（原圖 1166×1750，CLIP 只要 224），快好幾倍。
    """
    from PIL import Image

    ids, ims, bad = [], [], []
    for aid, p in items:
        try:
            with Image.open(p) as im:
                im.draft("RGB", (224, 224))
                ims.append(im.convert("RGB"))
            ids.append(aid)
        except (OSError, ValueError):
            bad.append(aid)
    px = proc(images=ims, return_tensors="pt")["pixel_values"] if ims else None
    return ids, px, bad


def build_image_index(image_model: str = IMAGE_MODEL, rebuild: bool = False,
                      batch: int = 256, part_size: int = 4096) -> None:
    """把每張商品照片轉成向量，存成 (article_id, v) 的 Parquet。已存在就跳過，除非 rebuild。

    沒有 data/images/ 就印一句說明後結束，不算失敗（照片是選用的）。
    十萬張要跑一陣子，所以每做完 part_size 張就先存一個分段檔到 <檔名>.parts/；
    中途停掉再跑一次，做過的會跳過。全部做完才合成一個檔，並刪掉分段檔。
    一件商品一張照片；沒照片或讀不了的商品沒有向量，hybrid 時只靠文字那一邊找到。
    """
    if not dataset.IMAGES_DIR.is_dir():
        print(f"  跳過：沒有照片資料夾 {dataset.IMAGES_DIR}（選用，見 README）")
        return
    path = _vec_path(image_model)
    if path.exists() and not rebuild:
        if _vec_readable(path):
            print(f"  跳過：{path.name} 已存在（{path.stat().st_size / 1e6:.0f} MB）")
            return
        print(f"  {path.name} 讀不了（可能只複製了一半），重建")
        path.unlink()
    parts = path.with_name(path.stem + ".parts")
    if rebuild:
        shutil.rmtree(parts, ignore_errors=True)
    parts.mkdir(parents=True, exist_ok=True)

    con = dataset.connect()
    ids = [r[0] for r in con.execute("SELECT article_id FROM art ORDER BY article_id").fetchall()]
    have = [(a, p) for a in ids if (p := dataset.image_path(a)) is not None]
    old = sorted(parts.glob("part-*.parquet"))
    done = {r[0] for r in con.execute(
        f"SELECT article_id FROM read_parquet('{parts}/part-*.parquet')").fetchall()} if old else set()
    todo = [x for x in have if x[0] not in done]
    print(f"建照片向量：{len(ids):,} 件商品，{len(have):,} 件有照片，已做 {len(done):,}，"
          f"這次要做 {len(todo):,}，模型 {image_model}", flush=True)

    import numpy as np
    import pandas as pd
    import torch

    m, proc, device = _clip(image_model)
    print(f"  裝置：{device}", flush=True)
    t0 = time.perf_counter()
    n_part, n_done, n_bad = len(old), 0, []
    buf_ids, buf_vec = [], []

    def flush() -> None:
        nonlocal n_part
        if not buf_ids:
            return
        df = pd.DataFrame({"article_id": buf_ids, "v": list(np.concatenate(buf_vec))})
        tmp = parts / f"part-{n_part:05d}.tmp"
        con.register("part_df", df)
        con.execute(f"COPY part_df TO '{tmp}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        con.unregister("part_df")
        tmp.rename(parts / f"part-{n_part:05d}.parquet")   # 寫完才改名，停在一半不會留下壞檔
        n_part += 1
        buf_ids.clear()
        buf_vec.clear()

    # 讀圖、縮圖在背景執行緒做，GPU 算向量的同時準備下幾批
    with ThreadPoolExecutor(max_workers=6) as ex, torch.no_grad():
        futs: deque = deque()
        starts = iter(range(0, len(todo), batch))
        for _ in range(6):
            if (i := next(starts, None)) is not None:
                futs.append(ex.submit(_load_photos, todo[i:i + batch], proc))
        while futs:
            got, px, bad = futs.popleft().result()
            if (i := next(starts, None)) is not None:
                futs.append(ex.submit(_load_photos, todo[i:i + batch], proc))
            n_bad += bad
            if px is not None:
                buf_vec.append(_unit(m.get_image_features(pixel_values=px.to(device))).astype("float32"))
                buf_ids.extend(got)
            n_done += len(got) + len(bad)
            if len(buf_ids) >= part_size:
                flush()
                sec = time.perf_counter() - t0
                print(f"  {n_done:,}/{len(todo):,}  {n_done / sec:.0f} 張/秒", flush=True)
        flush()
    print(f"  轉換花了 {time.perf_counter() - t0:.0f} 秒")
    if n_bad:
        print(f"  {len(n_bad)} 張讀不了，沒有向量（例如 {n_bad[0]}）；要重試請加 --rebuild")

    # 先寫到 .tmp 再改名：合併到一半被中斷，也不會留下一個看起來「已經建好」的壞檔
    tmp = path.with_name(path.name + ".tmp")
    con.execute(f"COPY (SELECT article_id, v FROM read_parquet('{parts}/part-*.parquet') "
                f"ORDER BY article_id) TO '{tmp}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    tmp.rename(path)
    shutil.rmtree(parts)
    n = con.execute(f"SELECT count(*) FROM read_parquet('{path}')").fetchone()[0]
    print(f"  寫入 {path}（{n:,} 件，{path.stat().st_size / 1e6:.0f} MB）")


_cons: dict[str, tuple[duckdb.DuckDBPyConnection, int]] = {}


def _search_con(model: str) -> tuple[duckdb.DuckDBPyConnection, int]:
    """回傳 (載好這個模型向量的連線, 向量維度)。每個模型各自一條連線、各自快取。

    組員版只有一條全域連線，載入第一個模型的向量後就一直用那份；中途換模型時，
    查詢句用新模型轉、卻拿去跟舊模型的向量比，結果是錯的而且不會報錯。
    商品和查詢一定要用同一個模型轉才能比，所以這裡以模型名稱為鍵分開存。
    """
    if model not in _cons:
        con = dataset.connect()
        dim = _load_vec(con, "vec", model)
        filters.ensure_price_table(con)
        _cons[model] = (con, dim)
    return _cons[model]


def _load_vec(con: duckdb.DuckDBPyConnection, table: str, model: str) -> int:
    """把一個模型的向量檔讀進連線裡的 table，回傳向量維度。"""
    path = _vec_path(model)
    if not path.exists():
        cmd = "build-images" if model in IMAGE_MODELS else "build"
        raise FileNotFoundError(
            f"{path} 不存在。先執行：\n    python semantic.py {cmd} --model {model}")
    dim = con.execute(f"SELECT len(v) FROM read_parquet('{path}') LIMIT 1").fetchone()[0]
    # Parquet 沒有固定長度陣列，讀回來是不定長清單；轉回 FLOAT[dim]，
    # array_inner_product 才吃得下
    con.execute(f"CREATE TABLE {table} AS SELECT article_id, v::FLOAT[{dim}] AS v "
                f"FROM read_parquet('{path}')")
    return dim


_img_dims: dict[tuple[str, str], int] = {}


def _image_vec(model: str, image_model: str) -> int:
    """hybrid 用：把照片向量放進文字模型那條連線的 ivec 表，兩邊才能在同一句 SQL 裡比。回傳維度。"""
    if (model, image_model) not in _img_dims:
        con, _ = _search_con(model)
        _img_dims[(model, image_model)] = _load_vec(con, "ivec", image_model)
    return _img_dims[(model, image_model)]


def _vec_readable(path) -> bool:
    """向量檔真的讀得動才算數。只看檔案在不在不夠：複製一半或寫一半的 Parquet 也「存在」。"""
    try:
        duckdb.sql(f"SELECT count(*) FROM read_parquet('{path}')").fetchone()
        return True
    except duckdb.Error:
        return False


_mode_ready: dict[str, str] = {}


def _default_mode(image_model: str = IMAGE_MODEL) -> str:
    """mode 沒指定時實際用哪一種：DEFAULT_MODE，但這台電腦用不了照片時退回 "text"。

    照片資料夾、照片向量要另外下載和建（見 README），CLIP 模型第一次用要下載，
    缺任何一樣都退回 text，印一行說明（每個程式只印一次），不讓對話因此中斷。
    明確指定 mode="image"/"hybrid" 時不退回，缺東西就照常報錯，驗收才不會默默量成 text。
    """
    if DEFAULT_MODE == "text":
        return "text"
    if image_model not in _mode_ready:
        why = None
        if not dataset.IMAGES_DIR.is_dir():
            why = f"沒有照片資料夾 {dataset.IMAGES_DIR}"
        elif not _vec_path(image_model).exists():
            why = f"沒有照片向量 {_vec_path(image_model)}（python semantic.py build-images）"
        elif not _vec_readable(_vec_path(image_model)):
            why = f"照片向量讀不了 {_vec_path(image_model)}（重跑 python semantic.py build-images）"
        else:
            try:
                _clip(image_model)
            except (OSError, ImportError, RuntimeError) as e:
                why = f"載入不了 {image_model}（{type(e).__name__}）"
        if why:
            print(f"語意檢索改用 text 模式：{why}", file=sys.stderr, flush=True)
        _mode_ready[image_model] = "text" if why else DEFAULT_MODE
    return _mode_ready[image_model]


def warm(model: str = DEFAULT_MODEL, image_model: str = IMAGE_MODEL) -> str:
    """先把預設模式要用的模型和向量載好，回傳會用的模式。網頁版啟動時呼叫，
    第一個問題就不用等載入。向量沒建時不報錯：對話時語意檢索自己會改走備援。"""
    mode = _default_mode(image_model)
    try:
        semantic_search("dress", k=1, model=model, mode=mode, image_model=image_model)
    except (FileNotFoundError, ModuleNotFoundError, OSError, duckdb.Error):
        pass
    return mode


def semantic_search(query_text: str, constraints: dict | None = None, k: int = 12,
                    one_per_product: bool = True, model: str = DEFAULT_MODEL,
                    mode: str | None = None, image_model: str = IMAGE_MODEL) -> list[dict]:
    """找出意思最接近 query_text 的 k 件商品。

    query_text   **要是改寫過的英文**，見檔案開頭第 1 點
    constraints  硬性條件，格式見 filters.py。先篩掉不符合的，剩下的才比相似度
    one_per_product
                 同款只留最像的那個顏色，預設開。不開的話前 12 名可能是同一件洋裝的
                 12 種顏色。使用者指定的顏色在 constraints 先篩，不受影響
    mode         "text"   跟商品文字比（原本的做法）
                 "image"  跟商品照片比（CLIP）。沒照片的商品不會出現
                 "hybrid" 兩邊各排一次名，再用 RRF 合成一個排名
                 None     用 DEFAULT_MODE（目前是 hybrid）；用不了照片時退回 text

    為什麼要看照片：商品描述只寫材質和剪裁，「極簡」「復古」「碎花感」這類風格常常沒寫，
    但照片看得出來。文字和照片各有擅長，所以 hybrid 兩邊都用。

    RRF（Reciprocal Rank Fusion）：每件商品的分數 = 1/(60 + 文字排名) + 1/(60 + 照片排名)，
    只看名次、不看分數，所以兩種相似度的尺度不同也能合；兩邊都排前面的會勝出。
    兩邊都排完整個候選（硬性條件篩完後的全部商品），沒照片的商品只拿到文字那一項。
    三種方式的硬性條件與「同款只留一個顏色」規則都一樣；hybrid 留 RRF 分數最高的那個顏色。

    回傳每件商品一個 dict：查詢工具的共用欄位（編號、名稱、類型、大類、顏色、品牌線、
    約略價格、價格帶，見 query_tools.py 開頭）加上相似度。
    多帶名稱、類型和價格，LLM 寫回覆時可以直接引用，不用再查一次。
    similarity 是排序用的分數：text、image 是 cosine 相似度；hybrid 是 RRF 分數
    （約 0.01–0.03，跟 cosine 不能比）。score_type 註明是哪一種（"cosine" 或 "rrf"），
    呼叫端拿分數給人或 LLM 看之前要先看這欄。

    條件太嚴時回傳會少於 k 件，甚至是空的。呼叫端要自己看長度；
    要不要放寬條件或追問使用者，是對話 LLM 的決定，不在這裡處理。
    """
    if mode is None:
        mode = _default_mode(image_model)
    if mode not in MODES:
        raise ValueError(f"mode 只能是 {list(MODES)}，收到 {mode!r}")
    if mode == "hybrid":
        return _hybrid_search(query_text, constraints, k, one_per_product, model, image_model)
    if mode == "text":
        prefix = _check_model(model)["query"]
        con, dim = _search_con(model)
        q = _encoder(model).encode([prefix + query_text], normalize_embeddings=True)[0]
    else:
        con, dim = _search_con(image_model)
        q = _clip_text(query_text, image_model)

    conds, params = filters.to_sql(constraints, alias="a", con=con)

    # 相似度一樣時用編號排，同樣的查詢每次結果都一樣
    rows = con.execute(f"""
        SELECT a.article_id, a.prod_name, a.product_type_name, a.product_group_name,
               a.perceived_colour_master_name, a.index_group_name, p.price, p.price_band,
               array_inner_product(e.v, ?::FLOAT[{dim}]) AS similarity
        FROM vec e JOIN art_c a USING (article_id)
        LEFT JOIN art_price p USING (article_id)
        {"WHERE " + " AND ".join(conds) if conds else ""}
        {"QUALIFY row_number() OVER (PARTITION BY a.product_code "
         "ORDER BY similarity DESC, a.article_id) = 1" if one_per_product else ""}
        ORDER BY similarity DESC, a.article_id
        LIMIT {int(k)}
    """, [q.tolist()] + params).fetchall()
    return _rows_out(rows, 4, "cosine")


def _rows_out(rows: list, digits: int, score_type: str) -> list[dict]:
    # 欄位名稱與 query_tools.search_catalog、get_item_details 相同
    cols = ["article_id", "name", "product_type", "product_group", "colour",
            "index_group", "approx_price", "price_band", "similarity"]
    out = [dict(zip(cols, r)) for r in rows]
    for r in out:
        r["similarity"] = round(r["similarity"], digits)
        r["score_type"] = score_type
    return out


def _hybrid_search(query_text: str, constraints: dict | None, k: int, one_per_product: bool,
                   model: str, image_model: str) -> list[dict]:
    """mode="hybrid"：文字、照片各排一次名，用 RRF 合併。做法見 semantic_search() 的說明。"""
    prefix = _check_model(model)["query"]
    con, dim = _search_con(model)
    idim = _image_vec(model, image_model)
    qt = _encoder(model).encode([prefix + query_text], normalize_embeddings=True)[0]
    qi = _clip_text(query_text, image_model)

    conds, params = filters.to_sql(constraints, alias="a", con=con)

    # 名次相同時用編號排，同樣的查詢每次結果都一樣
    rows = con.execute(f"""
        WITH c AS (
            SELECT a.article_id, a.product_code, a.prod_name, a.product_type_name,
                   a.product_group_name, a.perceived_colour_master_name, a.index_group_name,
                   p.price, p.price_band
            FROM art_c a LEFT JOIN art_price p USING (article_id)
            {"WHERE " + " AND ".join(conds) if conds else ""}),
        t AS (SELECT c.article_id, row_number() OVER (
                  ORDER BY array_inner_product(e.v, ?::FLOAT[{dim}]) DESC, c.article_id) AS r
              FROM vec e JOIN c USING (article_id)),
        i AS (SELECT c.article_id, row_number() OVER (
                  ORDER BY array_inner_product(e.v, ?::FLOAT[{idim}]) DESC, c.article_id) AS r
              FROM ivec e JOIN c USING (article_id)),
        f AS (SELECT article_id,
                     coalesce(1.0 / ({RRF_K} + t.r), 0) + coalesce(1.0 / ({RRF_K} + i.r), 0) AS score
              FROM t FULL JOIN i USING (article_id))
        SELECT c.article_id, c.prod_name, c.product_type_name, c.product_group_name,
               c.perceived_colour_master_name, c.index_group_name, c.price, c.price_band,
               f.score AS similarity
        FROM f JOIN c USING (article_id)
        {"QUALIFY row_number() OVER (PARTITION BY c.product_code "
         "ORDER BY similarity DESC, c.article_id) = 1" if one_per_product else ""}
        ORDER BY similarity DESC, c.article_id
        LIMIT {int(k)}
    """, params + [qt.tolist(), qi.tolist()]).fetchall()
    return _rows_out(rows, 6, "rrf")


def main() -> None:
    p = argparse.ArgumentParser(description="語意檢索：建向量或試查詢")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="把商品轉成向量")
    b.add_argument("--model", default=DEFAULT_MODEL, choices=list(MODELS))
    b.add_argument("--rebuild", action="store_true", help="已存在也重建")

    s = sub.add_parser("search", help="試一句查詢")
    s.add_argument("query")
    s.add_argument("--where", default=None, help='條件表格的 JSON，例如 \'{"colour_exclude": "Black"}\'')
    s.add_argument("-k", type=int, default=12)
    s.add_argument("--model", default=DEFAULT_MODEL, choices=list(MODELS))
    s.add_argument("--mode", default=None, choices=list(MODES),
                   help=f"text 比商品文字、image 比照片、hybrid 兩者合併；不填用預設 {DEFAULT_MODE}"
                        "（用不了照片時退回 text）")

    bi = sub.add_parser("build-images", help="把商品照片轉成向量（選用，要有 data/images/）")
    bi.add_argument("--model", default=IMAGE_MODEL, choices=list(IMAGE_MODELS))
    bi.add_argument("--rebuild", action="store_true", help="已存在也重建")

    a = p.parse_args()
    if a.cmd == "build":
        build_index(a.model, a.rebuild)
    elif a.cmd == "build-images":
        build_image_index(a.model, a.rebuild)
    else:
        rows = semantic_search(a.query, json.loads(a.where) if a.where else None, a.k,
                               model=a.model, mode=a.mode)
        for i, r in enumerate(rows, 1):
            price = f"約 €{r['approx_price']:.2f}" if r["approx_price"] is not None else "價格未知"
            sim = f"{r['similarity']:.4f}" if r["score_type"] == "rrf" else f"{r['similarity']:.3f}"
            print(f"{i:>2}. {sim}  {r['article_id']}  {r['product_type']:<14} "
                  f"{r['colour']:<10} {r['index_group']:<14} {price:>10} "
                  f"{r['price_band'] or '—':<4}  {r['name']}")


if __name__ == "__main__":
    main()
