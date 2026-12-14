"""
H&M 對話式推薦系統 — 專案入口。

這個檔案只做一件事：看你下了哪個指令，然後呼叫對應模組。
所有實際工作都在模組裡，方便 notebook 與其他模組直接 import 重用。

    python main.py setup              從原始 CSV 一路建到可以對話（做過的步驟會跳過）
    python main.py check              跑所有不需要 API 金鑰的自動檢查
    python main.py chat [--customer demo]   在終端機跟購物助理對話（需要 .env 的金鑰）
    streamlit run app.py [-- --member]      網頁版對話（需要 .env 的金鑰）

    python main.py build              需要時轉檔 CSV → Parquet（setup 的第一步）
    python main.py build --rebuild    強制重新轉檔

第一次拿到專案的人只要三步：裝套件（README「環境需求」）→ setup → chat。
資料探索統計在 eda.ipynb。

為什麼用 DuckDB 而不是 SQLite：我們做的全是「掃過三千萬筆算統計」，那是欄式儲存
的強項，而 SQLite 是列式、為「抓出或更新某一筆」設計。完整理由與實測見 README，
以及 vault 的《為什麼用 DuckDB + Parquet 而不是 SQLite》—— 這裡不重複。
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

import dataset
import prepare

HERE = Path(__file__).resolve().parent

USAGE = """用法：
    python main.py setup                    從原始 CSV 一路建到可以對話
    python main.py check                    跑所有不需要 API 金鑰的自動檢查
    python main.py chat [--customer demo]   跟購物助理對話（需要 .env 的 ANTHROPIC_API_KEY）
    streamlit run app.py [-- --member]      網頁版對話（不是 main.py 的指令，直接在終端機打）
    python main.py build [--rebuild]        只把 CSV 轉成 Parquet

資料探索統計請開 eda.ipynb。
"""


def _run(args: list[str]) -> int:
    """用同一個 Python、在 repo 資料夾裡跑一個指令，回傳結束代碼（0 = 成功）。

    每一步各開一個程式，而不是在這裡 import 進來跑：
      - 做完就把記憶體還給系統。候選池那一步很吃記憶體，接著訓練模型不會疊上去。
      - 印出來的就是你自己也能打的指令，哪一步失敗可以單獨重跑。
    """
    print("  $ python " + shlex.join(args), flush=True)
    return subprocess.run([sys.executable, *args], cwd=HERE).returncode


def cmd_build(argv: list[str]) -> None:
    """build 指令：請 prepare 把 data/ 的三份 CSV 轉成 Parquet。

    轉出來的檔案放在 data/parquet/，之後所有查詢都讀那裡。
    帶 --rebuild 就強制重轉，不帶的話已存在的檔案會被跳過。
    """
    prepare.build_parquet(rebuild="--rebuild" in argv)


def setup_steps() -> list[tuple[str, list[Path], list[str]]]:
    """setup 在轉檔之後的步驟：(名稱, 做完會出現的檔案, 要跑的指令)，照依賴順序排。

    檔案路徑一律跟各模組拿，不在這裡另寫一份 —— 模組改了存檔位置，這裡自動跟著變。
    """
    import recommend
    import semantic

    return [
        ("候選池（訓練週 09-09，排序模型的訓練資料）",
         [dataset.CAND_DIR / f"cand_{dataset.VAL_START}.parquet"],
         ["-c", "import dataset, recall; "
                "recall.build(dataset.connect(), dataset.VAL_START, dataset.VAL_END, save=True)"]),
        ("排序模型",
         [recommend.MODEL_PATH, recommend.META_PATH],
         ["recommend.py", "train"]),
        ("推薦用的表（「今天」= 2020-09-23，對話時用這份）",
         [recommend._db_path(recommend.AS_OF), recommend._als_path(recommend.AS_OF)],
         ["recommend.py", "build"]),
        ("一致性檢查用的表（09-09，check 指令用）",
         [recommend._db_path(recommend.TRAIN_WEEK), recommend._als_path(recommend.TRAIN_WEEK)],
         ["recommend.py", "build", "--as-of", recommend.TRAIN_WEEK]),
        ("商品語意向量（語意搜尋、找相似商品用）",
         [semantic._vec_path(semantic.DEFAULT_MODEL)],
         ["semantic.py", "build"]),
        ("商品照片向量（選用：語意搜尋的 image／hybrid 模式用，要有 data/images/）",
         [semantic._vec_path(semantic.IMAGE_MODEL)],
         ["semantic.py", "build-images"]),
    ]


def cmd_setup(argv: list[str]) -> None:
    """setup 指令：從原始 CSV 一路建到可以對話。

    每一步先看它的檔案在不在，在就跳過，所以中途失敗修好之後再跑一次就好，不會從頭來。
    要重做某一步，刪掉它的檔案再跑。只看檔案在不在，不看新舊：改了 recommend.py 或
    filters.py 的價格規則之後，推薦用的表要自己重建（recommend() 遇到對不上的表會直接
    報錯提醒）。最久的是候選池和第一次建語意向量（要下載模型）。
    最後一步照片向量是選用的：沒有 data/images/ 就跳過，不算失敗。
    """
    steps = setup_steps()
    total = len(steps) + 1
    print(f"[1/{total}] CSV 轉 Parquet", flush=True)
    prepare.build_parquet()
    for i, (name, outputs, args) in enumerate(steps, start=2):
        print(f"\n[{i}/{total}] {name}", flush=True)
        if all(p.exists() for p in outputs):
            print("  跳過：已經建好")
            continue
        optional = args == ["semantic.py", "build-images"]
        if optional and not dataset.IMAGES_DIR.is_dir():
            # 照片要另外下載（約 29 GB），沒有的組員照樣能用，只是不能用看照片的檢索
            print(f"  跳過：沒有照片資料夾 {dataset.IMAGES_DIR}（選用，見 README）")
            continue
        if _run(args) != 0:
            if optional:
                # 選用步驟失敗（例如沒網路下載 FashionCLIP）：對話照樣能用，語意檢索自動改用 text
                print(f"  警告：「{name}」失敗，先略過。對話照樣能用，語意檢索會改用純文字。")
                continue
            sys.exit(f"\n「{name}」失敗。後面的步驟要用到它，先停在這裡。")
    print("\n全部建好了。接著：python main.py check 檢查，python main.py chat 開始對話。")


def cmd_check(argv: list[str]) -> None:
    """check 指令：依序跑所有不需要 API 金鑰的自動檢查，最後列總結。有一項沒過就以失敗結束。

    召回的檢查（recall_checks.py：資料洩漏、ALS 可重現性）每項都要重跑召回，比較久，
    沒有放進來；改了召回之後再單獨跑。需要 API 金鑰的對話評估在 agent.py（bdd、eval-routing）。
    """
    import recommend

    checks = [
        ("對話層：狀態、決策、引擎、事實檢核（不呼叫 LLM）", ["agent.py", "selftest"], []),
        ("事實檢核器", ["fact_checker_checks.py"], []),
        ("推薦：線上與離線結果一致、回應速度", ["recommend.py", "check"],
         [recommend._db_path(recommend.TRAIN_WEEK), recommend._db_path(recommend.AS_OF)]),
    ]
    results = []
    for name, args, needs in checks:
        print(f"\n── {name}", flush=True)
        if not all(p.exists() for p in needs):
            print("  略過：需要的資料還沒建，先跑 python main.py setup")
            results.append((name, "略過"))
            continue
        results.append((name, "通過" if _run(args) == 0 else "沒過"))

    print("\n── 總結")
    for name, r in results:
        print(f"  {'✓' if r == '通過' else '✗'} {r}  {name}")
    if any(r != "通過" for _, r in results):
        sys.exit(1)


def cmd_chat(argv: list[str]) -> None:
    """chat 指令：在終端機跟購物助理對話。參數原樣交給 agent.py chat。

        python main.py chat                     訪客（沒有購買紀錄）
        python main.py chat --customer demo     固定的一位會員，有購買紀錄、會個人化
        python main.py chat --customer 顧客ID   指定會員

    需要 repo 資料夾裡的 .env 有 ANTHROPIC_API_KEY（格式見 .env.example，.env 不會進版控）。
    語意向量沒建也能聊，只是語意搜尋會改用推薦引擎代替。
    """
    import recommend

    if not (recommend.MODEL_PATH.exists() and recommend._db_path(recommend.AS_OF).exists()):
        sys.exit("推薦用的資料還沒建好，先跑 python main.py setup。")
    sys.exit(_run(["agent.py", "chat", *argv]))


# 指令名字 → 要呼叫的函式。
#
# 右邊的 cmd_build 沒有括號，存的是「函式本身」而不是「執行結果」；
# 加了括號的話程式一啟動就會直接轉檔，而不是等你下指令。
#
# 之後新增模組就在這裡多一行，下面的 main() 完全不用改。
#
# **不是每個模組都該註冊。** evaluate.py 與 recall.py 刻意沒有指令 —— 它們是函式庫，
# 每次呼叫的參數都不一樣（測哪一週、掃哪個 top_n），包成單一指令反而綁手綁腳，
# 用 import 的方式從 notebook 或實驗腳本呼叫才合用。
# 會變成指令的是兩種：「跑一次就結束」的動作（build、setup、check），以及給人用的
# 入口（chat）。各模組自己的細部指令（例如 recommend.py demo）留在各模組，不搬過來。
COMMANDS = {
    "setup": cmd_setup,
    "check": cmd_check,
    "chat": cmd_chat,
    "build": cmd_build,
}


def main() -> None:
    """讀命令列的第一個字當指令，查表找到對應函式，把剩下的參數交給它。

    以 python main.py build --rebuild 為例：
        sys.argv            = ['main.py', 'build', '--rebuild']
        sys.argv[1]         = 'build'         → 查 COMMANDS 得到 cmd_build
        sys.argv[2:]        = ['--rebuild']   → 當參數傳進去

    指令打錯或沒給指令，就印出 USAGE 並以失敗狀態結束。
    """
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(USAGE)
    COMMANDS[sys.argv[1]](sys.argv[2:])


# 只有被直接執行（python main.py ...）時才跑 main()。
# 別人 import main 時不會觸發，免得光是 import 就意外開始轉檔。
if __name__ == "__main__":
    main()
