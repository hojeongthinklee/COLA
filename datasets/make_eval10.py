"""eval10 (2026-10-29): the first 10 prompts of each eval30 set (same seed-42 order), copied byte for byte, for the
Llama-3.1-8B memory-budget runs. On the 4B eval30 data the first 10 prompts gave the same ours/Lever and ours/resident
ratios as all 30 within 0.6 %. Writes prompts/eval10/<set>/<set>_<i>.txt (i = 1..10), <set>.jsonl (first 10 lines)
and list_board.txt (device paths), then checks every file against eval30.
Usage: python datasets/make_eval10.py   (after make_eval30.py)
"""
import os
import shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC, DST, N = os.path.join(ROOT, "prompts", "eval30"), os.path.join(ROOT, "prompts", "eval10"), 10
BOARD_ROOT = os.environ.get("COLA_DIR", "/data/local/tmp/cola") + "/prompts/eval10"   # device-side COLA_PROMPTS/eval10
for name in ("gsm8k", "humaneval", "mtbench"):
    s, d = os.path.join(SRC, name), os.path.join(DST, name)
    os.makedirs(d, exist_ok=True)
    for i in range(1, N + 1):
        shutil.copyfile(os.path.join(s, f"{name}_{i}.txt"), os.path.join(d, f"{name}_{i}.txt"))
    with open(os.path.join(s, f"{name}.jsonl"), "rb") as f:
        lines = f.read().split(b"\n")
    with open(os.path.join(d, f"{name}.jsonl"), "wb") as f:
        f.write(b"\n".join(lines[:N]) + b"\n")
    with open(os.path.join(d, "list_board.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(f"{BOARD_ROOT}/{name}/{name}_{i}.txt\n" for i in range(1, N + 1)))
    for i in range(1, N + 1):
        a = open(os.path.join(s, f"{name}_{i}.txt"), "rb").read()
        b = open(os.path.join(d, f"{name}_{i}.txt"), "rb").read()
        assert a == b, (name, i)
    ids = [int(l.split(b'"id": ')[1].split(b",")[0]) for l in open(os.path.join(d, f"{name}.jsonl"), "rb").read().split(b"\n") if l]
    assert ids == list(range(1, N + 1)), (name, ids)
    print(name, "ok", N, "prompts")
