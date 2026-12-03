"""Evaluation prompt sets, 30 per dataset, in the DFlash benchmark formats (dflash/dflash/benchmark.py) (2026-10-27).

Selection (all three): indices of the split shuffled with random.seed(42), first 30. MT-Bench: first turn only (decode speed).
Output per dataset <name> in eval30/<name>/: <name>_<i>.txt (i = 1..30, the user message), <name>.jsonl
(id, dataset_idx, prompt [, ground_truth]), list_board.txt (board paths for LLAMA_PROMPTS).
Every file is checked: no control characters, expected prefix/suffix.
"""
import json
import os
import random
from datasets import load_dataset

N = 30
BOARD_ROOT = os.environ.get("COLA_DIR", "/data/local/tmp/cola") + "/prompts/eval30"   # device-side COLA_PROMPTS/eval30
here = os.path.dirname(os.path.abspath(__file__))

SETS = {
    "gsm8k": dict(load=("openai/gsm8k", "main"), split="test",
                  fmt=lambda x: x["question"] + "\nPlease reason step by step, and put your final answer within \\boxed{}.",
                  gt=lambda x: x["answer"].split("####")[-1].strip(),
                  check=lambda p: p.endswith("put your final answer within \\boxed{}.")),
    "humaneval": dict(load=("openai/openai_humaneval",), split="test",
                      fmt=lambda x: "Write a solution to the following problem and make sure that it passes the tests:\n```python\n"
                                    + x["prompt"] + "\n```",
                      gt=lambda x: x["task_id"],
                      check=lambda p: p.startswith("Write a solution to the following problem") and p.endswith("\n```")),
    "mtbench": dict(load=("HuggingFaceH4/mt_bench_prompts",), split="train",
                    fmt=lambda x: x["prompt"][0],
                    gt=lambda x: x.get("category", ""),
                    check=lambda p: len(p) > 0),
}


def bad_chars(s):
    return sorted({hex(ord(c)) for c in s if ord(c) < 0x20 and c not in "\n\r\t"})


for name, cfg in SETS.items():
    ds = load_dataset(*cfg["load"], split=cfg["split"])
    idx = list(range(len(ds)))
    random.seed(42)
    random.shuffle(idx)
    sel = idx[:N]
    out = os.path.join(here, "prompts", "eval30", name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{name}.jsonl"), "w", encoding="utf-8") as fj, \
         open(os.path.join(out, "list_board.txt"), "w", newline="\n") as fl:
        for k, i in enumerate(sel, 1):
            row = ds[i]
            p = cfg["fmt"](row)
            assert not bad_chars(p), (name, k, bad_chars(p))
            assert cfg["check"](p), (name, k, p[-60:])
            fj.write(json.dumps({"id": k, "dataset_idx": i, "ground_truth": cfg["gt"](row), "prompt": p}, ensure_ascii=False) + "\n")
            with open(os.path.join(out, f"{name}_{k}.txt"), "w", encoding="utf-8", newline="\n") as f:
                f.write(p)
            fl.write(f"{BOARD_ROOT}/{name}/{name}_{k}.txt\n")
    # re-read the written files and check them again (bytes on disk, not the in-memory strings)
    for k in range(1, N + 1):
        b = open(os.path.join(out, f"{name}_{k}.txt"), "rb").read()
        assert not [c for c in b if c < 0x20 and c not in (9, 10, 13)], (name, k)
    print(f"{name}: {len(ds)} in split, wrote {N} prompts to {out}")
