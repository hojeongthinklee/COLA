"""LongBench (v1) prompts matched by length for the B* input-length check (2026-11-11): per task, the K samples whose Qwen3
token count (official template, config/dataset2prompt.json) is closest to TARGET. gov_report ~4k and qasper ~8k tokens.
Writes prompts/lb_v1/<task>_<target>_<k>.txt, list_<task>.txt (device paths) and manifest_v1.tsv.
usage: python make_lb_v1_prompts.py <LongBench-v1 dir with <task>.jsonl and config/> <Qwen3 tokenizer.json>
"""
import json
import os
import sys

from tokenizers import Tokenizer

SEL = [("gov_report", 4000, 4), ("qasper", 8000, 4)]
BOARD = os.environ.get("COLA_DIR", "/data/local/tmp/cola") + "/prompts/lb_v1"   # device-side COLA_PROMPTS/lb_v1

src, tokf = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "prompts", "lb_v1")
os.makedirs(out, exist_ok=True)
tmpl = json.load(open(os.path.join(src, "config", "dataset2prompt.json"), encoding="utf-8"))
tok = Tokenizer.from_file(tokf)
rows = []
for task, target, k in SEL:
    cand = []
    for i, line in enumerate(open(os.path.join(src, f"{task}.jsonl"), encoding="utf-8")):
        s = json.loads(line)
        p = tmpl[task].format(**s)
        cand.append((abs(len(tok.encode(p).ids) - target), len(tok.encode(p).ids), i, p, s.get("_id", ""), s.get("length", -1)))
    cand.sort()
    names = []
    for j, (_, n, i, p, sid, words) in enumerate(cand[:k], 1):
        name = f"{task}_{target // 1000}k_{j}.txt"
        with open(os.path.join(out, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(p)
        names.append(name)
        rows.append((name, task, i, sid, words, n))
        print(f"{name:22s} line {i:4d}  words {words:6d}  tokens {n:5d}")
    with open(os.path.join(out, f"list_{task}.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(f"{BOARD}/{x}\n" for x in names))
with open(os.path.join(out, "manifest_v1.tsv"), "w", encoding="utf-8", newline="\n") as f:
    f.write("file\ttask\tline\t_id\tlength_words\tqwen3_tokens\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
