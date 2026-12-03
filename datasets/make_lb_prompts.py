"""LongBench-E prompts for the long-context acceptance / AR-vs-spec runs (SM8650 GPU, FA off).

One sample per task category, all at a similar length so task and length effects do not mix:
single-doc QA (qasper), multi-doc QA (hotpotqa), summarization (gov_report), few-shot (triviaqa),
synthetic (passage_retrieval_en), code (lcc). Prompt = LongBench's official template
(config/dataset2prompt.json) filled with the sample's context/input. Picks, per task, the sample whose
Qwen3 token count is closest to TARGET within [LO, HI] (count excludes the ~20-token chat wrapper the
harness adds). Also writes the two ~3.5k-token samples in FIXED. Writes prompts/lb/<task>.txt and prompts/lb/manifest.tsv.

usage: python make_lb_prompts.py <longbench_dir>   (dir with data/*.jsonl, dataset2prompt.json, qwen3tok/)
"""
import json
import os
import sys

from tokenizers import Tokenizer

TASKS = ["qasper", "hotpotqa", "gov_report", "triviaqa", "passage_retrieval_en", "lcc"]
TARGET, LO, HI = 7000, 6000, 8500

# ~3.5k-token samples picked by line for the mid-context runs (written as <name>.txt next to the ~7k ones)
FIXED = [("qasper", 4, "qasper_3k"), ("gov_report", 24, "gov_report_3k")]

src = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "prompts", "lb")
os.makedirs(out, exist_ok=True)
tmpl = json.load(open(os.path.join(src, "dataset2prompt.json"), encoding="utf-8"))
maxlen = json.load(open(os.path.join(src, "dataset2maxlen.json"), encoding="utf-8"))
tok = Tokenizer.from_file(os.path.join(src, "qwen3tok", "tokenizer.json"))

rows = []
for t in TASKS:
    best = None
    with open(os.path.join(src, "data", f"{t}_e.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            s = json.loads(line)
            p = tmpl[t].format(**s)
            n = len(tok.encode(p).ids)
            if LO <= n <= HI and (best is None or abs(n - TARGET) < abs(best[1] - TARGET)):
                best = (i, n, p, s.get("_id", ""), s.get("length", -1))
    if best is None:
        print(f"{t}: no sample in [{LO},{HI}]")
        continue
    i, n, p, sid, words = best
    with open(os.path.join(out, f"{t}.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(p)
    rows.append((t, i, sid, words, n, maxlen[t]))
    print(f"{t:22s} line {i:4d}  words {words:6d}  tokens {n:5d}  max_gen {maxlen[t]}")

for t, line, name in FIXED:
    with open(os.path.join(src, "data", f"{t}_e.jsonl"), encoding="utf-8") as f:
        s = json.loads(f.readlines()[line])
    p = tmpl[t].format(**s)
    n = len(tok.encode(p).ids)
    with open(os.path.join(out, f"{name}.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(p)
    rows.append((name, line, s.get("_id", ""), s.get("length", -1), n, maxlen[t]))
    print(f"{name:22s} line {line:4d}  tokens {n:5d}  max_gen {maxlen[t]}")

with open(os.path.join(out, "manifest.tsv"), "w", encoding="utf-8", newline="\n") as f:
    f.write("task\tline\t_id\tlength_words\tqwen3_tokens\tlongbench_max_gen\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
