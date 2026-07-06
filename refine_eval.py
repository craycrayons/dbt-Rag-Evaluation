"""
P-A Lap 1 — Step 2: eval-set refinement helper.  (patched)

Modes:
    python refine_eval.py --stats           # inspect the raw pull
    python refine_eval.py --auto            # conservative drop-only pre-pass, marks rest verified
    python refine_eval.py --interactive     # optional: read/trim the auto-kept set (dbt learning)
    python refine_eval.py --finalize        # emit verified-only -> dbt_eval.jsonl (with short query)

--auto is drop-conservative on purpose: it only drops items that are pure
acknowledgments ("thanks, solved") with no answer left after stripping the lead
clause, or explicit no-answer opinion. Everything else is marked keep+verified so
you can finalize immediately. It never auto-keeps junk over a substance bar it
can't actually judge — the danger direction is keeping garbage, not dropping it.
Run --interactive afterward if you want the dbt read; it's additive, not required.
"""
import json, argparse, sys, os, re

RAW = "dbt_eval_raw.jsonl"
OUT = "dbt_eval.jsonl"

def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]

def save(items, path):
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")

def get_title(it):
    return it["question"].split("\n")[0].strip()

# ---- auto triage ----------------------------------------------------------
_LEAD = re.compile(
    r'^\s*(thanks[^.!\n]*|thank you[^.!\n]*|solved[:\s][^.!\n]*|got it[^.!\n]*|'
    r'perfect[^.!\n]*|that worked[^.!\n]*)[.!\n]?', re.I)
_OPINION = re.compile(r'\b(it depends|no right answer|purely (a )?matter of|whatever you prefer)\b', re.I)

def _core(a):
    """Strip leading acknowledgment clauses; return the substantive remainder."""
    prev = None
    while prev != a:
        prev = a
        a = _LEAD.sub("", a, count=1).strip()
    return a

def auto(items):
    dropped, kept = [], 0
    for it in items:
        if it.get("verified"):   # respect prior manual decisions
            continue
        c = _core(it["gold_answer_span"])
        if len(c) < 60:
            it["keep"] = False; it["verified"] = True
            dropped.append((it["id"], "ack-only"))
        elif _OPINION.search(c) and len(c) < 200:
            it["keep"] = False; it["verified"] = True
            dropped.append((it["id"], "opinion/no-answer"))
        else:
            it["keep"] = True; it["verified"] = True
            kept += 1
    save(items, RAW)
    print(f"auto: kept {kept}, dropped {len(dropped)}")
    for i, why in dropped:
        print(f"  DROP {i:10} ({why})")
    print(f"\nsaved -> {RAW}. run --finalize next (or --interactive to read/trim first).")

def stats(items):
    n = len(items)
    kept = sum(1 for i in items if i.get("keep", True))
    verified = sum(1 for i in items if i.get("verified"))
    span_lens = [len(i["gold_answer_span"]) for i in items]
    title_lens = [len(get_title(i)) for i in items]
    print(f"total items         : {n}")
    print(f"  keep=true         : {kept}")
    print(f"  verified=true     : {verified}")
    print(f"  avg answer chars  : {sum(span_lens)//max(n,1)}")
    print(f"  avg TITLE chars   : {sum(title_lens)//max(n,1)}  (this becomes the query)")
    print(f"  answer < 60 chars : {sum(1 for l in span_lens if l < 60)}")
    print(f"  answer > 1500     : {sum(1 for l in span_lens if l > 1500)}  (mode-A / multi-chunk)")

def interactive(items):
    for idx, it in enumerate(items):
        if it.get("verified"):
            continue
        os.system("clear" if os.name == "posix" else "cls")
        print(f"--- item {idx+1}/{len(items)}  ({it['id']}) ---\n")
        print("Q:", it["question"][:600])
        print("\nACCEPTED ANSWER:\n", it["gold_answer_span"][:1200])
        print("\n" + "-"*50)
        print("[k]eep  [d]rop  [t]rim answer  [s]kip  [q]uit+save")
        c = input("> ").strip().lower()
        if c == "d":
            it["keep"] = False; it["verified"] = True
        elif c == "k":
            it["keep"] = True; it["verified"] = True
        elif c == "t":
            print("paste trimmed answer (single line), then Enter:")
            new = input("> ").strip()
            if new: it["gold_answer_span"] = new
            it["keep"] = True; it["verified"] = True
        elif c == "q":
            break
    save(items, RAW)
    print(f"\nsaved progress -> {RAW}")

def finalize(items):
    good = [i for i in items if i.get("keep", True) and i.get("verified")]
    clean = [{"id": i["id"],
              "query": get_title(i),            # <-- short query for retrieval
              "gold_answer_span": i["gold_answer_span"],
              "source_url": i["source_url"],
              "context": i["question"]}          # full post kept for reference only
             for i in good]
    save(clean, OUT)
    print(f"{len(clean)} verified items -> {OUT}")
    if len(clean) < 40:
        print(f"WARNING: only {len(clean)} pairs. Aim for 40-50.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--raw", default=RAW)
    args = ap.parse_args()
    items = load(args.raw)
    if args.auto: auto(items)
    elif args.stats: stats(items)
    elif args.interactive: interactive(items)
    elif args.finalize: finalize(items)
    else:
        stats(items); print("\nuse --auto then --finalize (or --interactive to read/trim).")

if __name__ == "__main__":
    main()
