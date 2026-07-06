"""
P-A Lap 1 — Step 2: eval-set refinement helper.
After scraping, this cleans dbt_eval_raw.jsonl -> dbt_eval.jsonl (verified set).

Two modes:
    python refine_eval.py --stats                 # inspect the raw pull
    python refine_eval.py --interactive           # walk items, keep/drop/trim
    python refine_eval.py --finalize              # emit verified-only -> dbt_eval.jsonl

The interactive pass is where you learn dbt: you read each Q+accepted answer,
decide if it's a checkable factual pair (keep) or opinion/"it depends" (drop),
and trim gold_answer_span to the minimal correct answer.
"""
import json, argparse, sys, os

RAW = "dbt_eval_raw.jsonl"
OUT = "dbt_eval.jsonl"


def load(path):
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def save(items, path):
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


def stats(items):
    n = len(items)
    kept = sum(1 for i in items if i.get("keep", True))
    verified = sum(1 for i in items if i.get("verified"))
    span_lens = [len(i["gold_answer_span"]) for i in items]
    q_lens = [len(i["question"]) for i in items]
    print(f"total items         : {n}")
    print(f"  keep=true         : {kept}")
    print(f"  verified=true     : {verified}")
    print(f"  avg answer chars  : {sum(span_lens)//max(n,1)}")
    print(f"  avg question chars: {sum(q_lens)//max(n,1)}")
    print(f"  answer < 60 chars : {sum(1 for l in span_lens if l < 60)}  (likely too thin)")
    print(f"  answer > 1500     : {sum(1 for l in span_lens if l > 1500)}  (likely needs trimming)")


def interactive(items):
    """Minimal keep/drop/trim loop. Edits in place, saves back to RAW."""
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
            if new:
                it["gold_answer_span"] = new
            it["keep"] = True; it["verified"] = True
        elif c == "q":
            break
        # s = skip, leave unverified
    save(items, RAW)
    print(f"\nsaved progress -> {RAW}")


def finalize(items):
    good = [i for i in items if i.get("keep", True) and i.get("verified")]
    # strip working fields for the clean set
    clean = [{"id": i["id"], "question": i["question"],
              "gold_answer_span": i["gold_answer_span"],
              "source_url": i["source_url"]} for i in good]
    save(clean, OUT)
    print(f"{len(clean)} verified items -> {OUT}")
    if len(clean) < 40:
        print(f"WARNING: only {len(clean)} pairs. Aim for 40-50 for a stable precision number.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--raw", default=RAW)
    args = ap.parse_args()

    items = load(args.raw)
    if args.stats:
        stats(items)
    elif args.interactive:
        interactive(items)
    elif args.finalize:
        finalize(items)
    else:
        stats(items)
        print("\nuse --interactive to verify, --finalize to emit clean set")


if __name__ == "__main__":
    main()
