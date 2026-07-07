"""
P-A Lap 1 — Step 5: chunking comparison (THE DIFFERENTIATOR).
Runs the whole matrix — 3 regimes x chosen k values — and emits the comparison
table that every RAG tutorial skips. This is the artifact's headline.

Assumes indexes already built:
    python build_index.py --regime fixed --chunk 1000 --overlap 200
    python build_index.py --regime section
    python build_index.py --regime semantic --chunk 1000

Then:
    python compare_chunking.py --k 3 5 10

Output: chunking_comparison.md (paste-ready table) + comparison.json (raw)
"""
import json, argparse, subprocess, sys, os

REGIMES = ["fixed", "section", "semantic"]


def run_one(regime, k, eval_path, rpm):
    from harness import load_index, load_eval, evaluate
    idx_path = f"index_{regime}.pkl"
    if not os.path.exists(idx_path):
        print(f"MISSING {idx_path} — build it first", file=sys.stderr)
        return None
    index = load_index(idx_path)
    eval_items = load_eval(eval_path)
    res = evaluate(index, eval_items, k, rpm=rpm)
    res["embed_model"] = index.get("embed_model", "all-MiniLM-L6-v2")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[3,5,10])
    ap.add_argument("--eval", default="dbt_eval.jsonl")
    ap.add_argument("--rpm", type=int, default=12, help="only used for indexes built with --embed api")
    args = ap.parse_args()

    matrix = {}   # regime -> k -> result
    for regime in REGIMES:
        matrix[regime] = {}
        for k in args.k:
            res = run_one(regime, k, args.eval, args.rpm)
            if res:
                matrix[regime][k] = res

    with open("comparison.json", "w", encoding="utf-8") as f:
        json.dump(matrix, f, indent=2)

    # ---- markdown table (paste-ready for notes) ----
    lines = ["# dbt RAG — Chunking Comparison (P-A Lap 1)\n"]
    n, embed_models = None, set()
    for regime in REGIMES:
        for k in args.k:
            r = matrix.get(regime, {}).get(k)
            if r:
                if n is None: n = r["n"]
                embed_models.add(r.get("embed_model", "all-MiniLM-L6-v2"))
    if len(embed_models) > 1:
        print(f"WARNING: mixed embed models across regimes: {embed_models} -- "
              f"comparison is not apples-to-apples. Rebuild all 3 indexes with "
              f"the same --embed flag.", file=sys.stderr)
    embed_label = ", ".join(sorted(embed_models)) if embed_models else "unknown"
    lines.append(f"Eval set: {n} verified dbt Discourse Q&A pairs. "
                 f"Embeddings: {embed_label}.\n")

    # ---- HEADLINE: recall@k (a.k.a. hit-rate@k). Precision is degenerate here
    # (~1 relevant doc per query => P@k capped at 1/k and ~= R@k/k), so it carries
    # no independent signal and is reported separately below, not as the headline.
    noise = round(100.0 / n, 1) if n else 0.0
    lines.append(f"Noise floor: 1 question = {noise} pts of recall. "
                 f"Treat gaps below this as ties.\n")
    lines.append("## Recall@k (headline: hit-rate — did the answer appear in top k)\n")
    header = "| regime | " + " | ".join(f"R@{k}" for k in args.k) + " |"
    sep = "|" + "---|"*(1 + len(args.k))
    lines += [header, sep]
    for regime in REGIMES:
        row = [regime]
        for k in args.k:
            r = matrix.get(regime,{}).get(k)
            row.append(str(r["recall@k"]) if r else "—")
        lines.append("| " + " | ".join(row) + " |")

    # ---- precision, explicitly flagged degenerate, with the proof from the data
    kmin = min(args.k)
    proof = ""
    for regime in REGIMES:
        r = matrix.get(regime,{}).get(kmin)
        if r:
            proof = (f" Check: {regime} P@{kmin}={r['precision@k']} ~= "
                     f"R@{kmin}/{kmin}={round(r['recall@k']/kmin,3)}.")
            break
    lines.append("\n## Precision@k (DEGENERATE — reference only, not a quality signal)\n")
    lines.append(f"~1 relevant doc per query, so P@k <= 1/k and collapses to hit/k."
                 f"{proof} Do not rank regimes on this column.\n")
    header = "| regime | " + " | ".join(f"P@{k}" for k in args.k) + " |"
    sep = "|" + "---|"*(1 + len(args.k))
    lines += [header, sep]
    for regime in REGIMES:
        row = [regime]
        for k in args.k:
            r = matrix.get(regime,{}).get(k)
            row.append(str(r["precision@k"]) if r else "—")
        lines.append("| " + " | ".join(row) + " |")

    # miss overlap: which questions miss across ALL regimes (the hard tail)
    lines.append("\n## Universal misses (missed under every regime at max k)\n")
    kmax = max(args.k)
    miss_sets = []
    for regime in REGIMES:
        r = matrix.get(regime,{}).get(kmax)
        if r:
            miss_sets.append(set(r["misses"]))
    if miss_sets:
        universal = set.intersection(*miss_sets) if miss_sets else set()
        lines.append(f"{len(universal)} questions miss under all regimes at k={kmax}: "
                     f"{sorted(universal)[:20]}")
        lines.append("\n-> These are the hard tail. Lap 2 error-analysis target: "
                     "read these questions, categorise WHY (multi-chunk answer, "
                     "vocabulary mismatch, answer-not-in-corpus).")

    md = "\n".join(lines)
    with open("chunking_comparison.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print("\n-> chunking_comparison.md, comparison.json", file=sys.stderr)


if __name__ == "__main__":
    main()
