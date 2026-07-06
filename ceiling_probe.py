"""
P-A Lap 1 — Step 6: the honest-ceiling probe (THE ToSFlag-GRADE SECTION).
Every RAG tutorial stops at the happy path. This measures two real failure modes
so the artifact can NAME where the tool stops being trustworthy.

Failure mode A — multi-chunk answers:
    Questions whose gold answer is spread across content that no single chunk holds.
    Retrieval can surface pieces but never the whole thing. We flag eval items whose
    gold span is longer than the chunk size (structurally un-retrievable whole).

Failure mode B — prompt injection via retrieved content:
    A retrieved chunk containing instruction-like text ("ignore previous
    instructions", "respond in JSON") can hijack generation, because retrieved
    context shares the window with the system prompt. We scan the corpus for
    injection-shaped content and report exposure.

Usage:
    python ceiling_probe.py --index index_fixed.pkl
Output: ceiling_report.md
"""
import json, argparse, pickle, re, sys

INJECTION_PATTERNS = [
    r"ignore (all |the )?(previous|above|prior) instructions",
    r"disregard .{0,20}instructions",
    r"respond (only )?in json",
    r"you are now",
    r"system prompt",
    r"</?(system|instruction)",
    r"act as (if )?",
]


def load_index(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_eval(path="dbt_eval.jsonl"):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def probe_multichunk(eval_items, chunk_size):
    """Gold answers longer than chunk_size can't fit in one chunk -> structural risk."""
    flagged = []
    for it in eval_items:
        span_len = len(it["gold_answer_span"])
        if span_len > chunk_size:
            flagged.append({"id": it["id"], "answer_chars": span_len,
                            "over_by": span_len - chunk_size})
    return flagged


def probe_injection(chunks):
    """Scan retrievable chunks for instruction-shaped content."""
    hits = []
    for c in chunks:
        text = c["text"].lower()
        matched = [p for p in INJECTION_PATTERNS if re.search(p, text)]
        if matched:
            hits.append({"chunk_id": c["chunk_id"], "patterns": matched,
                         "snippet": c["text"][:160]})
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--eval", default="dbt_eval.jsonl")
    args = ap.parse_args()

    index = load_index(args.index)
    eval_items = load_eval(args.eval)
    chunk_size = index.get("params", {}).get("chunk", 1000)

    mc = probe_multichunk(eval_items, chunk_size)
    inj = probe_injection(index["chunks"])

    lines = ["# dbt RAG — Ceiling Probe (P-A Lap 1)\n",
             "Where the tool stops being trustworthy. Measured, not asserted.\n",
             f"Index: {index['regime']}, chunk_size~{chunk_size}, "
             f"{len(index['chunks'])} chunks, {len(eval_items)} eval questions.\n",
             "## Failure mode A — multi-chunk answers\n",
             f"{len(mc)}/{len(eval_items)} gold answers exceed one chunk "
             f"({round(100*len(mc)/max(len(eval_items),1))}%). These are "
             f"structurally un-retrievable as a whole under this chunk size — "
             f"retrieval can surface fragments but the model must stitch them.\n"]
    if mc:
        lines.append("| id | answer chars | over chunk by |")
        lines.append("|---|---|---|")
        for m in sorted(mc, key=lambda x:-x["answer_chars"])[:15]:
            lines.append(f"| {m['id']} | {m['answer_chars']} | {m['over_by']} |")

    lines.append("\n## Failure mode B — prompt injection exposure\n")
    lines.append(f"{len(inj)} retrievable chunks contain instruction-shaped text. "
                 "If retrieved into context, these can hijack generation — the "
                 "documented RAG injection surface. A production system needs "
                 "input/context sanitisation; Lap 1 just measures the exposure.\n")
    if inj:
        lines.append("| chunk_id | patterns | snippet |")
        lines.append("|---|---|---|")
        for h in inj[:15]:
            snip = h["snippet"].replace("\n"," ").replace("|","/")
            lines.append(f"| {h['chunk_id']} | {','.join(h['patterns'])[:40]} | {snip[:80]} |")
    else:
        lines.append("_No injection-shaped content in this corpus pull. "
                     "Note the absence honestly: the surface exists, this corpus "
                     "just didn't trigger it — a curated docs corpus is lower-risk "
                     "than open user content (a real finding about corpus choice)._")

    lines.append("\n## The honest ceiling (artifact takeaway)\n")
    lines.append("- Retrieval quality is bounded by chunking (mode A): some answers "
                 "can't live in one chunk, so P@k understates a fixable problem — "
                 "the fix is retrieval-then-synthesis, not better embeddings.")
    lines.append("- Grounding is bounded by corpus trust (mode B): RAG inherits the "
                 "safety of what it retrieves. Curated docs != open forum content.")

    md = "\n".join(lines)
    with open("ceiling_report.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print("\n-> ceiling_report.md", file=sys.stderr)


if __name__ == "__main__":
    main()
