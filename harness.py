"""
P-A Lap 1 — Step 4: the eval harness (THE SPINE).
Scores retrieval quality of one index against the verified eval set.

precision@k = fraction of the k retrieved chunks whose text CONTAINS the gold span
recall@k    = 1 if the gold span appears in ANY of the k retrieved chunks, else 0
              (averaged over the eval set)

The "contains gold span" test is span-based on purpose: it stays valid across all
three chunking regimes, because chunk boundaries move but the answer text doesn't.

Usage:
    python harness.py --index index_fixed.pkl --k 5
    python harness.py --index index_section.pkl --k 5 --out results_section.json
"""
import json, argparse, pickle, re, sys
import numpy as np


def load_eval(path="dbt_eval.jsonl"):
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_index(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def embed_queries(texts, embed_model="all-MiniLM-L6-v2", rpm=12):
    """Must match whatever built the index -- caller passes index['embed_model'],
    not a hardcoded value, so a MiniLM index can never get scored against
    Gemini-embedded queries (or vice versa) by accident."""
    if embed_model == "gemini-embedding-001":
        import embed_gemini
        return embed_gemini.embed_texts(texts, task_type="RETRIEVAL_QUERY",
                                         rpm=rpm, checkpoint_path="embed_cache_api_queries.json")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model.encode(texts, convert_to_numpy=True)


def cosine_topk(qvec, matrix, k):
    # normalize -> dot = cosine
    q = qvec / (np.linalg.norm(qvec) + 1e-9)
    m = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9)
    sims = m @ q
    idx = np.argsort(-sims)[:k]
    return idx, sims[idx]


def normalize(s):
    # loose containment: collapse whitespace, lowercase, so span matching is robust
    return re.sub(r"\s+", " ", s.lower()).strip()


def span_in_chunk(gold_span, chunk_text):
    g = normalize(gold_span)
    c = normalize(chunk_text)
    if len(g) < 30:
        return g in c
    # for long gold answers, a chunk "contains" it if it holds a substantial slice
    # (first 120 normalized chars) — avoids requiring the whole answer in one chunk
    return g[:120] in c or (len(g) > 0 and _overlap_ratio(g, c) > 0.6)


def _overlap_ratio(g, c):
    gw = set(g.split())
    cw = set(c.split())
    if not gw:
        return 0.0
    return len(gw & cw) / len(gw)


def evaluate(index, eval_items, k, rpm=12):
    chunks, vectors = index["chunks"], index["vectors"]
    embed_model = index.get("embed_model", "all-MiniLM-L6-v2")  # old Lap-1 pkls lack this key
    qvecs = embed_queries([it["query"] for it in eval_items], embed_model, rpm)

    if qvecs.shape[1] != vectors.shape[1]:
        raise ValueError(
            f"dimension mismatch: index vectors are {vectors.shape[1]}-d "
            f"(embed_model={embed_model}) but queries came out {qvecs.shape[1]}-d. "
            f"Index and queries were embedded with different models -- rebuild "
            f"the index or check embed_model.")

    per_q, prec_sum, rec_sum = [], 0.0, 0.0
    for it, qv in zip(eval_items, qvecs):
        idx, sims = cosine_topk(qv, vectors, k)
        retrieved = [chunks[i] for i in idx]
        hits = [span_in_chunk(it["gold_answer_span"], c["text"]) for c in retrieved]
        p_at_k = sum(hits) / k
        r_at_k = 1.0 if any(hits) else 0.0
        prec_sum += p_at_k; rec_sum += r_at_k
        per_q.append({"id": it["id"], "p@k": round(p_at_k,3), "r@k": r_at_k,
                      "top_sim": round(float(sims[0]),3),
                      "miss": r_at_k == 0.0})

    n = len(eval_items)
    return {
        "regime": index["regime"], "k": k, "n": n,
        "precision@k": round(prec_sum/n, 4),
        "recall@k": round(rec_sum/n, 4),
        "misses": [q["id"] for q in per_q if q["miss"]],
        "per_question": per_q,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--eval", default="dbt_eval.jsonl")
    ap.add_argument("--out")
    ap.add_argument("--rpm", type=int, default=12, help="only used if index was built with --embed api")
    args = ap.parse_args()

    index = load_index(args.index)
    eval_items = load_eval(args.eval)
    res = evaluate(index, eval_items, args.k, rpm=args.rpm)

    print(f"\n=== {res['regime']}  k={res['k']}  n={res['n']}  "
          f"embed={index.get('embed_model','all-MiniLM-L6-v2')} ===")
    print(f"precision@{args.k}: {res['precision@k']}")
    print(f"recall@{args.k}   : {res['recall@k']}")
    print(f"misses ({len(res['misses'])}): {res['misses'][:15]}")

    out = args.out or f"results_{res['regime']}.json"
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"-> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
