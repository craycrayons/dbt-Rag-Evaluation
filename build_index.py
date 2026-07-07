"""
P-A Lap 1 — Step 3: chunk + embed + index.
Builds a searchable index from the scraped dbt corpus, under ONE chunking regime.
Run once per regime (fixed / section / semantic) — the harness (step 4) compares them.

Local embeddings first (sentence-transformers, free, CPU-ok). API swap noted at bottom.

Usage:
    python build_index.py --regime fixed      --chunk 1000 --overlap 200
    python build_index.py --regime section
    python build_index.py --regime semantic   --chunk 1000

Corpus source: reuses the scraped topics. We index the QUESTION+ANSWER bodies as
the corpus (Lap 1 shortcut — the accepted answers ARE the dbt knowledge). Lap 2
swaps in full dbt docs pages. Output: index_<regime>.pkl
"""
import json, argparse, pickle, re, sys, hashlib

# ---- corpus loading -------------------------------------------------------
def load_corpus(path="dbt_eval_raw.jsonl"):
    """Lap 1: corpus = the answer bodies from scraped topics (the real dbt knowledge).
    Each becomes a document with a source id."""
    docs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            it = json.loads(line)
            if not it.get("keep", True):
                continue
            docs.append({"doc_id": it["id"], "text": it["gold_answer_span"],
                         "source_url": it["source_url"]})
    return docs


# ---- chunking regimes -----------------------------------------------------
def chunk_fixed(text, size, overlap):
    chunks, i = [], 0
    while i < len(text):
        chunks.append(text[i:i+size])
        i += size - overlap
    return chunks

def chunk_section(text):
    # split on markdown-ish headers / double newlines (docs structure proxy)
    parts = re.split(r"\n#{1,6}\s|\n\n", text)
    return [p.strip() for p in parts if len(p.strip()) > 40]

def chunk_semantic(text, size):
    # sentence-group approximation: pack sentences up to ~size chars
    sents = re.split(r"(?<=[.!?])\s+", text)
    chunks, cur = [], ""
    for s in sents:
        if len(cur) + len(s) > size and cur:
            chunks.append(cur.strip()); cur = s
        else:
            cur += " " + s
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def make_chunks(docs, regime, size, overlap):
    out = []
    for d in docs:
        if regime == "fixed":
            pieces = chunk_fixed(d["text"], size, overlap)
        elif regime == "section":
            pieces = chunk_section(d["text"])
        elif regime == "semantic":
            pieces = chunk_semantic(d["text"], size)
        else:
            raise ValueError(regime)
        for j, p in enumerate(pieces):
            if len(p.strip()) < 20:
                continue
            out.append({"chunk_id": f"{d['doc_id']}::{j}", "text": p,
                        "doc_id": d["doc_id"], "source_url": d["source_url"]})
    return out


# ---- embedding ------------------------------------------------------------
def embed_local(texts):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")  # small, fast, CPU-fine
    return model.encode(texts, show_progress_bar=True, convert_to_numpy=True)


def embed_api(texts, regime, rpm):
    """P-A Lap 2: Gemini API embeddings. Same (chunks, vectors) interface as
    embed_local, so the harness and downstream scripts don't change."""
    import embed_gemini
    ckpt = f"embed_cache_api_{regime}.json"
    print(f"embedding {len(texts)} chunks via Gemini API (checkpoint: {ckpt})",
          file=sys.stderr)
    return embed_gemini.embed_texts(texts, task_type="RETRIEVAL_DOCUMENT",
                                     rpm=rpm, checkpoint_path=ckpt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", required=True, choices=["fixed","section","semantic"])
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--corpus", default="dbt_eval_raw.jsonl")
    ap.add_argument("--embed", choices=["local", "api"], default="local",
                     help="local = MiniLM (Lap 1). api = Gemini gemini-embedding-001 (Lap 2).")
    ap.add_argument("--rpm", type=int, default=12,
                     help="self-throttle for --embed api, requests/minute (conservative default)")
    args = ap.parse_args()

    docs = load_corpus(args.corpus)
    chunks = make_chunks(docs, args.regime, args.chunk, args.overlap)
    print(f"{args.regime}: {len(docs)} docs -> {len(chunks)} chunks", file=sys.stderr)

    if args.embed == "api":
        vectors = embed_api([c["text"] for c in chunks], args.regime, args.rpm)
        embed_model = "gemini-embedding-001"
    else:
        vectors = embed_local([c["text"] for c in chunks])
        embed_model = "all-MiniLM-L6-v2"

    out = f"index_{args.regime}.pkl"
    corpus_md5 = hashlib.md5(open(args.corpus, "rb").read()).hexdigest()
    with open(out, "wb") as f:
        pickle.dump({"regime": args.regime, "chunks": chunks, "vectors": vectors,
                     "params": {"chunk": args.chunk, "overlap": args.overlap},
                     "built_doc_count": len(docs), "corpus_md5": corpus_md5,
                     "embed_model": embed_model}, f)
    print(f"saved -> {out} (embed_model={embed_model})", file=sys.stderr)


if __name__ == "__main__":
    main()
