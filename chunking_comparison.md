# dbt RAG — Chunking Comparison (P-A Lap 1)
Eval set: 59 verified dbt Discourse Q&A pairs. Embeddings: gemini-embedding-001.
Noise floor: 1 question = 1.7 pts of recall. Treat gaps below this as ties.
## Recall@k (headline: hit-rate — did the answer appear in top k)
| regime | R@3 | R@5 | R@10 |
|---|---|---|---|
| fixed | 0.8814 | 0.9322 | 0.9661 |
| section | 0.7119 | 0.7797 | 0.8305 |
| semantic | 0.8983 | 0.9322 | 0.9661 |
## Precision@k (DEGENERATE — reference only, not a quality signal)
~1 relevant doc per query, so P@k <= 1/k and collapses to hit/k. Check: fixed P@3=0.2994 ~= R@3/3=0.294. Do not rank regimes on this column.
| regime | P@3 | P@5 | P@10 |
|---|---|---|---|
| fixed | 0.2994 | 0.2034 | 0.1153 |
| section | 0.2373 | 0.1593 | 0.0898 |
| semantic | 0.3107 | 0.2 | 0.1136 |
## Universal misses (missed under every regime at k=10)
2 questions miss under all regimes at k=10: ['dbt-20109', 'dbt-20613']
-> These are the hard tail. Lap 2 error-analysis target: read these questions, categorise WHY (multi-chunk answer, vocabulary mismatch, answer-not-in-corpus).
