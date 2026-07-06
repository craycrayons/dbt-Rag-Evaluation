# dbt RAG — Chunking Comparison (P-A Lap 1)

Eval set: 59 verified dbt Discourse Q&A pairs. Embeddings: all-MiniLM-L6-v2 (local).

| regime | P@3 | P@5 | P@10 | R@3 | R@5 | R@10 |
|---|---|---|---|---|---|---|
| fixed | 0.226 | 0.1525 | 0.0949 | 0.661 | 0.7288 | 0.8475 |
| section | 0.1751 | 0.1119 | 0.0746 | 0.5085 | 0.5424 | 0.678 |
| semantic | 0.2316 | 0.1559 | 0.0966 | 0.678 | 0.7288 | 0.8475 |

## Universal misses (missed under every regime at max k)

8 questions miss under all regimes at k=10: ['dbt-16865', 'dbt-17152', 'dbt-18486', 'dbt-18896', 'dbt-19090', 'dbt-20393', 'dbt-20522', 'dbt-20613']

-> These are the hard tail. Lap 2 error-analysis target: read these questions, categorise WHY (multi-chunk answer, vocabulary mismatch, answer-not-in-corpus).
