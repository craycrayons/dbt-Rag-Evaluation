# P-A Lap 1 — Runbook

Full pipeline, eval-harness-first. Run top to bottom. The scripts assume each other's outputs (filenames fixed). Report back the bracketed items and I tweak downstream.

## Setup
```
pip install requests sentence-transformers numpy
```
First `sentence-transformers` run downloads all-MiniLM-L6-v2 (~80MB) once.

## Run order

| # | Command | Produces | Depends on |
|---|---|---|---|
| 1 | `python scrape_dbt_discourse.py --n 60` | `dbt_eval_raw.jsonl` | network |
| 2a | `python refine_eval.py --stats` | (inspect) | 1 |
| 2b | `python refine_eval.py --interactive` | updated raw | 1 |
| 2c | `python refine_eval.py --finalize` | `dbt_eval.jsonl` | 2b |
| 3 | `python build_index.py --regime fixed --chunk 1000 --overlap 200`<br>`python build_index.py --regime section`<br>`python build_index.py --regime semantic --chunk 1000` | `index_fixed.pkl` etc | 2c |
| 4 | `python harness.py --index index_fixed.pkl --k 5` | `results_fixed.json` | 3 |
| 5 | `python compare_chunking.py --k 3 5 10` | `chunking_comparison.md` | 3 (all indexes) |
| 6 | `python ceiling_probe.py --index index_fixed.pkl` | `ceiling_report.md` | 3 |

## The one likely breakage
Step 1's solved-topic filter guesses the field name (`has_accepted_answer`). If step 1 yields 0 items, run:
```
python -c "import requests,json; d=requests.get('https://discourse.getdbt.com/latest.json',headers={'User-Agent':'x'}).json(); print(json.dumps(d['topic_list']['topics'][0],indent=2)[:1500])"
```
and paste the output — I patch the field.

## Report back for tweaking (in priority order)
1. **[eval count]** after step 2c — if under 40, bump `--n` and re-scrape.
2. **[the chunking_comparison.md table]** — the headline. Tells us which regime wins and by how much.
3. **[universal misses list]** from step 5 — the Lap 2 error-analysis target.
4. **[ceiling_report.md mode-A %]** — how much of the eval is multi-chunk (bounds the honest ceiling).

## What each step is actually proving (so the write-up writes itself)
- **2 (eval set):** you built ground truth from marked-correct answers — the thing tutorials never do.
- **4 (harness):** retrieval quality is a measured number, not a vibe.
- **5 (comparison):** chunking is a defended decision — the differentiator.
- **6 (ceiling):** you know where it breaks — the ToSFlag-grade honesty.

## Lap boundaries
- **Lap 1 (this):** rough-but-real numbers, corpus = scraped answer bodies, local embeddings.
- **Lap 2:** error-analysis on universal misses; swap in full dbt docs pages as corpus; API embeddings; re-run the same harness (interface unchanged, so only `build_index.py`'s embed fn changes).
- **Lap 3:** repoint pipeline at GenAI-framework docs (RAG-over-RAG), where chunking is genuinely hard; add the retrieval-then-synthesis fix for mode-A; public sprint board + ROI memo + FastAPI serving layer.

## Deferred (need P-A outputs first — not pre-buildable)
- **P-B** (docs-RAG-ops agent or NL→SQL): rides on this index existing.
- **F-A / F-B / substrate / C-track:** independent of P-A; separate cold-starts, not part of this chain.

## Patch note (post-audit)
Scraper now tries the Discourse search endpoint (`status:solved`) first — targets solved topics directly instead of walking /latest and filtering, which was unreliable. Falls back to the /latest walk automatically if search fails.
