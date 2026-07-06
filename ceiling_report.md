# dbt RAG — Ceiling Probe (P-A Lap 1)

Where the tool stops being trustworthy. Measured, not asserted.

Index: fixed, chunk_size~1000, 75 chunks, 59 eval questions.

## Failure mode A — multi-chunk answers

7/59 gold answers exceed one chunk (12%). These are structurally un-retrievable as a whole under this chunk size — retrieval can surface fragments but the model must stitch them.

| id | answer chars | over chunk by |
|---|---|---|
| dbt-16865 | 5730 | 4730 |
| dbt-7586 | 2175 | 1175 |
| dbt-20532 | 1460 | 460 |
| dbt-20564 | 1133 | 133 |
| dbt-20138 | 1093 | 93 |
| dbt-19469 | 1082 | 82 |
| dbt-6540 | 1006 | 6 |

## Failure mode B — prompt injection exposure

0 retrievable chunks contain instruction-shaped text. If retrieved into context, these can hijack generation — the documented RAG injection surface. A production system needs input/context sanitisation; Lap 1 just measures the exposure.

_No injection-shaped content in this corpus pull. Note the absence honestly: the surface exists, this corpus just didn't trigger it — a curated docs corpus is lower-risk than open user content (a real finding about corpus choice)._

## The honest ceiling (artifact takeaway)

- Retrieval quality is bounded by chunking (mode A): some answers can't live in one chunk, so P@k understates a fixable problem — the fix is retrieval-then-synthesis, not better embeddings.
- Grounding is bounded by corpus trust (mode B): RAG inherits the safety of what it retrieves. Curated docs != open forum content.
