"""
P-A Lap 2 — Gemini embedding backend (API swap).
Shared by build_index.py (--embed api) and harness.py (auto-detected from index).

Design:
- One REST call per text (unambiguous; avoids multi-part-per-call ambiguity in
  the Gemini docs). Model: gemini-embedding-001, task_type asymmetric
  (RETRIEVAL_DOCUMENT for corpus chunks, RETRIEVAL_QUERY for eval queries).
- Self-throttled to --rpm requests/minute so you rarely trigger 429 in the
  first place (free tier limits vary and aren't published per-model reliably;
  don't assume a specific number, just stay conservative and let backoff
  handle the rest).
- Retryable errors (429 rate limit, 500/502/503/504 server busy, network
  timeouts): exponential backoff with jitter, capped retries. Prints a clear
  "server busy, retrying" message -- never a bare traceback.
- Non-retryable errors (400 bad request, 401/403 bad key): fail fast with a
  clear message. Retrying these forever would just burn your daily quota.
- Checkpointed: partial progress is saved to disk every CHECKPOINT_EVERY
  successful embeds. Re-running the same command resumes -- already-embedded
  texts are skipped. If you hit a daily request cap, come back tomorrow and
  rerun; it picks up where it left off instead of starting over.
"""
import json, os, sys, time, random, hashlib
import requests
import numpy as np

MODEL = "gemini-embedding-001"
ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:embedContent"
CHECKPOINT_EVERY = 10
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _key():
    k = os.environ.get("GEMINI_API_KEY")
    if not k:
        print("ERROR: GEMINI_API_KEY not set.", file=sys.stderr)
        print("  Windows (cmd):        set GEMINI_API_KEY=your_key_here", file=sys.stderr)
        print("  Windows (powershell):  $env:GEMINI_API_KEY='your_key_here'", file=sys.stderr)
        print("  Get a key: https://aistudio.google.com/apikey", file=sys.stderr)
        sys.exit(1)
    return k


def _text_id(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _load_checkpoint(path):
    if path and os.path.exists(path):
        with open(path) as f:
            raw = json.load(f)
        return {k: np.array(v, dtype=np.float32) for k, v in raw.items()}
    return {}


def _save_checkpoint(path, done):
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({k: v.tolist() for k, v in done.items()}, f)
    os.replace(tmp, path)  # atomic-ish; avoids a half-written file on crash


def _embed_one(text, task_type, api_key, max_retries=6, timeout=30):
    """One text -> one vector. Retries transient failures; raises on the rest."""
    payload = {"content": {"parts": [{"text": text}]}, "taskType": task_type}
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(ENDPOINT, headers=headers, json=payload, timeout=timeout)
        except requests.exceptions.RequestException as e:
            if attempt == max_retries:
                raise RuntimeError(f"network error after {max_retries} retries: {e}")
            delay = min(60, 2 ** attempt) + random.uniform(0, 1)
            print(f"  [retry] network error ({e}); retrying in {delay:.1f}s "
                  f"(attempt {attempt+1}/{max_retries})", file=sys.stderr)
            time.sleep(delay)
            continue

        if resp.status_code == 200:
            data = resp.json()
            return np.array(data["embedding"]["values"], dtype=np.float32)

        if resp.status_code in RETRYABLE_STATUS:
            if attempt == max_retries:
                raise RuntimeError(f"gave up after {max_retries} retries "
                                    f"(HTTP {resp.status_code}): {resp.text[:200]}")
            delay = min(60, 2 ** attempt) + random.uniform(0, 1)
            print(f"  [retry] server busy (HTTP {resp.status_code}); retrying in "
                  f"{delay:.1f}s (attempt {attempt+1}/{max_retries})", file=sys.stderr)
            time.sleep(delay)
            continue

        # non-retryable (400 malformed, 401/403 bad key, etc.) -- fail fast
        raise RuntimeError(f"non-retryable error (HTTP {resp.status_code}): {resp.text[:300]}")


def embed_texts(texts, task_type, rpm=12, checkpoint_path=None, max_retries=6):
    """
    texts: list[str]
    task_type: 'RETRIEVAL_DOCUMENT' for corpus chunks, 'RETRIEVAL_QUERY' for
               eval questions -- must be consistent with how the OTHER side
               (queries vs. index) was embedded, or similarity scores are
               meaningless.
    Returns: np.ndarray shape (len(texts), dim), same order as input.
    Resumable: pass the same checkpoint_path across runs to skip completed work.
    """
    api_key = _key()
    min_interval = 60.0 / max(rpm, 1)
    done = _load_checkpoint(checkpoint_path)
    ids = [_text_id(t) for t in texts]

    remaining = [i for i, tid in enumerate(ids) if tid not in done]
    if checkpoint_path and done:
        print(f"resuming: {len(done)} already embedded, {len(remaining)} remaining",
              file=sys.stderr)

    last_call = 0.0
    try:
        for n, i in enumerate(remaining):
            elapsed = time.time() - last_call
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            last_call = time.time()

            vec = _embed_one(texts[i], task_type, api_key, max_retries=max_retries)
            done[ids[i]] = vec

            if checkpoint_path and (n + 1) % CHECKPOINT_EVERY == 0:
                _save_checkpoint(checkpoint_path, done)
                print(f"  ...{n+1}/{len(remaining)} embedded, checkpoint saved", file=sys.stderr)
    except BaseException:
        # save whatever succeeded before the failure -- a mid-run crash (exhausted
        # retries, daily quota hit, ctrl-C) must not lose completed work.
        if checkpoint_path:
            _save_checkpoint(checkpoint_path, done)
            print(f"  checkpoint saved ({len(done)} total) before raising -- "
                  f"rerun the same command to resume", file=sys.stderr)
        raise

    if checkpoint_path:
        _save_checkpoint(checkpoint_path, done)

    return np.stack([done[tid] for tid in ids])
