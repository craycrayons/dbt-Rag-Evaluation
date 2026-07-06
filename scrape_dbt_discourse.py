"""
P-A Lap 1 — dbt Discourse scraper.
Builds the eval Q&A set: solved topics -> {question, gold_answer_span, source_url}.
Run locally (needs network to discourse.getdbt.com). Polite: throttled + UA header.

Usage:
    python scrape_dbt_discourse.py            # scrape ~60 solved topics
    python scrape_dbt_discourse.py --n 100    # more

Output: dbt_eval_raw.jsonl  (one eval_item per line, for hand-refinement after)
"""
import json, time, argparse, sys
import requests

BASE = "https://discourse.getdbt.com"
HEADERS = {"User-Agent": "pa-eval-harness/0.1 (personal learning project)"}
SLEEP = 1.0  # seconds between requests — be polite, don't get IP-banned


def get_json(url):
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    time.sleep(SLEEP)
    return r.json()


def iter_solved_topic_ids(max_topics):
    """Prefer the search endpoint (status:solved) — targets solved topics directly.
    Fall back to walking /latest pages if search is unavailable."""
    found = []
    try:
        page = 1
        while len(found) < max_topics and page <= 20:
            data = get_json(f"{BASE}/search.json?q=status%3Asolved%20order%3Alatest&page={page}")
            topics = data.get("topics", [])
            if not topics:
                break
            found.extend(t["id"] for t in topics)
            print(f"  search page {page}: {len(found)} solved so far", file=sys.stderr)
            page += 1
        if found:
            return found[:max_topics]
    except Exception as e:
        print(f"  search endpoint failed ({e}); falling back to /latest walk",
              file=sys.stderr)

    found, page = [], 0
    while len(found) < max_topics and page < 40:
        data = get_json(f"{BASE}/latest.json?page={page}")
        topics = data.get("topic_list", {}).get("topics", [])
        if not topics:
            break
        for t in topics:
            # has_accepted_answer is present when the solved plugin is active
            if t.get("has_accepted_answer") or t.get("accepted_answer"):
                found.append(t["id"])
        page += 1
        print(f"  page {page}: {len(found)} solved so far", file=sys.stderr)
    return found[:max_topics]


def extract_item(topic_id):
    """Pull a topic; return {question, gold_answer_span, source_url} or None."""
    data = get_json(f"{BASE}/t/{topic_id}.json")
    posts = data.get("post_stream", {}).get("posts", [])
    if not posts:
        return None
    title = data.get("title", "")
    question = f"{title}\n\n{strip_html(posts[0].get('cooked',''))}".strip()

    # find the accepted answer post
    accepted = None
    for p in posts:
        if p.get("accepted_answer") or p.get("is_accepted_answer"):
            accepted = p
            break
    if accepted is None:
        return None

    return {
        "id": f"dbt-{topic_id}",
        "question": question,
        "gold_answer_span": strip_html(accepted.get("cooked", "")).strip(),
        "source_url": f"{BASE}/t/{topic_id}",
        "verified": False,          # you flip this during hand-refinement
        "keep": True,               # set False to drop opinion/"it depends" threads
    }


def strip_html(html):
    # cheap tag strip; good enough for a raw pass, refine later if needed
    import re
    text = re.sub(r"<pre>.*?</pre>", lambda m: m.group(0), html, flags=re.S)  # keep code
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"&quot;", '"', text)
    text = re.sub(r"&#39;", "'", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"&lt;", "<", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="target solved topics")
    ap.add_argument("--out", default="dbt_eval_raw.jsonl")
    args = ap.parse_args()

    print("Finding solved topics...", file=sys.stderr)
    ids = iter_solved_topic_ids(args.n)
    print(f"Collecting {len(ids)} topics...", file=sys.stderr)

    kept = 0
    with open(args.out, "w") as f:
        for i, tid in enumerate(ids):
            try:
                item = extract_item(tid)
            except Exception as e:
                print(f"  skip {tid}: {e}", file=sys.stderr)
                continue
            if item and len(item["gold_answer_span"]) > 40:  # drop trivial/empty
                f.write(json.dumps(item) + "\n")
                kept += 1
            print(f"  [{i+1}/{len(ids)}] kept={kept}", file=sys.stderr)

    print(f"\nDone. {kept} items -> {args.out}", file=sys.stderr)
    print("Next: open the file, set keep=false on opinion/'it depends' threads,", file=sys.stderr)
    print("trim gold_answer_span to the minimal answer, set verified=true.", file=sys.stderr)


if __name__ == "__main__":
    main()
