"""One loopback SearXNG client. Resume after an interruption without re-querying saved rows."""
import fcntl
import json
import random
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

DATA = Path("private")
GATE = DATA / "gate.jsonl"
LIVE = DATA / "live.jsonl"


def rows(path):
    if path.exists():
        with path.open() as f:
            for line in f:
                yield json.loads(line)


def key(q):
    return "".join(c for c in q.casefold() if c.isalnum())


def search(question, wiki):
    params = urlencode(dict(q=question, format="json", language="en", safesearch=2,
                            engines="wikipedia" if wiki else "google cse,yandex,bing"))
    with urlopen("http://127.0.0.1:8893/search?" + params, timeout=25) as f:
        data = json.load(f)
    hits = data["results"]
    if wiki:
        hits.extend(dict(url=box.get("id"), title=box.get("infobox"), content=box.get("content"))
                    for box in data.get("infoboxes", []))
    elif any("bing" not in hit.get("engines", []) for hit in hits):
        hits.sort(key=lambda hit: hit.get("engines") == ["bing"])
    out = []
    for hit in hits:
        url = hit.get("url") or ""
        if wiki and not url.startswith("https://en.wikipedia.org/wiki/"):
            continue
        content = (hit.get("content") or "").strip()
        if urlsplit(url).scheme in ("https", "http") and content:
            out.append(dict(url=url, title=hit.get("title") or "", content=content))
        if len(out) == 5:
            break
    return out


def collect():
    seen = set()
    for split, dest, target in [("dev", GATE, 300), ("titles", LIVE, 2000)]:
        pool = list(rows(DATA / (split + ".jsonl")))
        random.Random(268).shuffle(pool)
        saved = list(rows(dest))
        seen.update(key(r["question"]) for r in saved)
        count = len(saved)
        failures = 0
        start = time.monotonic()
        for row in pool:
            if count >= target:
                break
            q = row["question"]
            if key(q) in seen or len(q) > 400:
                continue
            time.sleep(max(0, start + 2.05 - time.monotonic()))
            start = time.monotonic()
            try:
                hits = search(row.get("lookup", q), dest == LIVE)
            except (OSError, URLError, ValueError, KeyError) as err:
                print(err, flush=True)
                hits = []
            if len(hits) < (1 if dest == LIVE else 3):
                failures += 1
                if failures >= 8:
                    print("Backoff after empty responses", flush=True)
                    time.sleep(120)
                    failures = 0
                continue
            failures = 0
            with dest.open("a") as out:
                print(json.dumps(dict(row, results=hits, collected=int(time.time())), ensure_ascii=False), file=out)
            seen.add(key(q))
            count += 1
            if count % 10 == 0 or count == 1:
                print(time.ctime(), dest, count, flush=True)
        if count != target:
            raise RuntimeError(f"Only {count} rows for {dest}")
        seen.update(key(r["question"]) for r in pool)


if __name__ == "__main__":
    with (DATA / "collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect()
