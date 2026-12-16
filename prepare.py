"""Pair real SearXNG Wikipedia lookups with HotpotQA support and distractor passages."""
import json
import random
import re
from urllib.parse import quote

from collect import DATA, GATE, LIVE, key, rows


def article(title, text):
    return dict(title=title, content=text,
                url="https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_")))


def public_text(text):
    return not re.search(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\+?\d[ ().-]*){10,}|<\||"
                         r"\b(?:home address|phone number|social security number)\b", text, re.I)


def lookups():
    import pyarrow.parquet as pq
    source = pq.ParquetFile(DATA / "distractor/train-00000-of-00002.parquet")
    seen = {key(r["question"]) for r in rows(DATA / "dev.jsonl")}
    titles = set()
    with (DATA / "titles.jsonl").open("w") as out:
        for batch in source.iter_batches(batch_size=256):
            for r in batch.to_pylist():
                q, facts = r["question"], r["supporting_facts"]
                if key(q) in seen or not facts["title"]:
                    continue
                title = facts["title"][0]
                if title in titles or not title[0].isalnum():
                    continue
                ctx = dict(zip(r["context"]["title"], r["context"]["sentences"]))
                if not set(facts["title"]) <= ctx.keys():
                    continue
                support = []
                for t in dict.fromkeys(facts["title"]):
                    text = " ".join(ctx[t][i].strip() for h, i in zip(facts["title"], facts["sent_id"])
                                    if h == t and i < len(ctx[t]))
                    if text:
                        support.append(article(t, text))
                noise = [article(t, " ".join(sents)) for t, sents in ctx.items() if t not in facts["title"]][:4]
                if len(support) != 2 or len(noise) < 3:
                    continue
                record = dict(question=q, answer=[r["answer"]], lookup=title, id=r["id"],
                              support=support, noise=noise)
                if not public_text(json.dumps(record, ensure_ascii=False)):
                    continue
                print(json.dumps(record, ensure_ascii=False), file=out)
                seen.add(key(q))
                titles.add(title)
                if len(titles) >= 5000:
                    return


def examples():
    import os
    import sqlite3
    import zlib
    from pathlib import Path
    import bm25s
    rng = random.Random(268)
    seen = {key(r["question"]) for r in rows(DATA / "dev.jsonl")}
    live = list(rows(LIVE))
    if len(live) != 2000:
        raise ValueError("Incomplete SearXNG collection")
    rng.shuffle(live)
    for start in range(0, len(live), 3):
        group = live[start:start+3]
        r = group[0]
        if key(r["question"]) in seen:
            continue
        seen.add(key(r["question"]))
        hits = [x["results"][0] for x in group]
        if rng.random() < .24:
            hits += rng.sample(r["noise"], 2)
        else:
            hits += r["support"]
        rng.shuffle(hits)
        yield dict(question=r["question"], answer=r["answer"], source="HotpotQA", id=r["id"],
                   results=hits, lookup=r["lookup"])

    index = Path(os.environ.get("WIKI_MODEL_INDEX", "/Volumes/SDrive/wiki-model/data/index"))
    if not (index / "docs.sqlite").exists():
        from huggingface_hub import snapshot_download
        index = Path(snapshot_download("Lucasgitguy-co/wiki-model-facts", repo_type="dataset",
                                      allow_patterns=["index/*", "index/bm25/*"])) / "index"
    bm = bm25s.BM25.load(str(index / "bm25"), mmap=True)
    db = sqlite3.connect(f"file:{index}/docs.sqlite?mode=ro", uri=True)
    nq = list(enumerate(rows(DATA / "train.jsonl")))
    rng.shuffle(nq)
    found = 0
    for i, r in nq:
        q = r["question"]
        if key(q) in seen or not r["answer"] or len(q) > 250:
            continue
        answers = [s.lower() for s in r["answer"] if len(s) >= 3]
        if not answers:
            continue
        tokens = bm25s.tokenize([q + " " + answers[0]], stopwords="en", show_progress=False)
        if not tokens.vocab:
            continue
        ids, _ = bm.retrieve(tokens, k=8, show_progress=False)
        hits = []
        for j in ids[0]:
            title, url, z = db.execute("SELECT title,url,z FROM docs WHERE id=?", (int(j),)).fetchone()
            text = zlib.decompress(z).decode().removeprefix(title + ": ")
            hits.append(dict(title=title, url=url, content=text[:240]))
        gold = [h for h in hits if any(a in (h["title"] + " " + h["content"]).lower() for a in answers)]
        noise = [h for h in hits if h not in gold]
        if not gold or len(noise) < 3:
            continue
        seen.add(key(q))
        picked = noise[:5] if rng.random() < .2 else gold[:2] + noise[:5-len(gold[:2])]
        rng.shuffle(picked)
        yield dict(question=q, answer=r["answer"], source="NQ-open", id=str(i), results=picked)
        found += 1
        if found == 500:
            break


if __name__ == "__main__":
    lookups()
