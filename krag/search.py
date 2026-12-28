from collections import Counter
from functools import lru_cache
from math import log1p
import re
from time import perf_counter
from fastapi import HTTPException
from qdrant_client import models
from .providers import system_prompt

RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER, local_files_only=True, trust_remote_code=False)


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def lexical(question, rows):
    terms = set(tokens(question))
    counts = [Counter(tokens(row["text"])) for row in rows]
    avg = sum(c.total() for c in counts) / max(1, len(rows)) or 1
    df = Counter(t for c in counts for t in terms.intersection(c))
    for row, c in zip(rows, counts):
        norm = 1.2 * (0.25 + 0.75 * c.total() / avg)
        score = sum(
            log1p((len(rows) - df[t] + 0.5) / (df[t] + 0.5))
            * 2.2
            * c[t]
            / (norm + c[t])
            for t in sorted(terms.intersection(c))
        )
        if score:
            yield dict(row, bm25=score)


def fuse(dense, sparse, k):
    pool = {}
    for ranking in (dense, sparse):
        for rank, row in enumerate(ranking[:k], 1):
            item = pool.setdefault((row["doc"], row["number"]), {"rrf": 0.0})
            item.update(row)
            item["rrf"] += 1 / (60 + rank)
    return sorted(pool.values(), key=lambda x: -x["rrf"])[:k]


def search(client, collection, ready, model, p, question, strategy, ws):
    start = last = perf_counter()
    timing = {}

    def mark(stage):
        nonlocal last
        now = perf_counter()
        timing[stage] = round((now - last) * 1000, 3)
        last = now

    system = system_prompt(p)
    prompt = "Вопрос: " + question + "\nИсточники:\n"
    budget = p.context - p.answer - 256 - len(system.encode())
    if len(prompt.encode()) > budget:
        raise HTTPException(422, "Недостаточно места для вопроса")
    rows = []
    key = "cosine"
    if ready:
        q = model.encode_query(question, normalize_embeddings=p.normalize)
        mark("embedding")
        scope = models.Filter(
            must=[models.FieldCondition(key="doc", match=models.MatchAny(any=ready))]
        )
        hits = client.query_points(
            collection, query=q.tolist(), limit=p.search_k, query_filter=scope
        ).points
        rows = [dict(hit.payload, cosine=hit.score) for hit in hits]
        mark("dense")
        if strategy != "dense":
            corpus = []
            offset = None
            while True:
                batch, offset = client.scroll(
                    collection,
                    scroll_filter=scope,
                    offset=offset,
                    limit=256,
                    with_vectors=False,
                )
                corpus.extend(point.payload for point in batch)
                if offset is None:
                    break
            sparse = sorted(lexical(question, corpus), key=lambda x: -x["bm25"])
            rows = fuse(rows, sparse, p.search_k)
            key = "rrf"
            mark("hybrid")
            if strategy == "rerank" and rows:
                try:
                    scores = reranker().predict(
                        [(question, row["text"]) for row in rows],
                        show_progress_bar=False,
                    )
                except (OSError, ValueError, RuntimeError) as exc:
                    raise HTTPException(503, "Проверьте локальные веса mMARCO") from exc
                for row, value in zip(rows, scores, strict=True):
                    row["rerank"] = float(value)
                rows.sort(key=lambda r: -r["rerank"])
                key = "rerank"
                mark("rerank")
    sources = []
    for row in rows:
        row.update(
            score=row[key],
            url=f"/spaces/{ws}/documents/{row['doc']}/pages/{row['page']}",
        )
        line = f"[{len(sources) + 1}] {row['text']}\n"
        if len(sources) < p.top_n and len((prompt + line).encode()) <= budget:
            prompt += line
            row["citation"] = len(sources) + 1
            sources.append(row)
    mark("context")
    timing["total"] = round((perf_counter() - start) * 1000, 3)
    return dict(
        strategy=strategy,
        metric=key,
        candidates=rows,
        sources=sources,
        prompt=prompt,
        system=system,
        ms=timing,
    )
