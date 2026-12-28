from krag.search import lexical, fuse
from krag.evaluate import metrics, supported


def test_rankings():
    rows = [
        dict(doc="a", number=i, text=t)
        for i, t in enumerate(["старт", "Орион", "код Орион"])
    ]
    sparse = sorted(lexical("КОД орион", rows), key=lambda r: -r["bm25"])
    assert [r["number"] for r in sparse] == [2, 1]
    result = fuse([dict(rows[2], cosine=0.9), rows[0]], sparse, 3)
    assert len(result) == 3
    assert result[0]["cosine"] == 0.9 and result[0]["bm25"] > 0
    assert result[0]["rrf"] == 2 / 61


def test_metrics():
    assert metrics([1, 2, 3, 4, 5, 6], {2, 6}) == (0.5, 0.5)
    assert metrics([], {1}) == (0, 0)
    assert metrics([1, 2, 3, 4, 5, 6], {6}) == (0, 1 / 6)


def test_support():
    sources = [{"text": "Код 12345"}, {"text": "Код 54321"}]
    assert supported("12345 [1]", sources, "12345")
    for text in ("12345", "12345 [2]", "12345 [0]", "12345 [3]", "12345 [1] 54321"):
        assert not supported(text, sources, "12345")
