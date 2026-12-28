"""Synthetic retrieval benchmark. Uses a temporary workspace only."""

import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
import re
import pymupdf
from fastapi.testclient import TestClient
from .api import create_app, MODEL
from .search import RERANKER

CASES = [
    ("Какой код запуска у Ориона?", "Орион", "запуска", "75429"),
    ("Какие цифры вводят для остановки Ориона?", "Орион", "остановки", "28361"),
    ("Укажите пароль для старта Веги.", "Вега", "запуска", "41692"),
    ("Как остановить проект Вега? Назови код.", "Вега", "остановки", "91743"),
    ("Подскажи код перезапуска Атласа.", "Атлас", "перезапуска", "64821"),
    ("Атлас нужно запустить. Какой код ввести?", "Атлас", "запуска", "10357"),
    ("Какой код нужен, чтобы перезапустить Вегу?", "Вега", "перезапуска", "52064"),
    ("Код остановки для Атласа?", "Атлас", "остановки", "37516"),
    (
        "Какой пароль требуется для повторного запуска Ориона?",
        "Орион",
        "перезапуска",
        "83901",
    ),
]


def metrics(ranking, gold):
    return len(set(ranking[:5]) & gold) / len(gold), next(
        (1 / i for i, k in enumerate(ranking, 1) if k in gold), 0.0
    )


def supported(answer, sources, expected):
    refs = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    return (
        bool(refs)
        and set(re.findall(r"\b\d{5}\b", answer)) == {expected}
        and all(
            1 <= n <= len(sources) and expected in sources[n - 1]["text"] for n in refs
        )
    )


def run(client):
    def post(path, **kwargs):
        response = client.post(path, **kwargs)
        if not response.is_success:
            raise RuntimeError(response.text)
        return response.json()

    ws = (
        "/spaces/"
        + post(
            "/spaces",
            json=dict(
                name="Benchmark",
                model="qwen3:8b",
                embedding=MODEL,
                chunk_size=112,
                overlap=16,
                temperature=0,
                answer=128,
            ),
        )["id"]
    )
    with pymupdf.open() as pdf:
        for _, name, action, code in CASES:
            pdf.new_page().insert_text(
                (50, 80),
                f"Проект {name}. Код {action} — {code}.",
                fontname="Arial",
                fontfile="C:/Windows/Fonts/arial.ttf",
            )
        data = pdf.tobytes()
    with pymupdf.open(stream=data, filetype="pdf") as check:
        for page, (_, name, action, code) in zip(check, CASES, strict=True):
            if (
                " ".join(page.get_text().split())
                != f"Проект {name}. Код {action} — {code}."
            ):
                raise ValueError(
                    f"Ошибка извлечения текста на странице {page.number + 1}"
                )
    if post(ws + "/documents", files={"file": ("manual.pdf", data)})["chunks"] != len(
        CASES
    ):
        raise ValueError("Ожидался один фрагмент на страницу")
    results = {}
    for mode in ["dense", "hybrid", "rerank"]:

        def lookup(q):
            return post(ws + "/playground", json=dict(question=q, strategy=mode))

        lookup("Проверка прогрева")
        rows = []
        for page, (q, _, _, code) in enumerate(CASES, 1):
            result = lookup(q)
            ranking = [s["page"] for s in result["candidates"]]
            recall, rr = metrics(ranking, {page})
            rows.append(
                dict(
                    question=q,
                    gold=page,
                    ranking=ranking,
                    recall=recall,
                    rr=rr,
                    ms=result["ms"]["total"],
                )
            )
        results[mode] = dict(
            recall5=mean(r["recall"] for r in rows),
            mrr=mean(r["rr"] for r in rows),
            median_ms=median(r["ms"] for r in rows),
            rows=rows,
        )
    checks = []
    for q, _, _, code in CASES:
        reply = post(ws + "/ask", json={"question": q})
        checks.append(
            dict(
                question=q,
                answer=reply["answer"],
                expected=code,
                pages=[x["page"] for x in reply["sources"]],
                supported=supported(reply["answer"], reply["sources"], code),
            )
        )
    return dict(
        embedding=MODEL, reranker=RERANKER, results=results, dense_answers=checks
    )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp))) as client:
        report = run(client)
        Path("benchmark.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
