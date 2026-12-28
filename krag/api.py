import hashlib
import json
from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock
from uuid import uuid4

import httpx
from fastapi.responses import StreamingResponse
import pymupdf
from fastapi import FastAPI, HTTPException, Response, UploadFile, Body
from qdrant_client import QdrantClient, models
from sqlalchemy import create_engine

from .profile import SpaceProfile, installed_models
from .providers import encoder, chunks, generate

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def create_app(root=Path("data")):
    lock = RLock()

    @asynccontextmanager
    async def lifespan(app):
        nonlocal db, vectors
        root.mkdir(parents=True, exist_ok=True)
        db = create_engine("sqlite:///" + str(root / "state.db"))
        vectors = QdrantClient(path=str(root / "vectors"))
        with db.begin() as c:
            for schema in [
                "spaces(id text primary key, profile text)",
                "docs(ws text,id text,name text,pdf blob,status text,primary key(ws,id))",
                "messages(ws text, question text, result text)",
            ]:
                c.exec_driver_sql("create table if not exists " + schema)
        try:
            yield
        finally:
            vectors.close()
            db.dispose()

    db = vectors = None
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)

    def sql(query, *args):
        with db.begin() as c:
            result = c.exec_driver_sql(query, args)
            if result.returns_rows:
                return result.fetchall()

    def space(ws):
        rows = sql("select profile from spaces where id=?", ws)
        if not rows:
            raise HTTPException(404, "Нет такого пространства")
        return SpaceProfile.model_validate_json(rows[0][0])

    def embedder(p):
        try:
            return encoder(p.embedding, p.device)
        except (OSError, ValueError, RuntimeError, AssertionError) as e:
            raise HTTPException(503, "Проверьте локальные веса и устройство") from e

    @app.get("/models")
    def available():
        try:
            return installed_models()
        except httpx.HTTPError as e:
            raise HTTPException(503, "Ollama недоступна") from e

    @app.get("/spaces")
    def spaces():
        return [
            dict(id=k, **json.loads(v))
            for k, v in sql("select id,profile from spaces order by rowid desc")
        ]

    @app.get("/spaces/{ws}/messages")
    def messages(ws: str):
        return [
            dict(question=q, **json.loads(v))
            for q, v in sql(
                "select question,result from messages where ws=? order by rowid", ws
            )
        ]

    @app.get("/spaces/{ws}/documents")
    def documents(ws: str):
        return [
            dict(id=k, name=n, status=s)
            for k, n, s in sql("select id,name,status from docs where ws=?", ws)
        ]

    @app.post("/spaces")
    def create(p: SpaceProfile):
        if p.model not in available() or p.embedding != MODEL:
            raise HTTPException(
                422, "Выберите установленную модель и поддерживаемый профиль"
            )
        with lock:
            model = embedder(p)
            limit = model.max_seq_length - model.tokenizer.num_special_tokens_to_add()
            if p.chunk_size > limit:
                raise HTTPException(422, f"Максимальный размер фрагмента — {limit}")
            ws = uuid4().hex
            vectors.create_collection(
                f"ws_{ws}_v1",
                vectors_config=models.VectorParams(
                    size=model.get_embedding_dimension(),
                    distance=models.Distance.COSINE,
                ),
            )
            sql("insert into spaces values (?,?)", ws, p.model_dump_json())
            return {"id": ws}

    @app.post("/spaces/{ws}/documents")
    def upload(ws: str, file: UploadFile):
        p = space(ws)
        data = file.file.read(32 * 1024**2 + 1)
        if len(data) > 32 * 1024**2:
            raise HTTPException(413, "Максимум 32 МБ")
        key = hashlib.sha256(data).hexdigest()
        name = Path(file.filename or "document.pdf").name
        with lock:
            if sql(
                "select 1 from docs where ws=? and id=? and status='ready'", ws, key
            ):
                raise HTTPException(409, "Документ уже добавлен")
            sql(
                "insert or replace into docs values (?,?,?,?,?)",
                ws,
                key,
                name,
                data,
                "indexing",
            )
            try:
                model = embedder(p)
                with pymupdf.open(stream=data, filetype="pdf") as pdf:
                    if not pdf.is_pdf or pdf.needs_pass:
                        raise HTTPException(422, "Нужен PDF без пароля")
                    parts = [
                        dict(
                            ws=ws,
                            doc=key,
                            version=1,
                            name=name,
                            page=i,
                            text=t,
                            tokens=n,
                        )
                        for i, page in enumerate(pdf, 1)
                        for t, n in chunks(page.get_text(), model.tokenizer, p)
                    ]
                if not parts:
                    raise HTTPException(422, "В PDF нет текста")
                values = model.encode_document(
                    [x["text"] for x in parts],
                    batch_size=p.batch,
                    normalize_embeddings=p.normalize,
                )
                vectors.upsert(
                    f"ws_{ws}_v1",
                    points=[
                        models.PointStruct(
                            id=str(uuid4()),
                            vector=v.tolist(),
                            payload=dict(row, number=i),
                        )
                        for i, (row, v) in enumerate(zip(parts, values, strict=True), 1)
                    ],
                )
                sql("update docs set status='ready' where ws=? and id=?", ws, key)
                return {"id": key, "chunks": len(parts)}
            except Exception as e:
                sql("update docs set status='failed' where ws=? and id=?", ws, key)
                if isinstance(e, (pymupdf.FileDataError, pymupdf.EmptyFileError)):
                    raise HTTPException(422, "Не удалось открыть PDF") from e
                raise

    @app.get("/spaces/{ws}/documents/{key}/pages/{page}")
    def source(ws: str, key: str, page: int):
        rows = sql(
            "select pdf from docs where ws=? and id=? and status='ready'", ws, key
        )
        if rows:
            with pymupdf.open(stream=rows[0][0], filetype="pdf") as pdf:
                if 1 <= page <= len(pdf):
                    return Response(
                        pdf[page - 1].get_pixmap().tobytes("png"),
                        media_type="image/png",
                    )
        raise HTTPException(404, "Страница не найдена")

    @app.post("/spaces/{ws}/ask")
    def ask(
        ws: str,
        question: str = Body(embed=True, min_length=1, max_length=4096),
        stream: bool = False,
    ):
        p = space(ws)
        prompt = "Вопрос: " + question + "\nИсточники:\n"
        budget = p.context - p.answer - 256 - len(p.prompt.encode())
        if len(prompt.encode()) > budget:
            raise HTTPException(422, "Недостаточно места для вопроса")
        sources = []
        with lock:
            ready = [
                r[0]
                for r in sql("select id from docs where ws=? and status='ready'", ws)
            ]
            if ready:
                q = embedder(p).encode_query(question, normalize_embeddings=p.normalize)
                hits = vectors.query_points(
                    f"ws_{ws}_v1",
                    query=q.tolist(),
                    limit=p.search_k,
                    query_filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="doc", match=models.MatchAny(any=ready)
                            )
                        ]
                    ),
                ).points
                for hit in hits:
                    row = hit.payload
                    line = f"[{len(sources) + 1}] {row['text']}\n"
                    if len((prompt + line).encode()) <= budget:
                        prompt += line
                        url = f"/spaces/{ws}/documents/{row['doc']}/pages/{row['page']}"
                        sources.append(dict(row, url=url, score=hit.score))
                    if len(sources) == p.top_n:
                        break

        def events():
            answer = ""
            try:
                for part in (
                    generate(p, prompt)
                    if sources
                    else ["Нет подтверждений в базе знаний."]
                ):
                    answer += part
                    yield {"delta": part}
            except (httpx.HTTPError, ValueError, KeyError):
                yield {"error": "Проверьте подключение к Ollama и выбранную модель"}
                return
            result = dict(answer=answer, sources=sources)
            sql("insert into messages values (?,?,?)", ws, question, json.dumps(result))
            yield result

        if stream:
            return StreamingResponse(
                (json.dumps(x) + "\n" for x in events()),
                media_type="application/x-ndjson",
            )
        for result in events():
            if "error" in result:
                raise HTTPException(503, result["error"])
        return result

    return app


app = create_app()
