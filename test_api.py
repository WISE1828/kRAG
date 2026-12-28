import os
import pytest
import pymupdf
from fastapi.testclient import TestClient
from krag.api import create_app, MODEL


def test_legacy_database(tmp_path):
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(tmp_path / "state.db")) as db:
        db.executescript("""
        create table spaces(id text primary key, profile text);
        insert into spaces values ('old','{"name":"Orion"}');
        create table docs(ws text,id text,name text,pdf blob,status text,primary key(ws,id));
        insert into docs values ('old','1','test.pdf',null,'indexing');
        """)
        for _ in range(2):
            with TestClient(create_app(tmp_path)) as client:
                assert client.get("/spaces").json() == [dict(id="old", name="Orion")]
                assert (
                    client.get("/spaces/old/documents").json()[0]["status"] == "failed"
                )
                assert db.execute("select version from spaces").fetchone() == (1,)


@pytest.mark.skipif(
    not os.getenv("KRAG_LOCAL_TEST"), reason="requires local MiniLM and Ollama"
)
def test_local(tmp_path, monkeypatch):
    import socket
    from qdrant_client import QdrantClient

    connect = socket.socket.connect

    def local_only(sock, address):
        assert address[0] in ("127.0.0.1", "::1"), address
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", local_only)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page().insert_text((70, 70), "The project Orion launch code is 75429.")
        data = pdf.tobytes()
    with TestClient(create_app(tmp_path)) as client:

        def new(name):
            r = client.post(
                "/spaces",
                json=dict(
                    name=name,
                    model="qwen3:8b",
                    embedding=MODEL,
                    chunk_size=112,
                    overlap=16,
                ),
            )
            assert r.status_code == 200, r.text
            return "/spaces/" + r.json()["id"]

        a, b = new("A"), new("B")
        files = {"file": ("test.pdf", data)}
        r = client.post(a + "/documents", files=files)
        assert r.status_code == 200, r.text
        assert client.post(a + "/documents", files=files).status_code == 409
    with TestClient(create_app(tmp_path)) as client:
        q = {"question": "Какой код запуска проекта Orion?"}
        assert not client.post(b + "/ask", json=q).json()["sources"]
        r = client.post(a + "/ask", json=q)
        assert r.status_code == 200, r.text
        print(r.text)
        url = r.json()["sources"][0]["url"]
        assert url.endswith("/pages/2")
        assert client.get(url).content.startswith(b"\x89PNG")
        assert client.get(url.replace(a, b)).status_code == 404
        assert "75429" in r.json()["answer"]
        import json

        events = [
            json.loads(line)
            for line in client.post(a + "/ask?stream=true", json=q).iter_lines()
        ]
        assert "".join(e["delta"] for e in events[:-1]) == events[-1]["answer"]
        assert events[-1]["sources"][0]["url"] == url
        assert len(client.get(a + "/messages").json()) == 2
        for strategy in ("dense", "hybrid"):
            result = client.post(
                a + "/playground", json=dict(q, strategy=strategy)
            ).json()
            assert result["sources"][0]["url"] == url
            assert "75429" in result["prompt"]
            assert result["candidates"][0]["citation"] == 1
        assert len(client.get(a + "/messages").json()) == 2
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text(
                (70, 70), "The project Orion launch code is 36812."
            )
            other = pdf.tobytes()
        assert client.post(
            b + "/documents", files={"file": ("test.pdf", other)}
        ).is_success
        second = client.post(b + "/ask", json=q).json()
        for path, result, own, foreign in [
            (a, r.json(), "75429", "36812"),
            (b, second, "36812", "75429"),
        ]:
            assert own in result["answer"] and foreign not in result["answer"]
            assert result["sources"]
            for src in result["sources"]:
                assert (
                    src["ws"] == path.split("/")[-1]
                    and own in src["text"]
                    and foreign not in src["text"]
                )
                assert src["url"].startswith(path + "/")
        opts = {"chunk_size": 96, "overlap": 12}
        with monkeypatch.context() as m:

            def fail(*args, **kwargs):
                raise RuntimeError("Simulated storage error")

            m.setattr(QdrantClient, "upsert", fail)
            assert client.post(a + "/reindex", json=opts).status_code == 503
        assert client.post(a + "/ask", json=q).json()["sources"][0]["version"] == 1
        assert client.post(a + "/reindex", json=opts).json() == {
            "version": 2,
            "chunks": 1,
        }
    with TestClient(create_app(tmp_path)) as client:
        assert client.post(a + "/ask", json=q).json()["sources"][0]["version"] == 2
        doc = url.split("/pages/")[0]
        assert client.delete(doc.replace(a, b)).status_code == 404
        assert client.delete(doc).is_success
        assert client.get(url).status_code == 404
        assert not client.post(a + "/ask", json=q).json()["sources"]
        assert client.get(second["sources"][0]["url"]).is_success
        assert client.post(a + "/documents", files=files).is_success
        assert len(client.post(a + "/ask", json=q).json()["sources"]) == 1
