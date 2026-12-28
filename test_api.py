import os
import pytest
import pymupdf
from fastapi.testclient import TestClient
from krag.api import create_app, MODEL


@pytest.mark.skipif(
    not os.getenv("KRAG_LOCAL_TEST"), reason="requires local MiniLM and Ollama"
)
def test_local(tmp_path):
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
