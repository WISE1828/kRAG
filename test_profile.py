import pytest
from pydantic import ValidationError

from krag.profile import SpaceProfile


def profile(**changes):
    return SpaceProfile(
        **({"name": " Docs ", "model": "qwen2:7b", "embedding": "local"} | changes)
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"name": " "},
        {"overlap": -1},
        {"overlap": 512},
        {"top_n": 11},
        {"answer": 8192},
        {"top_p": 1.1},
        {"batch": 0},
        {"provider": "cloud"},
    ],
)
def test_limits(changes):
    with pytest.raises(ValidationError):
        profile(**changes)


def test_draft():
    p = profile(generation_k=1, overlap=0)
    assert p.name == "Docs" and p.search_k == 10
    assert SpaceProfile.model_validate_json(p.model_dump_json()) == p
