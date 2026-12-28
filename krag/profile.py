from typing import Literal, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator


class SpaceProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    name: str = Field(min_length=1)
    description: str = ""
    prompt: str = "Отвечай по документам и указывай источники."
    model: str = Field(min_length=1)
    context: PositiveInt = 8192
    answer: PositiveInt = 2048
    temperature: float = Field(default=0.3, ge=0)
    top_p: float = Field(default=0.9, gt=0, le=1)
    generation_k: PositiveInt = 40
    repeat_penalty: float = Field(default=1.1, gt=0)
    stream: bool = True
    embedding: str = Field(min_length=1)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    batch: PositiveInt = 32
    normalize: bool = True
    chunk_size: PositiveInt = 512
    overlap: int = Field(default=64, ge=0)
    search_k: PositiveInt = 10
    top_n: PositiveInt = 5

    @model_validator(mode="after")
    def check_limits(self) -> Self:
        if self.answer >= self.context:
            raise ValueError("Оставьте место для вопроса и документов")
        if self.overlap >= self.chunk_size:
            raise ValueError("Перекрытие должно быть меньше размера фрагмента")
        if self.top_n > self.search_k:
            raise ValueError("Top-N превышает число кандидатов")
        return self


def installed_models() -> list[str]:
    with httpx.Client(base_url="http://127.0.0.1:11434", trust_env=False) as client:
        response = client.get("/api/tags")
        response.raise_for_status()
        return [
            item["name"]
            for item in response.json()["models"]
            if not item["name"].endswith(":cloud") and not item.get("remote_host")
        ]
