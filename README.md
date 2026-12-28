# kRAG

Локальный прототип API для PDF с текстовым слоем. [Макет мастера](figma/README.md).

## Подготовка в PowerShell

Установите uv и Ollama. Следующие команды загружают зависимости и модели один раз.

```powershell
uv sync
ollama pull qwen3:8b
uv run python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"
```

## Запуск

```powershell
$env:HF_HUB_OFFLINE='1'
uv run --offline uvicorn krag.api:app --host 127.0.0.1 --port 8000
```

Один процесс владеет Qdrant Local. Каталог data содержит исходные PDF, векторы и переписку. API без авторизации предназначен для локальной разработки на доверенном компьютере.

## Проверка

```powershell
$env:KRAG_LOCAL_TEST='1'
$env:HF_HUB_OFFLINE='1'
uv run --offline pytest -qs
```

[test_api.py](test_api.py) показывает создание пространства, загрузку, вопрос и получение картинки страницы. Для MiniLM задайте chunk_size 112 и overlap 16. Значения 512 и 64 в макете рассчитаны на модель с более длинным контекстом.

## Десктоп

Оставьте сервер запущенным. Во втором окне PowerShell из каталога проекта выполните `uv run --offline python -m krag.desktop`. Клиент использует порт 8000 и получает ответы потоком. Для запуска сервера и интерфейса одной командой при остановленном сервере используйте `uv run --offline python -m krag`.

Бюджет оценивается по байтам UTF-8 с резервом на шаблон. Список sources содержит переданные модели фрагменты. Проверка того, подтверждает ли каждый фрагмент ответ, запланирована отдельно.
