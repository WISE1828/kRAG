import json
import sys
from pathlib import Path
from PySide6.QtCore import Qt, QUrl, QFile, QIODevice, QSettings
from PySide6.QtGui import QPixmap
from PySide6.QtNetwork import (
    QNetworkAccessManager,
    QNetworkRequest,
    QHttpMultiPart,
    QHttpPart,
    QNetworkProxy,
    QNetworkReply,
)
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QScrollArea,
    QLineEdit,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QDialog,
    QProgressBar,
    QSpinBox,
    QFrame,
)

STYLE = """
QWidget {background:#0d0d0d;color:#fafafa;font:14px 'Segoe UI'}
QLabel {background:transparent}
QLabel#title {font-size:25px;font-weight:600}
QLabel#muted {color:#aaa}
QFrame#card {background:#141414;border-radius:22px}
QPushButton,QLineEdit,QComboBox,QSpinBox {border:1px solid #494949;border-radius:17px;padding:8px 17px;background:#141414}
QPushButton:hover {border-color:white;background:#272727}
QPushButton#primary {background:#fafafa;color:#111;border-color:white}
QPushButton#primary:hover {background:#dedede}
QPushButton:disabled {color:#888}
QScrollArea {border:none}
QProgressBar {background:#222;border:none}
QProgressBar::chunk {background:#bda0ff}
"""


def label(text, style=""):
    w = QLabel(str(text))
    w.setTextFormat(Qt.PlainText)
    w.setWordWrap(True)
    w.setObjectName(style)
    w.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return w


def button(text, action, primary=False):
    w = QPushButton(text)
    w.setCursor(Qt.PointingHandCursor)
    w.clicked.connect(lambda: action())
    if primary:
        w.setObjectName("primary")
    return w


def card():
    w = QFrame()
    w.setObjectName("card")
    box = QVBoxLayout(w)
    box.setContentsMargins(26, 24, 26, 24)
    box.setSpacing(14)
    return w, box


class Window(QWidget):
    def __init__(self, base="http://127.0.0.1:8000"):
        super().__init__()
        self.base = base
        self.setWindowTitle("kRAG")
        self.resize(1240, 800)
        self.setStyleSheet(STYLE)
        self.net = QNetworkAccessManager(self)
        self.net.setProxy(QNetworkProxy(QNetworkProxy.NoProxy))
        outer = QVBoxLayout(self)
        outer.setContentsMargins(40, 26, 40, 26)
        nav = QHBoxLayout()
        outer.addLayout(nav)
        nav.addStretch()
        for title, fn in [
            ("Пространства", self.home),
            ("Базы знаний", self.bases),
            ("Модели", self.models),
            ("Оценка качества", self.quality),
        ]:
            nav.addWidget(button(title, fn, title == "Пространства"))
        nav.addStretch()
        self.status = label("", "muted")
        self.retry = button("Повторить", lambda: self.repeat())
        self.retry.hide()
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedHeight(3)
        self.progress.setTextVisible(False)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        for w in [self.progress, self.scroll, self.status, self.retry]:
            outer.addWidget(w)
        self.page()
        self.home()

    def page(self):
        old = self.scroll.takeWidget()
        if old is not None:
            old.hide()
            old.deleteLater()
        body = QWidget()
        self.layoutbox = QVBoxLayout(body)
        self.layoutbox.setSpacing(16)
        self.layoutbox.setAlignment(Qt.AlignTop)
        self.scroll.setWidget(body)
        self.status.clear()
        self.retry.hide()
        return self.layoutbox

    def request(
        self,
        path,
        done,
        payload=None,
        file=None,
        delta=None,
        message="Загрузка…",
        delete=False,
    ):
        self.retry.hide()
        self.status.setText(message)
        self.progress.show()
        self.setDisabled(True)
        req = QNetworkRequest(QUrl(self.base + path))
        req.setTransferTimeout(300000)
        if delete:
            reply = self.net.deleteResource(req)
        elif file:
            multi = QHttpMultiPart(QHttpMultiPart.FormDataType)
            part = QHttpPart()
            part.setRawHeader(
                b"Content-Disposition",
                f'form-data; name="file"; filename="{Path(file).name}"'.encode(),
            )
            data = QFile(file, multi)
            if not data.open(QIODevice.ReadOnly):
                multi.deleteLater()
                self.error(
                    "Файл недоступен. Выберите другой PDF.",
                    lambda: self.upload(self.ws),
                )
                return
            part.setBodyDevice(data)
            multi.append(part)
            reply = self.net.post(req, multi)
            multi.setParent(reply)
        elif payload is not None:
            req.setRawHeader(b"Content-Type", b"application/json")
            reply = self.net.post(req, json.dumps(payload).encode())
        else:
            reply = self.net.get(req)
        state = {}

        def read():
            while reply.canReadLine():
                try:
                    event = json.loads(bytes(reply.readLine()))
                except ValueError:
                    state["error"] = "Повреждён ответ сервера"
                    continue
                if "delta" in event:
                    state["text"] = state.get("text", "") + event["delta"]
                    delta.setText(state["text"])
                    self.scroll.ensureWidgetVisible(delta)
                else:
                    state.update(event)

        if delta is not None:
            reply.readyRead.connect(read)

        def finish():
            self.setEnabled(True)
            self.progress.hide()
            self.status.clear()
            reply.deleteLater()
            if delta is not None:
                read()
            raw = bytes(reply.readAll())
            try:
                if reply.error() != QNetworkReply.NoError:
                    detail = (
                        json.loads(raw).get("detail")
                        if raw
                        else "Локальный API недоступен. Проверьте запуск сервера."
                    )
                    if isinstance(detail, list):
                        detail = detail[0]["msg"]
                    raise ValueError(detail)
                if delta is not None:
                    if "answer" not in state:
                        raise ValueError(state.get("error", "Ответ прерван"))
                    result = state
                else:
                    result = raw if raw.startswith(b"\x89PNG") else json.loads(raw)
            except ValueError as e:
                self.error(
                    str(e),
                    lambda: self.request(
                        path, done, payload, file, delta, message, delete
                    ),
                )
                return
            done(result)

        reply.finished.connect(finish)

    def error(self, text, repeat):
        self.setEnabled(True)
        self.progress.hide()
        self.status.setText(text)
        self.repeat = repeat
        self.retry.show()

    def home(self):
        self.request("/spaces", self.cards)

    def cards(self, spaces):
        box = self.page()
        grid = QGridLayout()
        grid.setSpacing(18)
        box.addSpacing(32)
        box.addLayout(grid)
        for i, s in enumerate(spaces + [None]):
            panel, content = card()
            panel.setMinimumHeight(174)
            grid.addWidget(panel, i // 3, i % 3)
            if s:
                content.addWidget(label(s["name"], "title"))
                content.addWidget(
                    label(
                        s["model"] + "   ·   " + s["embedding"].split("/")[-1], "muted"
                    )
                )
                row = QHBoxLayout()
                content.addLayout(row)
                row.addWidget(button("Чат", lambda s=s: self.chat(s), True))
                row.addWidget(button("Документы", lambda s=s: self.docs(s)))
                row.addStretch()
            else:
                content.addWidget(
                    button("+   Создать пространство", self.wizard, True),
                    0,
                    Qt.AlignCenter,
                )
        for col in range(3):
            grid.setColumnStretch(col, 1)

    def bases(self):
        def show(items):
            box = self.page()
            box.addWidget(label("Базы знаний", "title"))
            for s in items:
                box.addWidget(button(s["name"], lambda s=s: self.docs(s)))
            if not items:
                box.addWidget(button("Создать пространство", self.wizard))

        self.request("/spaces", show)

    def models(self):
        def show(items):
            box = self.page()
            box.addWidget(label("Ollama   ·   Локально", "title"))
            for item in items:
                box.addWidget(label(item))
            box.addWidget(button("Обновить", self.models))

        self.request("/models", show)

    def quality(self):
        box = self.page()
        box.addWidget(label("Оценка качества", "title"))
        box.addWidget(
            label(
                "Синтетический тест · одна эталонная страница на вопрос. Результаты не относятся к вашим документам.",
                "muted",
            )
        )
        try:
            report = json.loads(Path("benchmark.json").read_text(encoding="utf-8"))
            answers = report["dense_answers"]
            names = {"dense": "Dense", "hybrid": "Hybrid", "rerank": "Hybrid + Rerank"}
            for key, caption in names.items():
                r = report["results"][key]
                panel, body = card()
                body.addWidget(label(caption, "title"))
                body.addWidget(
                    label(
                        f"Recall@5   {r['recall5']:.1%}       MRR   {r['mrr']:.3f}       Медиана поиска   {r['median_ms']:.2f} мс"
                    )
                )
                detail = label(
                    "\n".join(
                        f"{row['question']}   ·   стр. {row['gold']}   ·   позиция {row['ranking'].index(row['gold']) + 1 if row['gold'] in row['ranking'] else '—'}"
                        for row in r["rows"]
                    )
                )
                detail.hide()
                body.addWidget(
                    button(
                        "Позиции эталонных страниц",
                        lambda d=detail: d.setVisible(not d.isVisible()),
                    )
                )
                body.addWidget(detail)
                box.addWidget(panel)
            box.addWidget(
                label(
                    f"Код и ссылки совпали · Dense   {sum(a['supported'] for a in answers)} из {len(answers)}",
                    "title",
                )
            )
            for a in answers:
                box.addWidget(
                    label(
                        f"{a['question']}   ·   эталон {a['expected']}\n{a['answer']}"
                    )
                )
        except (OSError, ValueError, TypeError, KeyError):
            box.addWidget(
                label(
                    "Нет корректного отчёта. Запустите python -m krag.evaluate из каталога проекта."
                )
            )

    def docs(self, s):
        self.ws = s
        path = "/spaces/" + s["id"]

        def remove(doc):
            from PySide6.QtWidgets import QMessageBox

            confirm = QMessageBox(self)
            confirm.setWindowTitle("Удаление документа")
            confirm.setTextFormat(Qt.PlainText)
            confirm.setText(
                f"Удалить «{doc['name']}» из пространства «{s['name']}»?\n\nКопия PDF и фрагменты в индексе будут удалены. Исходный файл и история чата останутся."
            )
            yes = confirm.addButton("Удалить", QMessageBox.DestructiveRole)
            cancel = confirm.addButton("Отмена", QMessageBox.RejectRole)
            confirm.setDefaultButton(cancel)
            confirm.exec()
            if confirm.clickedButton() == yes:
                self.request(
                    path + "/documents/" + doc["id"],
                    lambda _: self.docs(s),
                    delete=True,
                    message="Удаление документа…",
                )

        def rebuild():
            opts = {"chunk_size": size.value(), "overlap": overlap.value()}
            if opts["overlap"] >= opts["chunk_size"]:
                self.status.setText("Перекрытие должно быть меньше размера фрагмента")
                return

            def finish(result):
                s.update(opts)
                self.docs(s)

            self.request(
                path + "/reindex",
                finish,
                opts,
                message="Сборка и проверка нового индекса…",
            )

        size = QSpinBox()
        overlap = QSpinBox()
        size.setRange(1, 126)
        overlap.setRange(0, 125)
        size.setValue(s["chunk_size"])
        overlap.setValue(s["overlap"])

        def show(items):
            box = self.page()
            box.addWidget(label(s["name"], "title"))
            for d in items:
                status = {
                    "ready": "Готово",
                    "indexing": "Индексация",
                    "failed": "Ошибка",
                }.get(d["status"])
                row = QHBoxLayout()
                row.addWidget(label(d["name"] + "   ·   " + status), 1)
                row.addWidget(button("Удалить", lambda d=d: remove(d)))
                box.addLayout(row)
            if any(d["status"] == "ready" for d in items):
                panel, content = card()
                content.addWidget(label("Параметры индекса", "title"))
                fields = QFormLayout()
                fields.addRow("Размер фрагмента в токенах", size)
                fields.addRow("Перекрытие", overlap)
                content.addLayout(fields)
                content.addWidget(button("Перестроить индекс", rebuild))
                box.addWidget(panel)
            box.addWidget(button("Добавить PDF", lambda: self.upload(s), True))
            box.addWidget(button("Открыть чат", lambda: self.chat(s)))

        self.request("/spaces/" + s["id"] + "/documents", show)

    def upload(self, s, paths=None):
        self.ws = s
        if paths is None:
            paths = QFileDialog.getOpenFileNames(self, "Документы", "", "PDF (*.pdf)")[
                0
            ]
        if not paths:
            return self.docs(s)
        self.request(
            "/spaces/" + s["id"] + "/documents",
            lambda _: self.upload(s, paths[1:]),
            file=paths[0],
            message=f"Индексация · {Path(paths[0]).name} · осталось файлов: {len(paths)}",
        )

    def playground(self, s, question="", mode=0, result=None):
        box = self.page()
        header = QHBoxLayout()
        header.addWidget(label("Проверка поиска   /   " + s["name"], "title"), 1)
        header.addWidget(button("К чату", lambda: self.chat(s)))
        box.addLayout(header)
        panel, controls = card()
        box.addWidget(panel)
        line = QLineEdit(question)
        line.setPlaceholderText("Введите вопрос по документам")
        controls.addWidget(line)
        row = QHBoxLayout()
        controls.addLayout(row)
        choice = QComboBox()
        choice.addItems(["Dense", "Hybrid · BM25 + RRF", "Hybrid + Rerank · mMARCO"])
        choice.setCurrentIndex(mode)
        row.addWidget(choice)
        row.addWidget(label("Без генерации и записи в историю", "muted"), 1)

        def run():
            q = line.text().strip()
            i = choice.currentIndex()
            if q:
                self.request(
                    "/spaces/" + s["id"] + "/playground",
                    lambda r: self.playground(s, q, i, r),
                    {"question": q, "strategy": ["dense", "hybrid", "rerank"][i]},
                    message="Поиск фрагментов…",
                )

        row.addWidget(button("Проверить", run, True))
        line.returnPressed.connect(run)
        line.setFocus()
        if result is None:
            return
        names = dict(
            embedding="Векторизация",
            dense="Dense",
            hybrid="BM25 + RRF",
            rerank="Ранжирование",
            context="Контекст",
            total="Всего",
        )
        box.addWidget(label(choice.currentText() + "   ·   " + question))
        box.addWidget(
            label(
                "     ".join(f"{names[k]}  {v:g} мс" for k, v in result["ms"].items()),
                "muted",
            )
        )
        prompt = label(result["system"] + "\n\n" + result["prompt"])
        prompt.hide()
        box.addWidget(
            button(
                f"Промпт   ·   фрагментов в контексте: {len(result['sources'])}",
                lambda: prompt.setVisible(not prompt.isVisible()),
            )
        )
        box.addWidget(prompt)
        if not result["candidates"]:
            box.addWidget(
                label("Нет доступных фрагментов. Добавьте PDF с текстовым слоем.")
            )
        for rank, src in enumerate(result["candidates"], 1):
            widget, body = card()
            box.addWidget(widget)
            info = QHBoxLayout()
            body.addLayout(info)
            tag = (
                f"В контексте [{src['citation']}]"
                if "citation" in src
                else "Вне контекста"
            )
            info.addWidget(
                label(
                    f"{rank}.  {src['name']}   ·   фрагмент {src['number']}   ·   {src['tokens']} ток.   ·   {tag}"
                ),
                1,
            )
            info.addWidget(
                button(
                    f"Стр. {src['page']}",
                    lambda src=src: self.request(src["url"], self.preview),
                )
            )
            body.addWidget(label(src["text"]))
            body.addWidget(
                label(
                    "     ".join(
                        f"{key.upper()}  {src[key]:.5f}"
                        for key in ["cosine", "bm25", "rrf", "rerank"]
                        if key in src
                    ),
                    "muted",
                )
            )

    def chat(self, s):
        path = "/spaces/" + s["id"]

        def show(messages):
            box = self.page()
            header = QHBoxLayout()
            header.addWidget(label(s["name"], "title"))
            header.addWidget(button("Проверка поиска", lambda: self.playground(s)))
            header.addWidget(button("Документы", lambda: self.docs(s)))
            box.addLayout(header)
            for item in messages:
                panel, b = card()
                b.addWidget(label(item["question"], "muted"))
                b.addWidget(label(item["answer"]))
                for i, src in enumerate(item["sources"], 1):
                    b.addWidget(
                        button(
                            f"{i}. {src['name']}   ·   стр. {src['page']}",
                            lambda src=src: self.request(src["url"], self.preview),
                        )
                    )
                box.addWidget(panel)
            if not messages:
                box.addWidget(
                    label("Задайте вопрос по документам пространства.", "muted")
                )
            answer = label("")
            box.addWidget(answer)
            line = QLineEdit()
            line.setPlaceholderText("Спросить Крега…")

            def send():
                if line.text().strip():
                    self.request(
                        path + "/ask?stream=true",
                        lambda _: self.chat(s),
                        {"question": line.text()},
                        delta=answer,
                        message="Крег готовит ответ…",
                    )

            line.returnPressed.connect(send)
            row = QHBoxLayout()
            row.addWidget(line)
            row.addWidget(button("Отправить", send, True))
            box.addLayout(row)
            line.setFocus()
            from PySide6.QtCore import QTimer

            QTimer.singleShot(0, self.bottom)
            self.bottom()

        self.request(path + "/messages", show)

    def bottom(self):
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def preview(self, data):
        dialog = QDialog(self)
        dialog.setWindowTitle("Страница источника")
        dialog.resize(720, 760)
        scroll = QScrollArea()
        pix = QPixmap()
        pix.loadFromData(data)
        image = QLabel()
        image.setPixmap(pix)
        scroll.setWidget(image)
        QVBoxLayout(dialog).addWidget(scroll)
        dialog.exec()
        dialog.deleteLater()

    def wizard(self):
        self.settings = QSettings("kRAG", "Desktop")
        self.draft = json.loads(self.settings.value("draft", "{}"))
        self.files = self.draft.pop("files", [])
        self.advanced = self.draft.pop("advanced", False)
        self.draft.setdefault(
            "embedding", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        self.draft.setdefault("chunk_size", 112)
        self.draft.setdefault("overlap", 16)
        self.request("/models", self.start)

    def start(self, models):
        self.installed = models
        self.step(0)

    def step(self, i):
        from .profile import SpaceProfile

        d = self.draft
        titles = [
            "Основная информация",
            "Языковая модель",
            "Векторизация",
            "Обработка документов",
            "Поиск и контекст",
            "Источники данных",
            "Подтверждение",
        ]
        seq = list(range(7)) if self.advanced else [0, 1, 5, 6]
        outer = self.page()
        outer.addSpacing(50)
        panel, box = card()
        outer.addWidget(panel)
        main = QHBoxLayout()
        box.addLayout(main)
        left = QVBoxLayout()
        main.addLayout(left, 4)
        left.addWidget(
            label(
                f"Создать пространство    /    {seq.index(i) + 1} из {len(seq)}",
                "muted",
            )
        )
        left.addWidget(label(titles[i], "title"))
        left.addWidget(label("Локально   ·   Универсальный", "muted"))
        left.addStretch()
        form = QFormLayout()
        form.setVerticalSpacing(16)
        main.addLayout(form, 6)

        def field(title, key, limit=None):
            value = d.get(key, SpaceProfile.model_fields[key].default)
            if limit:
                w = QSpinBox()
                w.setRange(0 if key == "overlap" else 1, limit)
                w.setValue(value)
                w.valueChanged.connect(lambda v: d.update({key: v}))
            else:
                w = QLineEdit(d.get(key, "") if key == "name" else value)
                w.textChanged.connect(lambda v: d.update({key: v}))
            form.addRow(title, w)

        if i == 0:
            mode = QComboBox()
            mode.addItems(["Простой", "Расширенный"])
            mode.setCurrentIndex(int(self.advanced))

            def change(idx):
                self.advanced = bool(idx)
                self.step(0)

            mode.currentIndexChanged.connect(change)
            form.addRow("Режим", mode)
            field("Название", "name")
            field("Описание", "description")
            if self.advanced:
                field("Системный промпт", "prompt")
        if i == 1:
            w = QComboBox()
            w.addItems(self.installed)
            w.setCurrentText(d.get("model", "qwen3:8b"))
            d["model"] = w.currentText()
            w.currentTextChanged.connect(lambda v: d.update(model=v))
            form.addRow("Ollama", w)
            form.addRow(
                button(
                    "Обновить список",
                    lambda: self.request(
                        "/models",
                        lambda items: (setattr(self, "installed", items), self.step(1)),
                    ),
                )
            )
            if self.advanced:
                field("Окно контекста", "context", 32768)
                field("Лимит ответа", "answer", 16384)
                field("Top-K генерации", "generation_k", 500)
        if i == 2:
            form.addRow(label(d["embedding"]))
            form.addRow(label("Qdrant Local   ·   Cosine   ·   Авто", "muted"))
            field("Размер пакета", "batch", 128)
        if i == 3:
            form.addRow(label("Recursive   ·   токены"))
            field("Размер фрагмента", "chunk_size", 126)
            field("Перекрытие", "overlap", 125)
        if i == 4:
            form.addRow(label("Dense   ·   по базе знаний"))
            field("Top-K поиска", "search_k", 100)
            field("Итоговый Top-N", "top_n", 100)
        if i == 5:

            def add():
                paths = QFileDialog.getOpenFileNames(
                    self, "Документы", "", "PDF (*.pdf)"
                )[0]
                self.files = list(dict.fromkeys(self.files + paths))
                self.step(5)

            form.addRow(button("Добавить PDF", add))
            for path in self.files:
                form.addRow(
                    label(Path(path).name),
                    button(
                        "Убрать",
                        lambda path=path: (self.files.remove(path), self.step(5)),
                    ),
                )
        if i == 6:
            p = SpaceProfile(**d)
            for k, description in enumerate(
                [
                    p.name,
                    p.model,
                    "MiniLM   ·   Qdrant Local",
                    f"Recursive   ·   {p.chunk_size} / {p.overlap}",
                    f"Dense   ·   {p.search_k} → {p.top_n}",
                    f"PDF   ·   {len(self.files)}",
                ]
            ):
                if k in seq:
                    form.addRow(button(description, lambda k=k: self.step(k)))
                else:
                    form.addRow(label(description, "muted"))
        box.addSpacing(48)
        row = QHBoxLayout()
        box.addLayout(row)
        row.addWidget(
            button(
                "Назад", lambda: self.step(seq[seq.index(i) - 1]) if i else self.home()
            )
        )
        row.addStretch()

        def save():
            self.settings.setValue(
                "draft", json.dumps(dict(d, files=self.files, advanced=self.advanced))
            )
            self.status.setText("Черновик сохранён на этом компьютере")

        def created(result):
            self.settings.remove("draft")
            self.upload(dict(d, id=result["id"]), self.files)

        def advance():
            if not d.get("name", "").strip():
                self.status.setText("Введите название пространства")
                return
            if i >= 1:
                if not d.get("model"):
                    self.status.setText("Установите локальную модель Ollama")
                    return
                try:
                    SpaceProfile(**d)
                except ValueError as e:
                    self.status.setText(e.errors()[0]["msg"])
                    return
            if i == 6:
                self.request(
                    "/spaces", created, d, message="Загрузка локальной модели…"
                )
            else:
                self.step(seq[seq.index(i) + 1])

        row.addWidget(button("Сохранить черновик", save))
        row.addWidget(
            button("Создать пространство" if i == 6 else "Далее", advance, True)
        )


def main():
    app = QApplication(sys.argv)
    win = Window()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
