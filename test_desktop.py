from PySide6.QtCore import QSettings
import threading
import time
import socket
import uvicorn
from PySide6.QtWidgets import QApplication, QPushButton, QLineEdit, QLabel, QComboBox
from PySide6.QtTest import QTest
from krag.desktop import Window
from krag.api import create_app


def test_desktop(tmp_path, monkeypatch):
    import krag.api as api

    monkeypatch.setattr(
        "krag.desktop.QSettings",
        lambda *_: QSettings(str(tmp_path / "test.ini"), QSettings.IniFormat),
    )

    monkeypatch.setattr(api, "installed_models", lambda: ["qwen3:8b"])

    class Model:
        max_seq_length = 128
        tokenizer = type(
            "Tokenizer", (), {"num_special_tokens_to_add": lambda self: 2}
        )()

        def get_embedding_dimension(self):
            return 384

        def encode_document(self, texts, **kwargs):
            import numpy as np

            return np.ones((len(texts), 384))

    monkeypatch.setattr(api, "encoder", lambda *a: Model())
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(create_app(tmp_path), log_level="error"))
    thread = threading.Thread(
        target=server.run, kwargs={"sockets": [sock]}, daemon=True
    )
    thread.start()
    try:
        for _ in range(500):
            if server.started:
                break
            time.sleep(0.01)
        win = Window("http://127.0.0.1:" + str(sock.getsockname()[1]))
        win.show()

        def wait():
            for _ in range(500):
                QTest.qWait(15)
                if win.isEnabled():
                    break
            assert win.isEnabled() and not win.retry.isVisible(), win.status.text()

        def click(text):
            wait()
            for _ in range(200):
                for w in win.findChildren(QPushButton):
                    if w.isVisible() and w.text() == text:
                        w.click()
                        wait()
                        return
                QTest.qWait(20)
            raise AssertionError(
                (
                    text,
                    win.status.text(),
                    [w.text() for w in win.findChildren(QPushButton)],
                )
            )

        click("+   Создать пространство")
        win.findChild(QComboBox).setCurrentIndex(1)
        win.scroll.widget().findChildren(QLineEdit)[0].setText("Orion")
        for _ in range(6):
            click("Далее")
        click("Создать пространство")
        import pymupdf
        from PySide6.QtWidgets import QMessageBox, QSpinBox
        from PySide6.QtCore import QTimer

        monkeypatch.setattr(api, "chunks", lambda text, *args: [(text, 1)])
        path = tmp_path / "test.pdf"
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((70, 70), "Orion")
            pdf.save(path)
        win.upload(win.ws, [str(path)])
        wait()
        win.scroll.widget().findChildren(QSpinBox)[0].setValue(96)
        click("Перестроить индекс")
        assert win.ws["chunk_size"] == 96

        def confirm():
            dialog = app.activeModalWidget()
            next(
                b
                for b in dialog.buttons()
                if dialog.buttonRole(b) == QMessageBox.DestructiveRole
            ).click()

        delete = next(
            b
            for b in win.scroll.widget().findChildren(QPushButton)
            if b.text() == "Удалить"
        )
        QTimer.singleShot(0, confirm)
        delete.click()
        wait()
        assert not win.scroll.widget().findChildren(QSpinBox)
        click("Открыть чат")
        win.scroll.widget().findChild(QLineEdit).setText("Привет")
        click("Отправить")
        assert any("Нет подтверждений" in w.text() for w in win.findChildren(QLabel))
        click("Пространства")
        click("Чат")
        click("Проверка поиска")
        win.scroll.widget().findChild(QLineEdit).setText("Орион")
        click("Проверить")
        assert any(
            "Нет доступных фрагментов" in w.text()
            for w in win.scroll.widget().findChildren(QLabel)
        )
        click("К чату")
        click("Оценка качества")
        click("Позиции эталонных страниц")
        assert any(
            "позиция" in w.text() and w.isVisible()
            for w in win.scroll.widget().findChildren(QLabel)
        )
        win.close()
    finally:
        server.should_exit = True
        thread.join(5)
