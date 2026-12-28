import os
import socket
import threading
import time

os.environ["HF_HUB_OFFLINE"] = "1"

import uvicorn
from PySide6.QtWidgets import QApplication
from .desktop import Window


def main():
    app = QApplication([])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config("krag.api:app", access_log=False))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
        worker.start()
        try:
            while not server.started:
                if not worker.is_alive():
                    raise SystemExit(
                        "Не удалось запустить API. Проверьте, не занят ли каталог data."
                    )
                time.sleep(0.05)
            window = Window(f"http://127.0.0.1:{sock.getsockname()[1]}")
            window.show()
            return app.exec()
        finally:
            server.should_exit = True
            worker.join()


if __name__ == "__main__":
    raise SystemExit(main())
