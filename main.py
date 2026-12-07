"""BOOM BOOM MAKER - Hardstyle / Rawstyle / Uptempo / Hardcore kick studio.

Run from source:  python main.py
"""
import sys

from PySide6.QtWidgets import QApplication

from ui.main_window import MainWindow
from ui.theme import STYLESHEET


def main() -> int:
    if sys.platform == "win32":
        try:  # gives the taskbar its own identity instead of "python.exe"
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("BoomBoomMaker.Studio")
        except Exception:  # noqa: BLE001
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("BOOM BOOM MAKER")
    app.setStyleSheet(STYLESHEET)
    window = MainWindow()
    app.aboutToQuit.connect(window.engine.close)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
