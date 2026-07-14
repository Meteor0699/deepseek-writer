from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from .main_window import MainWindow, default_studio_root


def main() -> int:
    if "--smoke-test" in sys.argv:
        return 0
    application = QApplication.instance() or QApplication(sys.argv)
    application.setApplicationName("DeepSeek Writer Studio")
    application.setOrganizationName("DeepSeek Writer")
    root = default_studio_root()
    window = MainWindow(root / "projects", root / "exports")
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
