"""Application entry point.

Responsibilities:
    - Register QApplication org/app names so QSettings has a stable key
    - Enable high-DPI rendering (Qt6 does most of it automatically, but we
      explicitly set the rounding policy for fractional scaling)
    - Load the dark QSS theme
    - Construct MainWindow, show it, run the event loop

Run with:
    python -m app.main
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QApplication

from app.main_window import MainWindow


APP_ORG = "sam2-tracker"
APP_NAME = "SAM2 Universal Tracker"
APP_VERSION = "0.1.0"


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _load_stylesheet(app: QApplication) -> None:
    """Load assets/style.qss if present. Missing file is non-fatal."""
    here = Path(__file__).resolve().parent.parent
    qss_path = here / "assets" / "style.qss"
    if not qss_path.exists():
        logging.getLogger(__name__).warning("Stylesheet not found at %s", qss_path)
        return
    try:
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))
    except OSError as exc:
        logging.getLogger(__name__).warning("Could not load stylesheet: %s", exc)


def main(argv: list[str] | None = None) -> int:
    _setup_logging()

    # High-DPI: round fractional factors up for sharper pixels.
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(argv if argv is not None else sys.argv)
    app.setOrganizationName(APP_ORG)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setStyle("Fusion")

    _load_stylesheet(app)

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
