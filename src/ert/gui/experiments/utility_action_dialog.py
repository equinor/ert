from __future__ import annotations

from collections.abc import Callable
from typing import override

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QMovie
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

_SPINNER_SIZE = 64


class UtilityActionDialog(QDialog):
    """Modal progress dialog shown while a utility action runs.

    The dialog can only be closed by :meth:`accept`. With ``cancel`` it has
    a cancel button that calls it after confirmation.
    """

    def __init__(
        self,
        title: str,
        description: str,
        cancel: Callable[[], None] | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._cancel = cancel
        self.setWindowTitle(title)
        self.setModal(True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        self.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)

        spinner = QMovie("img:loading.gif", parent=self)
        spinner.setSpeed(60)
        spinner.setScaledSize(QSize(_SPINNER_SIZE, _SPINNER_SIZE))
        spinner.start()
        spinner_label = QLabel()
        spinner_label.setFixedSize(QSize(_SPINNER_SIZE, _SPINNER_SIZE))
        spinner_label.setMovie(spinner)

        progress_layout = QHBoxLayout()
        progress_layout.addWidget(spinner_label)
        progress_layout.addWidget(QLabel(description), 0, Qt.AlignmentFlag.AlignBottom)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setVisible(cancel is not None)
        self.cancel_button.clicked.connect(self._confirm_cancel)
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        button_layout.addWidget(self.cancel_button)

        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        layout.addLayout(progress_layout)
        layout.addStretch()
        layout.addLayout(button_layout)

    def _confirm_cancel(self) -> None:
        confirm_box = QMessageBox(
            QMessageBox.Icon.Question,
            "Confirm cancel",
            f"Are you sure you want to cancel '{self.windowTitle()}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            self,
        )
        confirm_box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        yes_button = confirm_box.button(QMessageBox.StandardButton.Yes)
        assert yes_button is not None
        yes_button.clicked.connect(self._cancel_confirmed)
        confirm_box.open()

    def _cancel_confirmed(self) -> None:
        assert self._cancel is not None
        self._cancel()
        self.cancel_button.setEnabled(False)

    @override
    def reject(self) -> None:
        """Ignore escape, as the action decides when the dialog closes."""
