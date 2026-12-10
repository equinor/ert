import tempfile

from PyQt6 import QtCore
from pytestqt.qtbot import QtBot

from ert.gui.tools.file.file_dialog import FileDialog
from ert.gui.tools.file.file_update_worker import FileUpdateWorker


def test_file_dialog_default_keyclicks(qtbot: QtBot):
    FileDialog._init_thread = lambda self: None
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as tmp_file:
        dialog = FileDialog(tmp_file.name, "the_step", 0, 0, 0)
        assert dialog.windowTitle() == "the_step # 0 Realization: 0 Iteration: 0"
        qtbot.keyClick(dialog, QtCore.Qt.Key.Key_Return)
        assert dialog.isVisible()
        qtbot.keyClick(dialog, QtCore.Qt.Key.Key_Escape)
        assert not dialog.isVisible()


def test_that_file_dialog_replaces_bytes_that_are_not_valid_utf8(
    qtbot: QtBot, tmp_path, monkeypatch
):
    monkeypatch.setattr(FileDialog, "_init_thread", lambda self: None)
    log_file = tmp_path / "latin1.log"
    log_file.write_bytes("temperature: 20 \xb0C, \xc2 end\n".encode("latin-1"))
    dialog = FileDialog(str(log_file), "the_step", 0, 0, 0)
    worker = FileUpdateWorker(dialog._file)
    with qtbot.waitSignal(worker.read) as blocker:
        worker.setup()
    worker.stop()
    replacement_character = "\ufffd"
    assert blocker.args == [
        f"temperature: 20 {replacement_character}C, {replacement_character} end\n"
    ]
