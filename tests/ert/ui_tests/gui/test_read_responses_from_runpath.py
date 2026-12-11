from ert.gui.ertwidgets import StringBox

from .conftest import get_child, select_read_responses_from_runpath


def test_that_read_responses_from_runpath_requires_valid_runpath_and_realizations(
    ensemble_experiment_has_run_no_failure, qtbot
):
    gui = ensemble_experiment_has_run_no_failure
    experiment_panel, panel = select_read_responses_from_runpath(qtbot, gui, "iter-0")
    run_button = experiment_panel.run_button

    runpath_edit = get_child(panel, StringBox, name="read_responses_runpath")
    assert runpath_edit.isEnabled()
    valid_runpath = runpath_edit.get_text
    assert "<IENS>" in valid_runpath
    assert "iter-0" in valid_runpath
    assert run_button.isEnabled()

    active_realizations = panel._active_realizations_field
    valid_realizations = active_realizations.get_text
    ensemble_size = panel._ensemble_selector.selected_ensemble.ensemble_size
    active_realizations.setText(f"0-{ensemble_size + 1}")
    assert not run_button.isEnabled()
    active_realizations.setText(valid_realizations)
    assert run_button.isEnabled()

    runpath_edit.setText(valid_runpath.replace("<IENS>", "<IES>"))
    assert not run_button.isEnabled()
    runpath_edit.setText(valid_runpath)
    assert run_button.isEnabled()
