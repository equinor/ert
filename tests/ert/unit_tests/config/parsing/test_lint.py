from ert.config.lint_file import lint_file
from ert.plugins import get_site_plugins


def test_that_empty_file_yields_linting_error_on_num_realizations(tmp_path, capsys):
    file = tmp_path / "test_config.txt"
    file.write_text("", encoding="utf-8")

    lint_file(str(file))
    captured = capsys.readouterr()

    errors = captured.out.splitlines()
    assert len(errors) == 1

    error = errors[0]
    assert "NUM_REALIZATIONS must be set" in error
    assert len(error.split(":")) == 5


def test_that_lint_file_prints_when_no_errors(tmp_path, capsys):
    file = tmp_path / "test_config.txt"
    file.write_text("NUM_REALIZATIONS 10", encoding="utf-8")

    lint_file(str(file))
    captured = capsys.readouterr()

    assert captured.out.splitlines().count("Found no errors") == 1


def test_that_lint_file_accepts_hook_workflow_installed_by_site_plugins(
    tmp_path, capsys
):
    site_plugins = get_site_plugins()
    installed_job = next(iter(site_plugins.installed_workflow_jobs))
    (tmp_path / "my_workflow").write_text(f"{installed_job}\n", encoding="utf-8")
    file = tmp_path / "test_config.txt"
    file.write_text(
        "NUM_REALIZATIONS 10\n"
        "LOAD_WORKFLOW my_workflow MY_HOOK\n"
        "HOOK_WORKFLOW MY_HOOK PRE_SIMULATION\n",
        encoding="utf-8",
    )

    lint_file(str(file), site_plugins)

    assert capsys.readouterr().out.splitlines() == ["Found no errors"]
