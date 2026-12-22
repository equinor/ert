import logging
import sys
from argparse import Namespace
from pathlib import Path
from typing import override
from unittest import mock
from unittest.mock import MagicMock

import filelock
import pytest

import ert.__main__ as main
from ert import (
    AuthProvider,
    AuthProviderConfigError,
    AuthProviderError,
    AuthProviderLoginRequiredError,
)
from ert.cli.main import ErtCliError
from ert.plugins import ErtPluginManager, ErtRuntimePlugins, get_site_plugins, plugin


@pytest.mark.usefixtures("use_tmpdir")
@pytest.mark.parametrize("command", ["login", "logout"])
def test_that_ert_auth_command_without_auth_provider_exits_with_message(
    monkeypatch, command
):
    monkeypatch.setattr(logging.config, "dictConfig", MagicMock())
    monkeypatch.setattr(main, "get_site_plugins", ErtRuntimePlugins)
    monkeypatch.setattr(sys, "argv", ["ert", "auth", command])
    with pytest.raises(SystemExit, match="No auth provider is installed"):
        main.main()


@pytest.mark.usefixtures("use_tmpdir")
def test_that_ert_exits_with_auth_provider_hook_error_without_traceback(
    monkeypatch, caplog
):
    message = "Authentication configuration is missing"

    class MisconfiguredAuthPlugin:
        @staticmethod
        @plugin(name="misconfigured-auth")
        def auth_provider() -> type[AuthProvider]:
            raise AuthProviderConfigError(message)

    plugin_manager = ErtPluginManager(plugins=[MisconfiguredAuthPlugin])
    monkeypatch.setattr(logging.config, "dictConfig", MagicMock())
    monkeypatch.setattr(
        main, "get_site_plugins", lambda: get_site_plugins(plugin_manager)
    )
    monkeypatch.setattr(sys, "argv", ["ert", "auth", "login"])

    with caplog.at_level(logging.DEBUG), pytest.raises(SystemExit) as exc_info:
        main.main()

    assert exc_info.value.code == message
    assert "ERT crashed unexpectedly" not in caplog.text
    assert "Traceback" not in caplog.text


@pytest.mark.usefixtures("use_tmpdir")
@pytest.mark.parametrize("command", ["login", "logout"])
def test_that_ert_auth_command_calls_the_matching_auth_provider_method(
    monkeypatch, command
):
    calls: list[str] = []

    class RecordingAuthProvider(AuthProvider):
        @override
        def login(self) -> None:
            calls.append("login")

        @override
        def logout(self) -> None:
            calls.append("logout")

        @override
        def is_logged_in(self) -> bool:
            return True

    monkeypatch.setattr(logging.config, "dictConfig", MagicMock())
    monkeypatch.setattr(
        main,
        "get_site_plugins",
        lambda: ErtRuntimePlugins(auth_provider=RecordingAuthProvider),
    )
    monkeypatch.setattr(sys, "argv", ["ert", "auth", command])
    main.main()
    assert calls == [command]


@pytest.mark.parametrize(
    ("command", "error", "message"),
    [
        ("login", RuntimeError("boom"), "Login with FailingAuthProvider failed: boom"),
        (
            "login",
            RuntimeError(),
            "Login with FailingAuthProvider failed: RuntimeError",
        ),
        ("login", KeyboardInterrupt(), "Login cancelled"),
        (
            "logout",
            RuntimeError("boom"),
            "Logout with FailingAuthProvider failed: boom",
        ),
        ("logout", KeyboardInterrupt(), "Logout cancelled"),
    ],
)
def test_that_ert_auth_command_turns_auth_provider_exceptions_into_cli_errors(
    command, error, message
):
    class FailingAuthProvider(AuthProvider):
        @override
        def login(self) -> None:
            raise error

        @override
        def logout(self) -> None:
            raise error

        @override
        def is_logged_in(self) -> bool:
            return False

    with pytest.raises(ErtCliError, match=message):
        main.run_auth_command(
            command, Namespace(), ErtRuntimePlugins(auth_provider=FailingAuthProvider)
        )


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (AuthProviderError("try later"), "try later"),
        (AuthProviderLoginRequiredError("log in first"), "log in first"),
        (AuthProviderLoginRequiredError(), "AuthProviderLoginRequiredError"),
    ],
)
def test_that_ert_auth_command_logs_auth_provider_errors_without_traceback(
    caplog, error, reason
):
    class FailingAuthProvider(AuthProvider):
        @override
        def login(self) -> None:
            raise error

        @override
        def logout(self) -> None:
            raise error

        @override
        def is_logged_in(self) -> bool:
            return False

    expected_message = f"Login with FailingAuthProvider failed: {reason}"
    with (
        caplog.at_level(logging.ERROR),
        pytest.raises(ErtCliError, match=expected_message),
    ):
        main.run_auth_command(
            "login", Namespace(), ErtRuntimePlugins(auth_provider=FailingAuthProvider)
        )
    assert expected_message in caplog.text
    assert "Traceback" not in caplog.text


def test_that_ert_auth_command_logs_unexpected_exceptions_with_traceback(caplog):
    class FailingAuthProvider(AuthProvider):
        @override
        def login(self) -> None:
            raise RuntimeError("boom")

        @override
        def logout(self) -> None:
            raise RuntimeError("boom")

        @override
        def is_logged_in(self) -> bool:
            return False

    with caplog.at_level(logging.ERROR), pytest.raises(ErtCliError):
        main.run_auth_command(
            "login", Namespace(), ErtRuntimePlugins(auth_provider=FailingAuthProvider)
        )
    assert "Traceback" in caplog.text


@pytest.mark.usefixtures("use_tmpdir")
def test_main_logging(
    monkeypatch, caplog, use_site_configurations_with_no_site_logging
):
    parser_mock = MagicMock()
    parser_mock.func.side_effect = ValueError("This is a test")
    monkeypatch.setattr(logging.config, "dictConfig", MagicMock())
    monkeypatch.setattr(main, "ert_parser", MagicMock(return_value=parser_mock))
    monkeypatch.setattr(sys, "argv", ["ert", "test_run", "config.ert"])
    with pytest.raises(
        SystemExit, match='ERT crashed unexpectedly with "This is a test"'
    ):
        main.main()
    assert 'ERT crashed unexpectedly with "This is a test"' in caplog.text
    assert "Traceback" in caplog.text


@pytest.mark.usefixtures("use_tmpdir")
def test_main_logging_argparse(monkeypatch, caplog):
    monkeypatch.setattr(logging.config, "dictConfig", MagicMock())
    monkeypatch.setattr(main, "valid_file", MagicMock(return_value=True))
    monkeypatch.setattr(main, "run_cli", MagicMock())
    monkeypatch.setattr(sys, "argv", ["ert", "test_run", "config.ert"])
    with caplog.at_level(logging.INFO):
        main.main()
    assert "mode='test_run'" in caplog.text


@pytest.mark.slow
@pytest.mark.usefixtures("copy_poly_case")
def test_storage_exception_is_not_unexpected_error(caplog, install_plugin):
    install_plugin(
        "zero_storage_lock_timeout",
        """
        from ert.storage import LocalStorage

        LocalStorage.LOCK_TIMEOUT = 0
        """,
        server_only=True,
    )
    caplog.set_level(logging.ERROR)
    Path("storage").mkdir()

    with (
        filelock.FileLock("storage/storage.lock"),
        mock.patch.object(sys, "argv", ["ert", "test_run", "poly.ert"]),
        pytest.raises(SystemExit) as exc_info,
    ):
        main.main()
    assert "ERT crashed unexpectedly" not in str(exc_info.value)
    assert "Traceback" not in str(exc_info.value)
    assert "Failed to open storage" in str(exc_info.value)
    assert "Not able to acquire lock" in str(exc_info.value)


def test_non_writable_log_directory_exits_with_message(monkeypatch, use_tmpdir):
    logs_dir = "logs_dir_without_write_access"
    Path(logs_dir).mkdir()
    Path(logs_dir).chmod(0o444)  # Read only access mode

    expected_exit_messages = [
        "Could not configure log handler for files.",
        "Check if you have write-access to the logs-directory",
        logs_dir,
    ]

    class ErtparserMock(MagicMock):
        logdir = logs_dir

    monkeypatch.setattr(main, "ert_parser", MagicMock(return_value=ErtparserMock()))

    with pytest.raises(SystemExit) as exc_info:
        main.main()
    assert all(
        expected_exit_message in str(exc_info)
        for expected_exit_message in expected_exit_messages
    )
