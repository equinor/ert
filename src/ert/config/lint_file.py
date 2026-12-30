from __future__ import annotations

from typing import TYPE_CHECKING

from .ert_config import ErtConfig
from .parsing import ConfigValidationError, ErrorInfo

if TYPE_CHECKING:
    from ert.plugins import ErtRuntimePlugins


def lint_file(file: str, runtime_plugins: ErtRuntimePlugins | None = None) -> None:
    def formatter(info: ErrorInfo) -> str:
        return ":".join(
            [
                str(key)
                for key in [
                    info.filename,
                    info.line,
                    info.column,
                    info.end_column,
                    info.message,
                ]
            ]
        )

    try:
        config_class = (
            ErtConfig.with_plugins(runtime_plugins) if runtime_plugins else ErtConfig
        )
        config_class.from_file(file)
        print("Found no errors")

    except ConfigValidationError as err:
        print("\n".join(m.replace("\n", " ") for m in err.messages(formatter)))
