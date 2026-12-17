from unittest.mock import patch

from ert.plugins import ErtRuntimePlugins


def _runtime_plugins_with_no_queue_options(**kwargs):
    return ErtRuntimePlugins(**(kwargs | {"queue_options": None}))


def patch_site_config_with_no_queue_options():
    return patch(
        "ert.plugins.plugin_manager.ErtRuntimePlugins",
        _runtime_plugins_with_no_queue_options,
    )
