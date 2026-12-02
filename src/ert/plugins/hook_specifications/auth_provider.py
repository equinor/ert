from __future__ import annotations

from typing import TYPE_CHECKING, no_type_check

from ert.plugins.plugin_manager import hook_specification, single_implementation

if TYPE_CHECKING:
    from ert.config import AuthProvider
    from ert.plugins.plugin_response import PluginResponse


@no_type_check
@single_implementation
@hook_specification
def auth_provider() -> PluginResponse[type[AuthProvider]]:
    """Provide login and logout flows for an external authentication system.

    ``login`` must be safe to call repeatedly: it must return without
    prompting when the user is already logged in. On failure, raise an
    exception with a message that is meaningful to the user.

    The auth provider only handles login and logout. Ert does not
    pass it to other plugins, so plugins that call authenticated services
    must get their tokens from their own authentication library, for
    example by reading the token cache written during login.

    Only one implementation is allowed.

    :return: A subclass of :code:`ert.AuthProvider`.
    """
