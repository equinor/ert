from abc import abstractmethod

from pydantic import BaseModel


class AuthProvider(BaseModel):
    """Base class for auth provider plugins.

    Covers the login and logout run by ``ert auth login`` and
    ``ert auth logout``.
    """

    @abstractmethod
    def login(self) -> None:
        """Log in if not already logged in.

        Must be safe to call repeatedly. If the user is already logged in,
        for example through a valid cached login, return without prompting.
        Otherwise, start an interactive flow, for example through a browser.
        """

    @abstractmethod
    def logout(self) -> None:
        """Log out, for example by clearing cached tokens."""
