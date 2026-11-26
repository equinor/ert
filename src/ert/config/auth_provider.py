from abc import abstractmethod

from pydantic import BaseModel


class AuthProvider(BaseModel):
    """Base class for auth provider plugins."""

    @abstractmethod
    def login(self) -> None:
        """Log in if not already logged in.

        Must be safe to call repeatedly, and must return without
        re-authenticating if a valid login already exists.
        """

    @abstractmethod
    def logout(self) -> None:
        """Log out, so that a later login must authenticate again."""

    @abstractmethod
    def is_logged_in(self) -> bool:
        """Whether the user currently has a valid login.

        Must not prompt the user or otherwise start an authentication flow.

        Returns:
            True if a valid login exists, False otherwise.
        """
