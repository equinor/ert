from abc import abstractmethod

from pydantic import BaseModel


class AuthProviderError(Exception):
    """An auth provider operation failed.

    Auth providers should raise this, or a subclass, for failures that the
    user can act on. The message must be meaningful to the user.
    """


class AuthProviderConfigError(AuthProviderError):
    """The auth provider is not configured, e.g. a required setting is missing."""


class AuthProviderLoginRequiredError(AuthProviderError):
    """The user must log in interactively before the operation can succeed."""


class AuthProviderUnavailableError(AuthProviderError):
    """The authentication system could not be reached or is busy."""


class AuthProvider(BaseModel):
    """Base class for auth provider plugins.

    Methods may raise AuthProviderError, or a subclass, when
    authentication fails. Other exceptions are treated as unexpected errors.
    """

    @abstractmethod
    def login(self) -> None:
        """Log in if not already logged in.

        Must be safe to call repeatedly, and must return without
        re-authenticating if a valid login already exists.

        Raises:
            AuthProviderError: If logging in fails.
        """

    @abstractmethod
    def logout(self) -> None:
        """Log out, so that a later login must authenticate again.

        Raises:
            AuthProviderError: If logging out fails.
        """

    @abstractmethod
    def is_logged_in(self) -> bool:
        """Whether the user currently has a valid login.

        Must not prompt the user or otherwise start an authentication flow.

        Returns:
            True if a valid login exists, False otherwise.

        Raises:
            AuthProviderError: If the login status cannot be determined.
        """
