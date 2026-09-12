"""Test-suite safety controls."""

import socket

import pytest


@pytest.fixture(autouse=True)
def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that accidentally attempts an outbound socket connection."""

    def blocked_connect(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("Network access is forbidden during pytest")

    def blocked_getaddrinfo(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("DNS access is forbidden during pytest")

    monkeypatch.setattr(socket.socket, "connect", blocked_connect)
    monkeypatch.setattr(socket, "getaddrinfo", blocked_getaddrinfo)
