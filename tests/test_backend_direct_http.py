import pytest

from jephos.backend.direct_http import DirectHttpBackend


def test_direct_http_backend_requires_an_api_key(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        DirectHttpBackend()


def test_direct_http_backend_accepts_an_explicit_key(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    backend = DirectHttpBackend(api_key="explicit-key")
    assert backend._api_key == "explicit-key"
