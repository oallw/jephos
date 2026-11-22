import pytest

from jephos.backend.base import FatalBackendError, RetryableError
from jephos.backend.direct_http import DirectHttpBackend
from jephos.schema import NoulA, NoulQ


def test_direct_http_backend_requires_an_api_key(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        DirectHttpBackend()


def test_direct_http_backend_accepts_an_explicit_key(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    backend = DirectHttpBackend(api_key="explicit-key")
    assert backend._api_key == "explicit-key"


def test_vendor_preset_sets_url_key_variable_and_requires_a_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    with pytest.raises(ValueError, match="no default model"):
        DirectHttpBackend(vendor="openrouter")

    backend = DirectHttpBackend(vendor="openrouter", model="typesafe/jev-1.14")

    assert backend._url == "https://openrouter.ai/api/alpha/decisions"
    assert backend._api_key == "or-key"
    assert backend._model == "typesafe/jev-1.14"


def test_typesafe_is_the_default_vendor_pinned_to_an_exact_model(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-key")

    backend = DirectHttpBackend()

    assert backend._url == "https://api.typesafe.ai/v1/systemone"
    assert backend._model == "jev-1.14.0"


def test_url_parts_and_key_variable_can_be_overridden(monkeypatch):
    monkeypatch.setenv("MY_KEY", "k")

    backend = DirectHttpBackend(base_url="https://example.test/", path="/decide", api_key_env="MY_KEY")

    assert backend._url == "https://example.test/decide"
    assert backend._api_key == "k"


def test_an_unknown_vendor_is_rejected():
    with pytest.raises(ValueError, match="unknown vendor"):
        DirectHttpBackend(vendor="nope", api_key="k")


def _ask_with(monkeypatch, status, payload, retry_after=None):
    import anyio

    backend = DirectHttpBackend(api_key="k")
    monkeypatch.setattr(backend, "_post", lambda body: (status, "req-1", retry_after, payload))
    return anyio.run(lambda: backend.ask("", {"a": NoulQ(instructions="q")}))


@pytest.mark.parametrize("status", [429, 500, 503, 529])
def test_rate_limit_and_server_errors_are_retryable_and_carry_retry_after(monkeypatch, status):
    with pytest.raises(RetryableError) as raised:
        _ask_with(monkeypatch, status, {"error": "slow down"}, retry_after=7.0)

    assert raised.value.retry_after == 7.0


@pytest.mark.parametrize("status", [401, 403])
def test_bad_credentials_are_fatal(monkeypatch, status):
    with pytest.raises(FatalBackendError):
        _ask_with(monkeypatch, status, {"error": "no"})


def test_a_bad_request_is_a_plain_error_so_the_runner_splits_the_pack(monkeypatch):
    with pytest.raises(RuntimeError, match="422"):
        _ask_with(monkeypatch, 422, {"error": "bad"})


def test_a_refusal_or_unknown_answer_is_left_out_and_cost_is_read(monkeypatch):
    payload = {
        "id": "gen-1",
        "model": "m",
        "answers": {"a": {"type": "noul", "noul": 0.25, "confidence": 0.5}, "b": {"type": "refusal"}},
        "usage": {"input_tokens": 10, "output_tokens": 0, "cost": 0.0001},
    }

    result = _ask_with(monkeypatch, 200, payload)

    assert result.answers == {"a": NoulA(noul=0.25)}
    assert result.cost == 0.0001
    assert result.request_id == "req-1"
