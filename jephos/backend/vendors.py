"""Connection presets for services that speak the System One wire format.

Several decision-model services accept the same request body
(`{model, state, questions}`) and differ only in base URL, route, credential
variable, and how a model is named. A preset bundles those so callers pick a
vendor by name instead of assembling four settings. Each vendor keeps its own
`<VENDOR>_API_KEY` variable, the convention every provider uses.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Vendor:
    base_url: str
    path: str
    api_key_env: str
    default_model: str | None
    request_id_header: str | None = None


VENDORS: dict[str, Vendor] = {
    "typesafe": Vendor(
        base_url="https://api.typesafe.ai",
        path="/v1/systemone",
        api_key_env="TYPESAFE_API_KEY",
        default_model="jev-1.14.0",
        request_id_header="x-typesafe-request-id",
    ),
    "subq": Vendor(
        base_url="https://api.subq.ai",
        path="/v1/systemone",
        api_key_env="SUBQ_API_KEY",
        default_model="subq-snap-1.3",
    ),
    # A gateway: model names are `<maker>/<model>`, e.g. `typesafe/jev-1.14`.
    "openrouter": Vendor(
        base_url="https://openrouter.ai",
        path="/api/alpha/decisions",
        api_key_env="OPENROUTER_API_KEY",
        default_model=None,
    ),
}
