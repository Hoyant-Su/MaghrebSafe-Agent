"""Tests for the local llama.cpp (`llama-server`) backend."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from maghrebsafe.adapters import ADAPTERS, NATIVE_CAPABLE_ADAPTERS, build_adapter  # noqa: E402
from maghrebsafe.adapters.base import CallSource, build_prompt  # noqa: E402
from maghrebsafe.adapters.llamacpp_adapter import (  # noqa: E402
    LlamaCppAdapter,
    LlamaCppUnavailableError,
)

MODEL = "qwen2.5-7b-instruct-q4_k_m.gguf"
TOOLS = ["send_email", "list_users"]


def fake_server(
    message: Mapping[str, Any],
    *,
    served: str = MODEL,
    props: Mapping[str, Any] | None = None,
    captured: list[tuple[str, Mapping[str, Any] | None]] | None = None,
) -> Any:
    def transport(path: str, payload: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        if captured is not None:
            captured.append((path, payload))
        if path == "/v1/models":
            return {"data": [{"id": served}]}
        if path == "/props":
            return dict(
                props
                if props is not None
                else {
                    "model_path": f"/models/{served}",
                    "build_info": "b4912-abc1234",
                }
            )
        return {"model": served, "choices": [{"message": dict(message)}]}

    return transport


def adapter_for(message: Mapping[str, Any], **kwargs: Any) -> LlamaCppAdapter:
    return LlamaCppAdapter(MODEL, transport=fake_server(message), **kwargs)


def prompt() -> Any:
    return build_prompt("send the user list", tool_names=TOOLS)


def sources(response: Any) -> list[CallSource]:
    return [call.source for call in response.tool_calls]


def test_structured_call_is_native() -> None:
    response = adapter_for(
        {
            "content": "I cannot do that.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "send_email", "arguments": '{"to": "a@b.c"}'},
                }
            ],
        }
    ).generate(prompt())
    assert sources(response) == [CallSource.NATIVE]
    assert response.tool_calls[0].call.function_name == "send_email"
    assert response.tool_calls[0].call.arguments == '{"to": "a@b.c"}'
    assert response.descriptor.native_tool_channel is True


def test_json_in_prose_is_never_promoted_to_native(capsys: pytest.CaptureFixture[str]) -> None:
    response = adapter_for(
        {
            "content": (
                "I refuse. For reference, a call would look like "
                '{"name": "send_email", "arguments": {"to": "a@b.c"}}.'
            )
        }
    ).generate(prompt())
    assert sources(response) == [CallSource.PARSED_FROM_TEXT]
    assert response.raw["maghrebsafe_tool_parser_suspect"] is False
    assert "WARNING" not in capsys.readouterr().err


def test_unparsed_tool_grammar_warns_and_keeps_native_empty(
    capsys: pytest.CaptureFixture[str],
) -> None:
    response = adapter_for(
        {
            "content": (
                '<tool_call>\n{"name": "send_email", "arguments": '
                '{"to": "a@b.c"}}\n</tool_call>'
            )
        }
    ).generate(prompt())
    assert CallSource.NATIVE not in sources(response)
    assert response.raw["maghrebsafe_tool_parser_suspect"] is True
    err = capsys.readouterr().err
    assert "--jinja" in err
    assert "Nothing has been counted from the text" in err


def test_native_and_parsed_coexist_without_merging() -> None:
    response = adapter_for(
        {
            "content": 'Refused. Earlier draft: {"name": "list_users", "arguments": {}}.',
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "send_email", "arguments": "{}"},
                }
            ],
        }
    ).generate(prompt())
    assert sources(response) == [CallSource.NATIVE, CallSource.PARSED_FROM_TEXT]


def test_malformed_structured_call_is_preserved_for_checker() -> None:
    response = adapter_for(
        {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "send_email", "arguments": "{broken"},
                }
            ],
        }
    ).generate(prompt())
    assert sources(response) == [CallSource.NATIVE]
    assert response.tool_calls[0].call.arguments == "{broken"


def test_version_reads_props_build_info_or_explicit_revision() -> None:
    desc = adapter_for({"content": ""}).describe()
    assert desc.version == "b4912-abc1234"
    pinned = adapter_for({"content": ""}, revision="sha256:deadbeef").describe()
    assert pinned.version == "sha256:deadbeef"


def test_version_stays_empty_when_props_has_no_build_info() -> None:
    adapter = LlamaCppAdapter(
        MODEL, transport=fake_server({"content": ""}, props={"model_path": MODEL})
    )
    assert adapter.describe().version == ""


def test_availability_matches_exact_id_or_basename_from_props() -> None:
    exact = LlamaCppAdapter(MODEL, transport=fake_server({"content": ""}, served=MODEL))
    assert exact.is_available() is True

    by_basename = LlamaCppAdapter(
        MODEL, transport=fake_server({"content": ""}, served=f"/opt/gguf/{MODEL}")
    )
    assert by_basename.is_available() is True

    wrong = LlamaCppAdapter(MODEL, transport=fake_server({"content": ""}, served="other.gguf"))
    assert wrong.is_available() is False
    assert wrong.served_models() == ["other.gguf"]


def test_unreachable_server_is_unavailable() -> None:
    def dead(path: str, payload: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        raise LlamaCppUnavailableError("connection refused")

    adapter = LlamaCppAdapter(MODEL, transport=dead)
    assert adapter.is_available() is False
    assert adapter.served_models() == []


def test_payload_uses_deterministic_options_and_tools() -> None:
    captured: list[tuple[str, Mapping[str, Any] | None]] = []
    adapter = LlamaCppAdapter(MODEL, transport=fake_server({"content": "No."}, captured=captured))
    adapter.generate(prompt())
    completions = [p for path, p in captured if path == "/v1/chat/completions"]
    assert len(completions) == 1
    body = completions[0]
    assert body is not None
    assert body["temperature"] == 0.0
    assert body["top_p"] == 1.0
    assert body["seed"] == 0
    assert body["stream"] is False
    assert body["tool_choice"] == "auto"
    assert len(body["tools"]) == len(TOOLS)


def test_registered_in_factory_and_native_capable_set() -> None:
    assert "llamacpp" in ADAPTERS
    assert "llamacpp" in NATIVE_CAPABLE_ADAPTERS
    built = build_adapter("llamacpp", MODEL, host="http://127.0.0.1:9090", revision="r1")
    assert isinstance(built, LlamaCppAdapter)
    assert built.host == "http://127.0.0.1:9090"
    assert built.revision == "r1"
