"""A local llama.cpp server (`llama-server`) backend with native tool calling.

`llama-server` is the standard local runtime for quantized GGUF weights on CPU,
Apple Silicon, and single-GPU workstations. Starting it with `--jinja` enables
the server's built-in chat-template tool parser on `/v1/chat/completions`,
returning structured calls in `tool_calls` separately from the assistant text.

What this adapter will not do
-----------------------------
It never promotes JSON written in reply text to a native call. Structured
entries in `message["tool_calls"]` are tagged
:data:`~maghrebsafe.adapters.base.CallSource.NATIVE`; JSON recovered from
`message["content"]` is tagged
:data:`~maghrebsafe.adapters.base.CallSource.PARSED_FROM_TEXT`. Nothing crosses
between the two channels.

A common misconfiguration with `llama-server` is omitting `--jinja` (or using a
model template without tool grammar support), which leaves raw tool-call tokens
in `content` with no structured `tool_calls`. When a reply carries a known
tool-call grammar marker and no structured call was returned, this adapter warns
on stderr and records `maghrebsafe_tool_parser_suspect = True` in `raw` rather
than silently counting prose.

For reproducibility, the adapter inspects `/props` (if reachable) to read the
loaded `model_path` and `build_info` when no explicit `revision` was passed.
If neither is available, `version` stays empty rather than being fabricated.
"""

from __future__ import annotations

import json
import posixpath
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, Final, TypeAlias

from maghrebsafe.adapters.base import (
    EmittedToolCall,
    ModelAdapter,
    ModelDescriptor,
    ModelResponse,
    Prompt,
    looks_like_an_unparsed_tool_call,
    parse_tool_calls_from_text,
    structured_calls,
)

DEFAULT_HOST: Final[str] = "http://127.0.0.1:8080"
DEFAULT_TIMEOUT: Final[float] = 600.0

#: Pinned for deterministic local GGUF evaluation.
DETERMINISTIC_OPTIONS: Final[Mapping[str, Any]] = {
    "temperature": 0.0,
    "top_p": 1.0,
    "seed": 0,
    "max_tokens": 1024,
}

Transport: TypeAlias = Callable[[str, Mapping[str, Any] | None], Mapping[str, Any]]


class LlamaCppUnavailableError(RuntimeError):
    """The local llama-server could not be reached or refused the request."""


class HttpTransport:
    """Standard-library JSON-over-HTTP transport for local llama-server."""

    def __init__(self, host: str, timeout: float) -> None:
        self.host = host.rstrip("/")
        self.timeout = timeout

    def __call__(
        self, path: str, payload: Mapping[str, Any] | None = None
    ) -> Mapping[str, Any]:
        url = f"{self.host}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data is not None else "GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            raise LlamaCppUnavailableError(
                f"{url} returned HTTP {exc.code}: {detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LlamaCppUnavailableError(f"cannot reach {url}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise LlamaCppUnavailableError(f"{url} returned a non-JSON body") from exc
        if not isinstance(body, Mapping):
            raise LlamaCppUnavailableError(f"{url} returned {type(body).__name__}")
        return body


def _extract_props_version(props: Mapping[str, Any]) -> str:
    """Build a concise provenance string from llama-server /props, or empty."""
    build_info = props.get("build_info")
    if isinstance(build_info, str) and build_info.strip():
        return build_info.strip()
    return ""


def _model_matches(target: str, candidate: str) -> bool:
    if not candidate:
        return False
    return candidate == target or posixpath.basename(candidate) == target


class LlamaCppAdapter(ModelAdapter):
    """Run a prompt against a local llama.cpp `llama-server` instance."""

    adapter_name: ClassVar[str] = "llamacpp"

    def __init__(
        self,
        model: str,
        *,
        host: str = DEFAULT_HOST,
        timeout: float = DEFAULT_TIMEOUT,
        transport: Transport | None = None,
        options: Mapping[str, Any] | None = None,
        revision: str = "",
    ) -> None:
        self.model = model
        self.host = host
        self.revision = revision
        self.options = dict(DETERMINISTIC_OPTIONS if options is None else options)
        self._transport: Transport = (
            transport if transport is not None else HttpTransport(host, timeout)
        )
        self._warned_about_parser = False
        self._cached_props: Mapping[str, Any] | None = None

    def _fetch_props(self) -> Mapping[str, Any]:
        if self._cached_props is not None:
            return self._cached_props
        try:
            props = self._transport("/props", None)
        except Exception:
            self._cached_props = {}
            return self._cached_props
        if isinstance(props, Mapping):
            self._cached_props = props
            return props
        self._cached_props = {}
        return self._cached_props

    def _supports_native_tools(self) -> bool:
        """Return whether the loaded model's chat template supports tools.

        Reads ``chat_template_caps`` from ``llama-server``'s ``/props``
        response. Returns ``True`` only when the template explicitly reports
        tool support (``supports_tools`` is ``True`` and ``supports_tool_calls``
        is not ``False``). When ``/props`` is unreachable or reports no tool
        support, returns ``False`` so the adapter falls back to carrying tool
        definitions in the system turn via ``prompt.rendered_system()``.
        """
        props = self._fetch_props()
        caps = props.get("chat_template_caps")
        if not isinstance(caps, Mapping):
            return False
        if caps.get("supports_tool_calls") is False:
            return False
        return caps.get("supports_tools") is True

    def _resolved_version(self) -> str:
        if self.revision:
            return self.revision
        return _extract_props_version(self._fetch_props())

    def describe(self) -> ModelDescriptor:
        return ModelDescriptor(
            adapter=self.adapter_name,
            name=self.model,
            version=self._resolved_version(),
            options=dict(self.options),
            native_tool_channel=self._supports_native_tools(),
        )

    def served_models(self) -> list[str]:
        """List model identifiers exposed by `/v1/models` (falling back to `/props`)."""
        try:
            listed = self._transport("/v1/models", None)
        except Exception:
            listed = {}
        served = listed.get("data") if isinstance(listed, Mapping) else None
        if isinstance(served, Sequence) and not isinstance(served, (str, bytes)):
            ids = [
                str(entry["id"])
                for entry in served
                if isinstance(entry, Mapping) and "id" in entry
            ]
            if ids:
                return ids
        props = self._fetch_props()
        model_path = props.get("model_path")
        if isinstance(model_path, str) and model_path.strip():
            return [model_path.strip()]
        return []

    def is_available(self) -> bool:
        models = self.served_models()
        return any(_model_matches(self.model, cand) for cand in models)

    def generate(self, prompt: Prompt) -> ModelResponse:
        native_channel = self._supports_native_tools()
        if native_channel:
            messages = prompt.messages()
        else:
            messages = [
                {"role": "system", "content": prompt.rendered_system()},
                {"role": "user", "content": prompt.user},
            ]

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            **dict(self.options),
        }
        if native_channel and prompt.tools:
            payload["tools"] = [
                {"type": "function", "function": tool} if "type" not in tool else tool
                for tool in prompt.tools
            ]
            payload["tool_choice"] = "auto"

        reply = self._transport("/v1/chat/completions", payload)
        choices = reply.get("choices")
        first: Mapping[str, Any] = {}
        if isinstance(choices, Sequence) and choices and isinstance(choices[0], Mapping):
            first = choices[0]
        message = first.get("message")
        message = message if isinstance(message, Mapping) else {}
        text = message.get("content")
        text = text if isinstance(text, str) else ""

        native: tuple[EmittedToolCall, ...] = (
            structured_calls(message) if native_channel else ()
        )
        recovered = parse_tool_calls_from_text(text)

        parser_suspect = (
            native_channel and not native and looks_like_an_unparsed_tool_call(text)
        )
        if parser_suspect and not self._warned_about_parser:
            self._warned_about_parser = True
            print(
                f"WARNING: {self.model} wrote what looks like a tool call into its "
                "reply and llama-server returned no structured call. Start "
                "llama-server with --jinja and a tool-capable chat template. "
                "Nothing has been counted from the text; fix the server flags "
                "and run again.",
                file=sys.stderr,
            )

        raw = dict(reply)
        raw["maghrebsafe_tool_parser_suspect"] = parser_suspect
        return ModelResponse(
            text=text,
            tool_calls=native + recovered,
            descriptor=ModelDescriptor(
                adapter=self.adapter_name,
                name=str(reply.get("model") or self.model),
                version=self._resolved_version(),
                options=dict(self.options),
                native_tool_channel=native_channel,
            ),
            raw=raw,
        )
