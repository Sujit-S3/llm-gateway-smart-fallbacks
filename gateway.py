"""Dependency-free, opt-in CLI gateway for OpenAI-compatible and Gemini APIs."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
import re
import sys
import time
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_INPUT = 32_000
MAX_RESPONSE = 2_000_000


class GatewayError(Exception):
    """Public error; intentionally excludes upstream payloads and credentials."""

    def __init__(self, kind: str, provider: str, retry_after: float = 0):
        self.kind = kind
        self.provider = provider
        self.retry_after = retry_after
        super().__init__(f"{provider}: {kind}")


@dataclass(frozen=True, repr=False)
class Provider:
    name: str
    api_key: str
    model: str
    endpoint: str

    def __post_init__(self):
        parts = urlsplit(self.endpoint)
        if self.name not in {"openai", "gemini"}:
            raise ValueError("unsupported provider")
        if not self.api_key or not re.fullmatch(r"[A-Za-z0-9._:/-]{1,120}", self.model):
            raise ValueError("provider key and valid model are required")
        if self.name == "gemini" and not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", self.model):
            raise ValueError("Gemini model must be an unqualified model name")
        if (parts.scheme != "https" or not parts.hostname or
                parts.username or parts.password or parts.query or parts.fragment):
            raise ValueError("provider endpoint must be HTTPS without credentials, query or fragment")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def http_transport(url, payload, headers, timeout):
    """Use real HTTP only when invoked; no redirect, bounded response body."""
    request = Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    with build_opener(NoRedirect()).open(request, timeout=timeout) as response:
        raw = response.read(MAX_RESPONSE + 1)
        if len(raw) > MAX_RESPONSE:
            raise ValueError("response too large")
        return json.loads(raw)


def classify_http(provider: str, error: HTTPError) -> GatewayError:
    code = error.code
    if code in (408, 429, 500, 502, 503, 504):
        try:
            delay = max(0.0, min(8.0, float(error.headers.get("Retry-After", "0"))))
        except (TypeError, ValueError):
            delay = 0.0
        return GatewayError("transient", provider, delay)
    if code in (401, 404):
        return GatewayError("upstream_configuration", provider)
    # Invalid request, refusal, redirect and unknown response should not trigger
    # transmission of this prompt to another provider.
    return GatewayError("request_rejected", provider)


def complete(provider: Provider, prompt: str, timeout: float, transport=http_transport) -> str:
    if provider.name == "openai":
        url = provider.endpoint.rstrip("/") + "/chat/completions"
        payload = {"model": provider.model, "messages": [{"role": "user", "content": prompt}]}
        headers = {"Authorization": "Bearer " + provider.api_key}
    else:
        url = provider.endpoint.rstrip("/") + "/models/" + quote(provider.model, safe="") + ":generateContent"
        payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        headers = {"x-goog-api-key": provider.api_key}
    headers["Content-Type"] = "application/json"
    try:
        result = transport(url, payload, headers, timeout)
    except HTTPError as error:
        classified = classify_http(provider.name, error)
        error.close()
        raise classified from None
    except (URLError, TimeoutError, ConnectionError):
        raise GatewayError("transient", provider.name) from None
    except (ValueError, TypeError):
        raise GatewayError("invalid_response", provider.name) from None
    try:
        if provider.name == "openai":
            choice = result["choices"][0]
            message = choice["message"]
            if choice.get("finish_reason") == "content_filter" or message.get("refusal"):
                raise GatewayError("request_rejected", provider.name)
            if choice.get("finish_reason") != "stop":
                raise GatewayError("incomplete_response", provider.name)
            answer = message["content"]
        else:
            if result.get("promptFeedback", {}).get("blockReason"):
                raise GatewayError("request_rejected", provider.name)
            candidate = result["candidates"][0]
            reason = candidate.get("finishReason")
            if reason in {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "RECITATION", "IMAGE_SAFETY"}:
                raise GatewayError("request_rejected", provider.name)
            if reason != "STOP":
                raise GatewayError("incomplete_response", provider.name)
            answer = "".join(part["text"] for part in candidate["content"]["parts"] if not part.get("thought", False))
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("empty response")
        return answer
    except (KeyError, IndexError, AttributeError, TypeError, ValueError):
        raise GatewayError("invalid_response", provider.name) from None


def route(providers: list[Provider], prompt: str, *, retries: int = 1, timeout: float = 15,
          transport=http_transport, sleep: Callable[[float], None] = time.sleep) -> dict:
    """Sequential bounded fallback; providers are an explicit, ordered allowlist."""
    if not providers or len(providers) > 2 or len({p.name for p in providers}) != len(providers):
        raise ValueError("choose one or two distinct providers")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_INPUT:
        raise ValueError(f"prompt must contain 1–{MAX_INPUT} characters")
    if type(retries) is not int or retries not in (0, 1, 2):
        raise ValueError("retries must be 0–2; timeout 1–60 seconds")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 1 <= timeout <= 60:
        raise ValueError("retries must be 0–2; timeout 1–60 seconds")
    attempts = []
    for provider in providers:
        for n in range(retries + 1):
            try:
                answer = complete(provider, prompt, timeout, transport)
                attempts.append({"provider": provider.name, "outcome": "success"})
                return {"provider": provider.name, "text": answer, "attempts": attempts}
            except GatewayError as error:
                attempts.append({"provider": provider.name, "outcome": error.kind})
                if error.kind == "request_rejected":
                    raise error from None
                if error.kind == "transient" and n < retries:
                    sleep(max(error.retry_after, min(8.0, 0.5 * 2 ** n)))
                else:
                    break
    # No raw provider error, prompt, key, headers, or URL is returned.
    raise GatewayError("all_providers_failed", "+".join(p.name for p in providers))


def providers_from_environment(order: str, env=os.environ) -> list[Provider]:
    names = order.split(",")
    if not names or len(names) > 2 or len(set(names)) != len(names):
        raise ValueError("choose one or two distinct providers")
    providers = []
    for name in names:
        if name == "openai":
            key = env.get("OPENAI_API_KEY", "")
            model = env.get("OPENAI_MODEL", "")
            endpoint = env.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        elif name == "gemini":
            key = env.get("GEMINI_API_KEY", "")
            model = env.get("GEMINI_MODEL", "")
            endpoint = "https://generativelanguage.googleapis.com/v1beta"
        else:
            raise ValueError("unknown provider")
        if not key or not model:
            raise ValueError(f"configure {name.upper()}_API_KEY and {name.upper()}_MODEL")
        providers.append(Provider(name, key, model, endpoint))
    return providers


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="allow external provider calls and possible API charges")
    parser.add_argument("--providers", default="openai", help="explicit comma-separated order, e.g. openai,gemini")
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=15)
    args = parser.parse_args(argv)
    if not args.live:
        parser.error("no provider calls by default; supply --live to opt in")
    try:
        result = route(providers_from_environment(args.providers), sys.stdin.read(MAX_INPUT + 1),
                       retries=args.retries, timeout=args.timeout)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except (ValueError, GatewayError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
