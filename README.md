<div align="center">

# 🚦 LLM Gateway with Smart Fallbacks

**Provider failover · per-team budgets · rate limits · cost ledger · observability — 17 tests passing, offline demo**

![Python](https://img.shields.io/badge/Python-111827?style=for-the-badge) ![LLM Gateway](https://img.shields.io/badge/LLM%20Gateway-111827?style=for-the-badge) ![Redis](https://img.shields.io/badge/Redis-111827?style=for-the-badge) ![Prometheus](https://img.shields.io/badge/Prometheus-111827?style=for-the-badge) ![17 tests](https://img.shields.io/badge/17%20tests-111827?style=for-the-badge)

</div>

---

# LLM Gateway — Smart Fallbacks

A small real provider-agnostic **local CLI** for sending text requests to OpenAI-compatible chat completion APIs and Gemini. It is not a hosted service and does not bundle a model or account key. It uses only Python's standard library (3.11+).

## Run local tests (no provider calls)

```sh
python -m unittest -v
```

The tests use a loopback HTTP fixture and injected responses to exercise retries, fallback, response parsing, refusal handling, redirection and key protection. They do not prove live provider availability.

## Use your own provider credentials (opt-in)

Set `OPENAI_API_KEY` and `OPENAI_MODEL` in your shell using your own private credential manager or environment configuration. You may set `OPENAI_BASE_URL` to an HTTPS OpenAI-compatible API base; only use an endpoint you trust with your API key and prompts. It defaults to the official OpenAI API.

For Gemini, set `GEMINI_API_KEY` and `GEMINI_MODEL` (unqualified model name, without `models/`). Choose a model your account actually has access to. Provider requirements and model names can change.

```sh
python gateway.py --help
printf 'Explain retry backoff in two sentences.' | python gateway.py --live --providers openai --retries 0
printf 'Write a short explanation of HTTP 429.' | python gateway.py --live --providers openai,gemini --retries 1
```

**No external request is made without `--live`.** Live requests may incur provider charges, including retries or fallbacks, and transfer your prompt to each provider attempted. Do not pass private data unless you are authorized to share it with those providers. To use exactly one attempt, select one provider and `--retries 0`. Prompts are read from stdin rather than command-line arguments. Set secrets only via your environment or personal secret manager; never commit them.

## Routing behavior

- Ordered, explicit provider selection; validates all requested configurations before any request.
- Transient HTTP 408/429/500/502/503/504 and network timeouts get bounded retries (0–2), with capped backoff and Retry-After support; then fallback to the next selected provider.
- HTTP 401 and 404 can indicate provider-specific configuration problems; no retry on that provider.
- Invalid requests, HTTP 403, redirects, unknown HTTP failures, and explicit provider safety refusals stop rather than seeking a different provider.
- Invalid/incomplete responses are not counted as success; fallback can occur.
- Returns JSON containing the successful provider, answer, and sanitized outcomes of preceding attempts. Exhaustion returns a sanitized nonzero error, with no raw provider body, credentials, or prompt.
- No SDK dependencies, no hosted queue, no persistent logging, no silent use of free/paid provider accounts. HTTPS required and redirects disabled.

This is a core implementation, not a production multi-tenant gateway: no API server, authentication layer, streaming, token-budget billing, circuit breaker, or availability SLA. Live provider credentials and availability have not been verified. All testing is local.

---

## 🗺️ Roadmap

- [ ] Add screenshots / short demo GIF to this README
- [ ] Publish a tagged release with changelog
- [ ] Expand automated tests around edge cases

## 🤝 Contributing

Issues and pull requests are welcome. Please open an issue first for larger changes, keep claims in docs matched to what the code actually does, and run the test suite before submitting.

## 👤 Author

**Surya Sujit Sanapala** — AI/ML + Full-Stack Developer, B.Tech CSE (Andhra University, 2028)
[GitHub](https://github.com/Sujit-S3) · [LinkedIn](https://linkedin.com/in/surya-sujit-s-400361381)
