import contextlib
import io
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError

import gateway


def provider(name):
    return gateway.Provider(name, "private-test-token", "test-model",
                            "https://example.invalid/v1")


def success(name):
    if name == "openai":
        return {"choices": [{"finish_reason": "stop", "message": {"content": "answer"}}]}
    return {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "answer"}]}}]}


class RoutingTests(unittest.TestCase):
    def test_retry_same_provider_then_fallback(self):
        calls, sleeps = [], []
        def transport(url, payload, headers, timeout):
            calls.append(url)
            if "/chat/completions" in url:
                raise HTTPError(url, 429, "secret upstream detail", {"Retry-After": "2"}, None)
            self.assertEqual(headers["x-goog-api-key"], "private-test-token")
            self.assertNotIn("private-test-token", url)
            return success("gemini")
        response = gateway.route([provider("openai"), provider("gemini")], "prompt",
                                 retries=1, transport=transport, sleep=sleeps.append)
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleeps, [2.0])
        self.assertEqual(response["provider"], "gemini")
        self.assertEqual(response["text"], "answer")
        self.assertNotIn("private-test-token", repr(response))
        self.assertNotIn("secret upstream detail", repr(response))

    def test_auth_failure_falls_back_without_retry(self):
        calls = []
        def transport(url, payload, headers, timeout):
            calls.append(url)
            if "/chat/completions" in url:
                raise HTTPError(url, 401, "private response", {}, None)
            return success("gemini")
        result = gateway.route([provider("openai"), provider("gemini")], "prompt",
                               retries=2, transport=transport)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["attempts"][0]["outcome"], "upstream_configuration")

    def test_rejection_is_not_retried_or_forwarded(self):
        for code in (400, 403, 422, 302):
            calls = []
            def transport(url, payload, headers, timeout):
                calls.append(url)
                raise HTTPError(url, code, "secret", {}, None)
            with self.assertRaisesRegex(gateway.GatewayError, "request_rejected"):
                gateway.route([provider("openai"), provider("gemini")], "prompt",
                              transport=transport)
            self.assertEqual(len(calls), 1)

    def test_safety_refusal_is_not_forwarded(self):
        calls = []
        def transport(url, payload, headers, timeout):
            calls.append(url)
            return {"choices": [{"finish_reason": "content_filter", "message": {"content": None}}]}
        with self.assertRaisesRegex(gateway.GatewayError, "request_rejected"):
            gateway.route([provider("openai"), provider("gemini")], "prompt", transport=transport)
        self.assertEqual(len(calls), 1)

    def test_gemini_block_is_not_forwarded(self):
        calls = []
        def transport(url, payload, headers, timeout):
            calls.append(url)
            return {"promptFeedback": {"blockReason": "SAFETY"}}
        with self.assertRaisesRegex(gateway.GatewayError, "request_rejected"):
            gateway.route([provider("gemini"), provider("openai")], "prompt", transport=transport)
        self.assertEqual(len(calls), 1)

    def test_malformed_and_incomplete_not_reported_as_success(self):
        for result in ({}, {"choices": [{"finish_reason": "length", "message": {"content": "partial"}}]}):
            with self.assertRaisesRegex(gateway.GatewayError, "all_providers_failed"):
                gateway.route([provider("openai")], "prompt", transport=lambda *_: result)

    def test_exhausted_network_failure_is_sanitized(self):
        calls = []
        def transport(*args):
            calls.append(1)
            raise TimeoutError("secret details")
        with self.assertRaisesRegex(gateway.GatewayError, "^openai: all_providers_failed$"):
            gateway.route([provider("openai")], "prompt", retries=2,
                          transport=transport, sleep=lambda _: None)
        self.assertEqual(len(calls), 3)

    def test_non_integer_limits_are_rejected_before_any_call(self):
        for kwargs in ({"retries": 1.0}, {"retries": True}, {"retries": "1"},
                       {"timeout": True}, {"timeout": "15"}, {"timeout": float("nan")}):
            with self.assertRaisesRegex(ValueError, "retries must be"):
                gateway.route([provider("openai")], "prompt",
                              transport=lambda *_: self.fail(), **kwargs)

    def test_configuration_and_no_live_default(self):
        with self.assertRaisesRegex(ValueError, "configure OPENAI"):
            gateway.providers_from_environment("openai", {})
        with self.assertRaises(ValueError):
            gateway.Provider("openai", "key", "model", "http://example.invalid")
        with self.assertRaises(ValueError):
            gateway.route([provider("openai")], "", transport=lambda *_: self.fail())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            gateway.main([])


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.records = []
        records = self.records
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                records.append((self.path, body, self.headers.get("Authorization")))
                if self.path == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", "/unexpected")
                    self.end_headers()
                    return
                response = json.dumps(success("openai")).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)
            def log_message(self, *args):
                pass
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_real_http_fixture_roundtrip(self):
        # Only this test transport redirects the configured provider to a local
        # fixture; production uses the actual validated HTTPS URL.
        def transport(url, payload, headers, timeout):
            return gateway.http_transport(self.base + "/chat/completions", payload, headers, timeout)
        result = gateway.route([provider("openai")], "hello", transport=transport)
        self.assertEqual(result["text"], "answer")
        self.assertEqual(self.records[0][1]["messages"][0]["content"], "hello")
        self.assertEqual(self.records[0][2], "Bearer private-test-token")

    def test_redirect_never_forwards_credentials(self):
        with self.assertRaises(HTTPError) as error:
            gateway.http_transport(self.base + "/redirect", {}, {"Authorization": "Bearer test"}, 2)
        error.exception.close()
        self.assertEqual(error.exception.code, 302)
        self.assertEqual(len(self.records), 1)


if __name__ == "__main__":
    unittest.main()
