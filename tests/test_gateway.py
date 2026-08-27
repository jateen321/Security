"""Response forwarding must preserve the upstream representation."""

import gzip
import io
import unittest
import zlib
from unittest.mock import Mock, patch

import requests
from urllib3.exceptions import ProtocolError, ReadTimeoutError
from urllib3.response import HTTPResponse

import gateway


class GatewayResponseTests(unittest.TestCase):
    def setUp(self):
        config = patch.dict(gateway._config, protected_url="https://app.test")
        config.start()
        self.addCleanup(config.stop)
        self.client = gateway.app.test_client()
        post = patch.object(gateway, "_post_observation")
        self.post = post.start()
        self.addCleanup(post.stop)

    def response(self, body, encoding=None, status=200):
        response = requests.Response()
        response.status_code = status
        response.headers.update({
            "Content-Type": "text/html; charset=utf-8",
            "Content-Length": str(len(body)),
            "Connection": "keep-alive",
            "Transfer-Encoding": "chunked",
        })
        if encoding:
            response.headers["Content-Encoding"] = encoding
        response.raw = HTTPResponse(
            body=io.BytesIO(body), headers=response.headers,
            preload_content=False, decode_content=False,
        )
        return response

    def assert_forwarded(self, body, encoding=None, status=200):
        upstream = self.response(body, encoding, status)
        with patch.object(gateway.requests, "request", return_value=upstream) as send:
            with patch.object(upstream, "close", wraps=upstream.close) as close:
                result = self.client.get(
                    "/example?q=test", headers={"Accept-Encoding": "gzip, deflate, br, zstd"}
                )
                close.assert_called_once()
        self.assertEqual(result.status_code, status)
        self.assertEqual(result.data, body)
        self.assertEqual(result.headers.get("Content-Encoding"), encoding)
        self.assertEqual(result.headers["Content-Type"], "text/html; charset=utf-8")
        self.assertEqual(int(result.headers["Content-Length"]), len(body))
        self.assertNotIn("Transfer-Encoding", result.headers)
        self.assertNotIn("Connection", result.headers)
        self.assertTrue(send.call_args.kwargs["stream"])
        self.assertEqual(send.call_args.kwargs["headers"]["Accept-Encoding"],
                         "gzip, deflate, br, zstd")
        observed, meta = self.post.call_args.args
        self.assertEqual(observed["dst_bytes"], len(body))
        self.assertTrue(meta["upstream_ok"])
        self.assertEqual(meta["http_status"], status)

    def test_plain_html(self):
        self.assert_forwarded(b"<h1>Hello</h1>")

    def test_gzip_is_not_decoded_or_stripped(self):
        self.assert_forwarded(gzip.compress(b"<h1>Hello</h1>"), "gzip")

    def test_deflate_is_not_decoded_or_stripped(self):
        self.assert_forwarded(zlib.compress(b"<h1>Hello</h1>"), "deflate")

    def test_opaque_encodings_need_no_gateway_decoder(self):
        # Deliberately opaque fixtures: the proxy must not attempt decoding.
        for encoding in ("br", "zstd", "gzip, br"):
            with self.subTest(encoding=encoding):
                self.assert_forwarded(b"\x00\xffencoded-body", encoding)

    def test_empty_body(self):
        self.assert_forwarded(b"")

    def test_upstream_error_response_is_preserved(self):
        self.assert_forwarded(gzip.compress(b"Not found"), "gzip", status=404)

    def test_body_read_failures_return_502_and_close_response(self):
        for error in (ProtocolError("truncated body"),
                      ReadTimeoutError(None, "/", "timed out")):
            with self.subTest(error=type(error).__name__):
                upstream = self.response(b"")
                upstream.raw = Mock()
                upstream.raw.read.side_effect = error
                with patch.object(gateway.requests, "request", return_value=upstream):
                    result = self.client.get("/")
                self.assertEqual(result.status_code, 502)
                upstream.raw.close.assert_called_once()
                observed, meta = self.post.call_args.args
                self.assertFalse(meta["upstream_ok"])
                self.assertEqual(observed["dst_bytes"], 0)

    def test_connection_failure_returns_502(self):
        with patch.object(gateway.requests, "request",
                          side_effect=requests.ConnectionError("offline")):
            result = self.client.get("/")
        self.assertEqual(result.status_code, 502)
        self.assertFalse(self.post.call_args.args[1]["upstream_ok"])


if __name__ == "__main__":
    unittest.main()
