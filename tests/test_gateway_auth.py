"""
The runtime target must not be changeable by an anonymous caller.

Before this, `POST /__ids/config` with no credentials set the proxy target,
and the proxy forwards every header outside _HOP_BY_HOP. On a cloud VM that
combination is an open proxy pointed at the instance metadata service. See
findings.md section 20.
"""

import unittest
from unittest.mock import patch

import gateway

TOKEN = "s3cret-token"


class _GatewayAuthCase(unittest.TestCase):
    """Base: a gateway with a token set and one allowed origin."""

    token = TOKEN
    allowed = "http://app.test:3000"

    def setUp(self):
        for attr, value in (("CONFIG_TOKEN", self.token),
                            ("PROTECTED_URL", self.allowed)):
            p = patch.object(gateway, attr, value)
            p.start()
            self.addCleanup(p.stop)
        env = patch.dict("os.environ", {"IDS_ALLOWED_TARGETS": self.allowed})
        env.start()
        self.addCleanup(env.stop)
        cfg = patch.dict(gateway._config, protected_url=self.allowed)
        cfg.start()
        self.addCleanup(cfg.stop)
        self.client = gateway.app.test_client()

    def target(self):
        return gateway._config["protected_url"]


class AnonymousCallerTests(_GatewayAuthCase):
    def test_anonymous_post_cannot_change_the_target(self):
        r = self.client.post("/__ids/config",
                             data={"protected_url": "http://evil.test"})
        self.assertEqual(r.status_code, 403)
        self.assertEqual(self.target(), self.allowed)

    def test_wrong_token_cannot_change_the_target(self):
        r = self.client.post("/__ids/config",
                             data={"protected_url": "http://evil.test",
                                   "token": "not-the-token"})
        self.assertEqual(r.status_code, 403)
        self.assertEqual(self.target(), self.allowed)

    def test_config_page_is_browsable_but_discloses_nothing(self):
        r = self.client.get("/__ids/config")
        self.assertEqual(r.status_code, 200)
        self.assertNotIn(b"app.test", r.data)
        self.assertIn(b"hidden", r.data)

    def test_target_endpoint_requires_the_token(self):
        self.assertEqual(self.client.get("/__ids/target").status_code, 403)
        r = self.client.get("/__ids/target", headers={"X-IDS-Token": TOKEN})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["protected_url"], self.allowed)


class AuthorisedCallerTests(_GatewayAuthCase):
    def test_token_in_form_field_permits_an_allowed_target(self):
        r = self.client.post("/__ids/config",
                             data={"protected_url": self.allowed + "/",
                                   "token": TOKEN})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.target(), self.allowed)

    def test_token_in_header_permits_an_allowed_target(self):
        r = self.client.post("/__ids/config",
                             data={"protected_url": self.allowed},
                             headers={"X-IDS-Token": TOKEN})
        self.assertEqual(r.status_code, 200)

    def test_authorised_get_shows_the_target(self):
        r = self.client.get("/__ids/config", headers={"X-IDS-Token": TOKEN})
        self.assertIn(b"app.test", r.data)


class AllowlistTests(_GatewayAuthCase):
    def test_a_valid_token_still_cannot_reach_the_metadata_service(self):
        # The whole point of the second control: the token is the thing most
        # likely to leak, and this is the target that must stay unreachable.
        for url in ("http://metadata.google.internal/computeMetadata/v1/",
                    "http://169.254.169.254/",
                    "http://evil.test",
                    "file:///etc/passwd",
                    "not-a-url"):
            with self.subTest(url=url):
                r = self.client.post("/__ids/config",
                                     data={"protected_url": url, "token": TOKEN})
                self.assertEqual(r.status_code, 403)
                self.assertEqual(self.target(), self.allowed)

    def test_origin_comparison_ignores_path_and_case(self):
        r = self.client.post("/__ids/config",
                             data={"protected_url": "http://APP.test:3000/deep/path",
                                   "token": TOKEN})
        self.assertEqual(r.status_code, 200)

    def test_a_different_port_on_an_allowed_host_is_a_different_origin(self):
        r = self.client.post("/__ids/config",
                             data={"protected_url": "http://app.test:9999",
                                   "token": TOKEN})
        self.assertEqual(r.status_code, 403)


class NoTokenConfiguredTests(_GatewayAuthCase):
    """Default closed: an instance deployed without a token is not more open."""

    token = ""

    def test_retargeting_is_disabled_entirely(self):
        for data in ({"protected_url": "http://evil.test"},
                     {"protected_url": "http://evil.test", "token": ""},
                     {"protected_url": self.allowed}):
            with self.subTest(data=data):
                r = self.client.post("/__ids/config", data=data)
                self.assertEqual(r.status_code, 403)
                self.assertEqual(self.target(), self.allowed)

    def test_target_endpoint_is_closed_too(self):
        self.assertEqual(self.client.get("/__ids/target").status_code, 403)


class AllowlistDefaultTests(unittest.TestCase):
    def test_unset_allowlist_falls_back_to_the_startup_url_not_everything(self):
        with patch.object(gateway, "PROTECTED_URL", "https://app.test"):
            with patch.dict("os.environ", {}, clear=False):
                import os
                os.environ.pop("IDS_ALLOWED_TARGETS", None)
                self.assertEqual(gateway._allowed_origins(), {"https://app.test"})


if __name__ == "__main__":
    unittest.main()
