"""
Who may post observations to the dashboard.

/ingest is the data path: what reaches it becomes rows, counts, and the
windowed features every later classification derives from. The dashboard binds
0.0.0.0, so on a public address an unguarded /ingest lets anyone push into the
shared window. See findings.md section 20.
"""

import unittest
from unittest.mock import patch

import app

TOKEN = "ingest-secret"


def _payload():
    return {
        "observed": {"duration": 0, "protocol_type": "tcp", "service": "http",
                     "flag": "SF", "src_bytes": 100, "dst_bytes": 200,
                     "land": 0, "wrong_fragment": 0, "urgent": 0},
        "src_ip": "10.0.0.5", "dst_ip": "10.0.0.9",
        "src_port": 50000, "dst_port": 80, "sensor": "test",
    }


class _IngestCase(unittest.TestCase):
    token = ""

    def setUp(self):
        p = patch.object(app, "INGEST_TOKEN", self.token)
        p.start()
        self.addCleanup(p.stop)
        # A stub classifier: these tests are about the gate, not the model.
        rec = patch.object(app, "classify_and_record",
                           return_value={"id": 1, "predicted_class": "Normal",
                                         "confidence": 0.99})
        rec.start()
        self.addCleanup(rec.stop)
        mdl = patch.dict(app.MODEL, {"nn": object()})
        mdl.start()
        self.addCleanup(mdl.stop)
        self.client = app.app.test_client()

    def post(self, remote_addr="127.0.0.1", headers=None):
        return self.client.post("/ingest", json=_payload(),
                                headers=headers or {},
                                environ_overrides={"REMOTE_ADDR": remote_addr})


class NoTokenConfiguredTests(_IngestCase):
    """Default is narrower, not shut: the local gateway must keep working."""

    def test_loopback_is_accepted(self):
        for addr in ("127.0.0.1", "::1"):
            with self.subTest(addr=addr):
                self.assertEqual(self.post(addr).status_code, 200)

    def test_a_remote_sender_is_refused(self):
        for addr in ("10.0.0.7", "203.0.113.9", "192.168.1.20"):
            with self.subTest(addr=addr):
                r = self.post(addr)
                self.assertEqual(r.status_code, 403)
                self.assertIn("IDS_INGEST_TOKEN", r.get_json()["error"])

    def test_a_forwarded_for_header_cannot_claim_loopback(self):
        # The client controls this header, so it must not be consulted.
        r = self.post("203.0.113.9",
                      headers={"X-Forwarded-For": "127.0.0.1",
                               "X-Real-IP": "127.0.0.1"})
        self.assertEqual(r.status_code, 403)


class TokenConfiguredTests(_IngestCase):
    token = TOKEN

    def test_a_valid_token_is_accepted_from_anywhere(self):
        r = self.post("203.0.113.9", headers={"X-IDS-Ingest-Token": TOKEN})
        self.assertEqual(r.status_code, 200)

    def test_a_wrong_or_missing_token_is_refused(self):
        for headers in ({}, {"X-IDS-Ingest-Token": ""},
                        {"X-IDS-Ingest-Token": "wrong"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.post("203.0.113.9", headers).status_code, 403)

    def test_loopback_does_not_bypass_a_configured_token(self):
        # Once a token is set it is the rule; being local is not a second key.
        self.assertEqual(self.post("127.0.0.1").status_code, 403)


class RefusalOrderTests(_IngestCase):
    def test_refusal_happens_before_the_payload_is_parsed(self):
        # An unauthorised sender must not be able to probe the observation
        # contract through validation error messages.
        r = self.client.post("/ingest", json={"observed": {"nonsense": True}},
                             environ_overrides={"REMOTE_ADDR": "203.0.113.9"})
        self.assertEqual(r.status_code, 403)
        self.assertNotIn("observed field", r.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
