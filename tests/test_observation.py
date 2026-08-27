"""
Tests for observation intake and collector-side feature derivation.

The contract: a sender ships the nine facts it genuinely observed about one
connection, and the collector derives the nineteen windowed features from a
single shared view of the stream. These tests pin both halves — that bad
payloads are refused with a reason rather than zero-filled, and that one
shared window produces different (correct) counts than fragmented private
ones. See findings.md section 14.
"""

import unittest
from types import SimpleNamespace

import gateway

from feature_schema import DERIVED_FEATURES, LIVE_FEATURES, OBSERVED_FEATURES
from observation import FeatureAssembler, ObservationError, parse_observation


def _payload(**overrides):
    observed = {
        "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
        "src_bytes": 120, "dst_bytes": 900,
        "land": 0, "wrong_fragment": 0, "urgent": 0,
    }
    observed.update(overrides.pop("observed", {}))
    payload = {
        "src_ip": "10.0.0.1", "dst_ip": "10.0.0.2",
        "src_port": 44444, "dst_port": 80,
        "sensor": "web-01", "observed": observed,
    }
    payload.update(overrides)
    return payload


class ParseObservationTests(unittest.TestCase):
    def test_accepts_a_well_formed_payload(self):
        observed, meta = parse_observation(_payload())
        self.assertEqual(set(observed), set(OBSERVED_FEATURES))
        self.assertEqual(meta["sensor"], "web-01")
        self.assertEqual(meta["dst_port"], 80)

    def test_missing_observed_field_is_named_not_defaulted(self):
        payload = _payload()
        del payload["observed"]["flag"]
        with self.assertRaises(ObservationError) as ctx:
            parse_observation(payload)
        self.assertIn("flag", str(ctx.exception))

    def test_derived_fields_are_refused_not_ignored(self):
        """A sender cannot know these; accepting and discarding hides the bug."""
        payload = _payload()
        payload["observed"]["dst_host_count"] = 99
        with self.assertRaises(ObservationError) as ctx:
            parse_observation(payload)
        self.assertIn("dst_host_count", str(ctx.exception))

    def test_unknown_flag_and_protocol_are_rejected(self):
        with self.assertRaises(ObservationError):
            parse_observation(_payload(observed={"flag": "NOPE"}))
        with self.assertRaises(ObservationError):
            parse_observation(_payload(observed={"protocol_type": "carrier-pigeon"}))

    def test_unknown_service_is_allowed_through(self):
        """The abstention gate must see it; a 400 here would hide it."""
        observed, _ = parse_observation(_payload(observed={"service": "http_443s"}))
        self.assertEqual(observed["service"], "http_443s")

    def test_negative_byte_counts_are_rejected(self):
        with self.assertRaises(ObservationError):
            parse_observation(_payload(observed={"src_bytes": -1}))

    def test_non_object_payload_is_rejected(self):
        for bad in (None, [], "observation", 7):
            with self.assertRaises(ObservationError):
                parse_observation(bad)


class GatewayObservationTests(unittest.TestCase):
    def test_target_hostname_and_port_are_reported_separately(self):
        cases = [
            ("http://localhost:3000/api/health", "localhost", 3000, "http"),
            ("https://app.test:8443/", "app.test", 8443, "http_443s"),
            ("http://app.test/", "app.test", 80, "http"),
            ("https://app.test/", "app.test", 443, "http_443s"),
            ("http://[::1]:8000/", "::1", 8000, "http"),
        ]
        response = SimpleNamespace(content=b"ok", status_code=200)
        for target, host, port, service in cases:
            with self.subTest(target=target):
                with gateway.app.test_request_context("/api/health"):
                    observed, meta = gateway._build_observation(
                        target, gateway.request, response, 0.1, True
                    )
                self.assertEqual((meta["dst_ip"], meta["dst_port"]), (host, port))
                self.assertEqual(observed["service"], service)
                self.assertEqual(observed["dst_bytes"], 2)


class FeatureAssemblerTests(unittest.TestCase):
    def test_assembles_the_full_live_profile(self):
        observed, meta = parse_observation(_payload())
        features = FeatureAssembler().assemble(observed, meta)
        self.assertEqual(set(features), set(LIVE_FEATURES))

    def test_sender_supplied_values_are_preserved(self):
        observed, meta = parse_observation(_payload(observed={"src_bytes": 4242}))
        features = FeatureAssembler().assemble(observed, meta)
        self.assertEqual(features["src_bytes"], 4242)

    def test_derived_values_come_from_the_window_not_the_sender(self):
        assembler = FeatureAssembler()
        for _ in range(5):
            observed, meta = parse_observation(_payload())
            features = assembler.assemble(observed, meta)
        self.assertEqual(features["dst_host_count"], 5)
        for field in DERIVED_FEATURES:
            self.assertIn(field, features)

    def test_one_shared_window_beats_two_private_ones(self):
        """The defect in findings 14, pinned as a test."""
        shared = FeatureAssembler()
        for _ in range(60):
            observed, meta = parse_observation(_payload())
            shared_features = shared.assemble(observed, meta)

        a, b = FeatureAssembler(), FeatureAssembler()
        for i in range(60):
            observed, meta = parse_observation(_payload())
            split_features = (a if i % 2 == 0 else b).assemble(observed, meta)

        self.assertEqual(shared_features["dst_host_count"], 60)
        self.assertEqual(split_features["dst_host_count"], 30)

    def test_separate_hosts_do_not_share_a_count(self):
        assembler = FeatureAssembler()
        for _ in range(4):
            observed, meta = parse_observation(_payload(dst_ip="10.0.0.2"))
            first = assembler.assemble(observed, meta)
        observed, meta = parse_observation(_payload(dst_ip="10.0.0.3"))
        second = assembler.assemble(observed, meta)
        self.assertEqual(first["dst_host_count"], 4)
        self.assertEqual(second["dst_host_count"], 1)


if __name__ == "__main__":
    unittest.main()
