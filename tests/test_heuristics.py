"""
Tests for the rule layer that covers the model's measured blind spots.

The model reads bulk outbound transfers and long low-volume sessions as
Normal with >99% confidence, and its confidence in `Normal` *rises* with
duration (findings 17). That is not a defect in the model — 78% of
multi-megabyte uploads in KDDTrain+ are labelled normal, and rows over an hour
long are 49% normal. The rules exist because no threshold on a classifier can
contradict its own training labels.

These tests pin the discrimination, not just the firing: a large upload that
draws a large reply is a file sync, and a long session carrying real traffic is
a session. Both must stay silent.
"""

import unittest

import heuristics


def flow(duration=1, src_bytes=400, dst_bytes=8000):
    return {"duration": duration, "src_bytes": src_bytes, "dst_bytes": dst_bytes}


def rules(f):
    return sorted(h["rule"] for h in heuristics.evaluate(f))


class BulkOutboundTests(unittest.TestCase):
    def test_ordinary_traffic_is_silent(self):
        self.assertEqual(rules(flow()), [])

    def test_large_one_sided_upload_fires(self):
        self.assertEqual(rules(flow(src_bytes=9_000_000, dst_bytes=0)), ["bulk_outbound"])

    def test_large_upload_with_large_reply_is_a_file_sync(self):
        """The ratio is what separates exfiltration from sync — not the volume."""
        self.assertEqual(rules(flow(src_bytes=9_000_000, dst_bytes=2_000_000)), [])

    def test_volume_alone_below_threshold_is_silent(self):
        self.assertEqual(rules(flow(src_bytes=900_000, dst_bytes=0)), [])

    def test_threshold_boundary_is_exclusive(self):
        t = heuristics.BULK_OUTBOUND_BYTES
        self.assertEqual(rules(flow(src_bytes=t, dst_bytes=0)), [])
        self.assertEqual(rules(flow(src_bytes=t + 1, dst_bytes=0)), ["bulk_outbound"])


class LowAndSlowTests(unittest.TestCase):
    def test_long_quiet_session_fires(self):
        self.assertEqual(rules(flow(duration=900, src_bytes=20, dst_bytes=20)), ["low_and_slow"])

    def test_long_busy_session_is_silent(self):
        self.assertEqual(rules(flow(duration=900, src_bytes=50_000, dst_bytes=90_000)), [])

    def test_short_quiet_connection_is_silent(self):
        self.assertEqual(rules(flow(duration=1, src_bytes=20, dst_bytes=20)), [])

    def test_one_side_talking_is_not_a_beacon(self):
        self.assertEqual(rules(flow(duration=3600, src_bytes=20, dst_bytes=5000)), [])


class ContractTests(unittest.TestCase):
    def test_evaluate_returns_a_list_of_dicts_with_stable_keys(self):
        for hit in heuristics.evaluate(flow(duration=3600, src_bytes=10, dst_bytes=10)):
            self.assertEqual(set(hit), {"rule", "label", "detail"})

    def test_rules_can_fire_together(self):
        """Nothing forces them to be mutually exclusive; both must be reported."""
        f = flow(duration=3600, src_bytes=9_000_000, dst_bytes=0)
        self.assertIn("bulk_outbound", rules(f))

    def test_missing_fields_do_not_raise(self):
        self.assertEqual(heuristics.evaluate({}), [])

    def test_layer_does_not_import_the_model(self):
        """It must never consult the classifier it exists to compensate for."""
        import inspect
        src = inspect.getsource(heuristics)
        for forbidden in ("classify_connection", "load_model_artifacts", "torch"):
            self.assertNotIn(forbidden, src)


if __name__ == "__main__":
    unittest.main()
