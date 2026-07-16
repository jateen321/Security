import unittest

from feature_schema import (
    CONTENT_FEATURES,
    FULL_FEATURES,
    LIVE_FEATURES,
    get_profile_features,
    require_live_compatible,
)


class FeatureSchemaTests(unittest.TestCase):
    def test_live_profile_contains_only_observable_fields(self):
        self.assertEqual(len(FULL_FEATURES), 41)
        self.assertEqual(len(CONTENT_FEATURES), 13)
        self.assertEqual(len(LIVE_FEATURES), 28)
        self.assertTrue(set(CONTENT_FEATURES).isdisjoint(LIVE_FEATURES))

    def test_profiles_are_resolved_by_name(self):
        self.assertEqual(get_profile_features("live"), LIVE_FEATURES)
        self.assertEqual(get_profile_features("full"), FULL_FEATURES)
        with self.assertRaises(ValueError):
            get_profile_features("unknown")

    def test_runtime_rejects_content_dependent_model(self):
        require_live_compatible(["duration", "protocol_type_tcp", "count"])
        with self.assertRaisesRegex(RuntimeError, "num_failed_logins"):
            require_live_compatible(["duration", "num_failed_logins", "count"])


if __name__ == "__main__":
    unittest.main()
