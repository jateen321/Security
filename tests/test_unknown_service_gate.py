"""
Regression tests for the unknown-service abstention gate.

`service` is one-hot encoded across 70 columns, so a service in the training
vocabulary sets exactly one of them and an unknown service sets none. That
all-zero block appears in 0 of 125,973 training rows, so the model has no
basis for a prediction — but softmax has no "I don't know" output and answers
confidently regardless. Before this gate, 89.9% of the live sensor's alerts
were HTTPS flows whose label `http_443s` matches no column.

See findings.md sections 7b and 10.
"""

import os
import sys
import unittest
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("SNIFFER_ENABLED", "0")

import numpy as np  # noqa: E402

import app  # noqa: E402

BASE_FEATURES = {
    "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
    "src_bytes": 32, "dst_bytes": 28, "land": 0, "wrong_fragment": 0,
    "urgent": 0, "count": 5, "srv_count": 5, "serror_rate": 0.0,
    "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
    "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
    "dst_host_count": 10, "dst_host_srv_count": 10,
    "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
    "dst_host_same_src_port_rate": 0.0, "dst_host_srv_diff_host_rate": 0.0,
    "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
    "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
}


class UnknownServiceGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.scaler, cls.le, cls.cols = app.load_model_artifacts(
            require_live=True
        )

    def classify(self, service):
        features = dict(BASE_FEATURES, service=service)
        return app.classify_connection(
            features, self.model, self.scaler, self.le, self.cols
        )

    def test_https_label_is_not_in_the_vocabulary(self):
        """The premise of the gate. If this fails, the fix is unnecessary."""
        self.assertNotIn("service_http_443s", self.cols)

    def test_gate_fires_on_the_https_label(self):
        cls, conf, _ = self.classify("http_443s")
        self.assertEqual(cls, "Unknown")
        self.assertEqual(conf, 0.0)

    def test_gate_fires_on_any_unseen_service(self):
        """Generalises past port 443 — PORT_TO_SERVICE will always be partial."""
        for service in ("totally_made_up", "quic", "wireguard_51820"):
            with self.subTest(service=service):
                self.assertEqual(self.classify(service)[0], "Unknown")

    def test_gate_never_fires_on_a_known_service(self):
        """The expensive failure: abstaining on traffic the model can judge."""
        for service in ("http", "other", "domain_u", "private", "imap4", "smtp"):
            with self.subTest(service=service):
                self.assertIn(f"service_{service}", self.cols)
                self.assertNotEqual(self.classify(service)[0], "Unknown")

    def test_abstention_is_not_an_attack(self):
        cls, _, _ = self.classify("http_443s")
        self.assertFalse(cls not in ("Normal", "Unknown"))

    def test_abstention_carries_every_class_key(self):
        """An empty dict would break the dashboard's probability panel."""
        _, _, proba = self.classify("http_443s")
        self.assertEqual(set(proba), set(self.le.classes_))
        self.assertTrue(all(v == 0.0 for v in proba.values()))

    def test_severity_and_mitre_handle_the_state(self):
        """Both use .get(cls, ...Normal), so a missing key renders green
        INFO with no error — it would look like the gate worked."""
        self.assertIn("Unknown", app.SEVERITY_MAP)
        self.assertIn("Unknown", app.MITRE_MAPPING)
        self.assertEqual(app.SEVERITY_MAP["Unknown"]["score"], 0)

    def test_check_precedes_scaling(self):
        """StandardScaler subtracts each column's training mean, so the
        all-zero service block becomes all-nonzero. A gate placed after
        scaler.transform() would silently never fire."""
        svc = [i for i, c in enumerate(self.cols) if c.startswith("service_")]
        scaled = self.scaler.transform(np.zeros((1, len(self.cols)), np.float32))
        self.assertNotAlmostEqual(float(scaled[0, svc].sum()), 0.0, places=3)
        self.assertEqual(int((scaled[0, svc] == 0).sum()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
