"""
Offline traffic source for the live dashboard.

Replays recorded NSL-KDD connection records instead of sniffing a network
interface, so the dashboard can be demonstrated without root privileges,
without scapy, and without depending on whatever traffic happens to be on
the local network.

It exposes the same interface as `LiveFeatureExtractor` — `start()`,
`stop()`, `get_pending_results()` — so `app.py` treats the two
interchangeably and the classification path is identical in both modes.

Record source, in order of preference:
  1. data/KDDTest+.txt   — real recorded connections, full attack variety
  2. simulate_attacks.py — 15 hand-built scenarios, no dataset needed

Source and destination addresses are not present in NSL-KDD, so they are
synthesised: a stable pool of internal hosts, plus a distinct attacker
address per attack class, which keeps the dashboard's top-talker panels
meaningful.

Usage:
    python app.py --replay
"""

import csv
import os
import random
import threading
import time
from collections import deque

from preprocess import ATTACK_MAP, CATEGORICAL_COLS, COLUMN_NAMES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# The 41 model features, in dataset order (label and difficulty excluded).
FEATURE_NAMES = [c for c in COLUMN_NAMES if c not in ("label", "difficulty")]

# Synthesised addressing. Attack traffic gets its own source per class so the
# "top sources" panel tells a story instead of showing noise.
INTERNAL_HOSTS = [f"192.168.1.{n}" for n in (10, 12, 23, 45, 87, 101)]
ATTACKER_HOSTS = {
    "DoS": "45.83.91.14",
    "Probe": "185.220.101.7",
    "R2L": "103.27.44.9",
    "U2R": "192.168.1.66",
}
SERVICE_PORTS = {
    "http": 80, "https": 443, "ftp": 21, "ftp_data": 20, "ssh": 22,
    "telnet": 23, "smtp": 25, "domain_u": 53, "domain": 53, "pop_3": 110,
    "imap4": 143, "snmp": 161, "private": 3389,
}


class ReplayFeatureExtractor:
    """
    Drop-in replacement for `LiveFeatureExtractor` that replays recorded
    connections at a fixed rate instead of capturing live packets.
    """

    def __init__(self, dataset_path=None, rate=3.0, seed=None, shuffle=True):
        """
        Parameters
        ----------
        dataset_path : str or None — NSL-KDD file to replay; defaults to
                       data/KDDTest+.txt, falling back to the built-in
                       simulate_attacks.py scenarios when it is absent
        rate         : float — connections emitted per second
        seed         : int or None — seed for reproducible replays
        shuffle      : bool — shuffle records before replaying
        """
        self.rate = max(rate, 0.1)
        self.rng = random.Random(seed)
        self.shuffle = shuffle
        self.dataset_path = dataset_path or os.path.join(DATA_DIR, "KDDTest+.txt")

        self.records, self.source_name = self._load_records()

        self.results = deque(maxlen=1000)
        self.results_lock = threading.Lock()

        self.running = False
        self.capture_error = None
        self._replay_thread = None

    # ── Record loading ───────────────────────────────────────────────

    def _load_records(self):
        """Return (records, source_description). Each record is (features, true_label)."""
        if os.path.exists(self.dataset_path):
            records = self._load_from_dataset(self.dataset_path)
            if records:
                return records, f"{os.path.basename(self.dataset_path)} ({len(records)} records)"

        records = self._load_from_scenarios()
        return records, f"simulate_attacks.py scenarios ({len(records)} records)"

    def _load_from_dataset(self, path):
        """Parse an NSL-KDD text file into feature dicts."""
        records = []
        with open(path, newline="") as f:
            for row in csv.reader(f):
                if len(row) < len(COLUMN_NAMES) - 1:
                    continue
                raw = dict(zip(COLUMN_NAMES, row))
                features = {}
                for name in FEATURE_NAMES:
                    value = raw[name]
                    if name in CATEGORICAL_COLS:
                        features[name] = value
                    else:
                        features[name] = float(value)
                true_label = ATTACK_MAP.get(raw["label"].strip().lower(), "Unknown")
                records.append((features, true_label))

        if self.shuffle:
            self.rng.shuffle(records)
        return records

    def _load_from_scenarios(self):
        """Fall back to the hand-built scenarios when the dataset is absent."""
        from simulate_attacks import get_all_scenarios

        records = []
        for _name, expected, _description, features in get_all_scenarios():
            records.append((dict(features), expected))

        if self.shuffle:
            self.rng.shuffle(records)
        return records

    # ── Synthetic addressing ─────────────────────────────────────────

    def _make_meta(self, features, true_label):
        """Invent plausible endpoint metadata for a record."""
        service = features.get("service", "private")
        dst_port = SERVICE_PORTS.get(service, self.rng.choice([80, 443, 8080, 3306]))

        if true_label in ATTACKER_HOSTS:
            src_ip = ATTACKER_HOSTS[true_label]
            dst_ip = self.rng.choice(INTERNAL_HOSTS)
        else:
            src_ip = self.rng.choice(INTERNAL_HOSTS)
            dst_ip = self.rng.choice(
                [h for h in INTERNAL_HOSTS if h != src_ip] + ["8.8.8.8", "142.250.72.14"]
            )

        return {
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": self.rng.randint(32768, 60999),
            "dst_port": dst_port,
            "timestamp": time.strftime("%H:%M:%S"),
        }

    # ── Replay loop ──────────────────────────────────────────────────

    def _replay_loop(self):
        interval = 1.0 / self.rate
        index = 0
        while self.running:
            features, true_label = self.records[index % len(self.records)]
            index += 1

            result = {
                "features": dict(features),
                "meta": self._make_meta(features, true_label),
            }
            # Ground truth is carried through so the demo can show whether the
            # model was right; live capture has no equivalent, so app.py treats
            # it as optional.
            result["meta"]["true_label"] = true_label

            with self.results_lock:
                self.results.append(result)

            time.sleep(interval)

    def start(self):
        """Start replaying in a background thread."""
        if not self.records:
            raise RuntimeError(
                "No replay records available. Run `python download_dataset.py` "
                "to fetch NSL-KDD, or check simulate_attacks.py."
            )

        self.running = True
        self._replay_thread = threading.Thread(target=self._replay_loop, daemon=True)
        self._replay_thread.start()
        print(
            f"Replay started from {self.source_name} "
            f"at {self.rate:.1f} connections/sec."
        )

    def stop(self):
        """Stop replaying."""
        self.running = False
        print("Replay stopped.")

    def get_pending_results(self):
        """Retrieve and clear all pending connections."""
        with self.results_lock:
            results = list(self.results)
            self.results.clear()
        return results
