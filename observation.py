"""
Observation intake: what a remote sensor sends, and what the collector derives.

A sensor watching one host can only report what it saw on that host. Nineteen
of the model's twenty-eight live features are not properties of a connection
at all — they are properties of the *stream* ("how many connections to this
host in the last two seconds"). A sender cannot know them, because it cannot
see the other senders.

So the contract is: the sender ships the nine per-connection facts, and the
collector — the only component that sees every sensor — derives the other
nineteen from one shared pair of trackers. That also means the collector never
receives a verdict, so there is no verdict to forge.

Rejected alternative: let each sender compute all 28 and post the finished
vector. Simpler wire format, and it is what the original gateway did, but it
splits the windows. Measured: 60 connections to one host, split across two
senders with private trackers, and each reports dst_host_count=30 while
dst_host_same_src_port_rate doubles on the halved denominator. Correct counts
require one window, and one window requires a single owner.
"""

import os
import threading

from feature_extractor import TimeWindowTracker, HostTracker
from feature_schema import OBSERVED_FEATURES, DERIVED_FEATURES

# NSL-KDD's categorical vocabularies. `service` is deliberately not checked:
# an unknown service is a real condition the model must face, and app.py's
# abstention gate is what answers it (findings.md section 7f). Rejecting it here
# would turn a detectable state into a 400 and hide it.
VALID_PROTOCOLS = frozenset(("tcp", "udp", "icmp"))
VALID_FLAGS = frozenset((
    "SF", "S0", "S1", "S2", "S3", "REJ", "RSTO", "RSTR", "RSTOS0", "SH", "OTH",
))

_INT_FIELDS = ("duration", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent")
_STR_FIELDS = ("protocol_type", "service", "flag")

_REQUIRED_META = ("src_ip", "dst_ip", "src_port", "dst_port")


# ── HTTPS policy ─────────────────────────────────────────────────────
#
# NSL-KDD was captured in 1998-99 and has no vocabulary entry for TLS. A
# connection to port 443 resolves to `http_443s`, which matches none of the
# model's 70 service_* columns, so the abstention gate declines it (findings
# 7f). That is scientifically clean and operationally useless when every
# connection worth watching is HTTPS: measured on real capture, ~74% of live
# traffic returns Unknown.
#
# "relabel" treats port 443 as `http` on the grounds that TLS encrypts the
# payload but leaves the flow shape — duration, byte counts, connection rates
# — which is what the model actually consumes.
#
# This is a judgement call and the repo does not pretend otherwise. Two
# measured caveats:
#
#   * It buys verdicts, not correctness. Relabelling does not fix the false
#     positives: real port-80 traffic was already flagged at 38.0% (19 of 50)
#     with the same median bytes and duration as traffic that was not
#     (findings 7g).
#   * An `http` verdict on a relabelled row rests on an assumption the model
#     was never trained to check. Every such row is therefore tagged, and the
#     dashboard shows the tag, so no verdict silently inherits the assumption.
#
# Set IDS_HTTPS_POLICY=abstain to restore the gate's original behaviour.
HTTPS_POLICY = os.environ.get("IDS_HTTPS_POLICY", "relabel").strip().lower()

# Observed label -> label used for classification.
SERVICE_RELABELS = {"http_443s": "http"}


def apply_service_policy(observed):
    """
    Return (observed, relabelled_from).

    Kept separate from parse_observation on purpose: parsing establishes what
    the sensor saw, and this decides what to do about it. Mixing them would
    make the recorded observation a lie about the capture.

    Must run BEFORE FeatureAssembler.assemble(): `service` keys both trackers,
    so relabelling afterwards would compute the windowed features against one
    service name and classify under another.
    """
    if HTTPS_POLICY != "relabel":
        return observed, None

    original = observed.get("service")
    target = SERVICE_RELABELS.get(original)
    if target is None:
        return observed, None

    return dict(observed, service=target), original


class ObservationError(ValueError):
    """Payload cannot be turned into a connection observation."""


def parse_observation(payload):
    """
    Validate one sender's payload into (observed, meta).

    Raises ObservationError with a specific reason rather than returning a
    partially-filled vector: a missing field silently defaulting to 0 is the
    exact failure mode this whole feature profile exists to prevent.
    """
    if not isinstance(payload, dict):
        raise ObservationError("payload must be a JSON object")

    observed_in = payload.get("observed")
    if not isinstance(observed_in, dict):
        raise ObservationError("missing 'observed' object")

    missing = [f for f in OBSERVED_FEATURES if f not in observed_in]
    if missing:
        raise ObservationError(f"missing observed field(s): {', '.join(missing)}")

    extra = [f for f in observed_in if f in DERIVED_FEATURES]
    if extra:
        # Not merely ignored — refused. A sender that thinks it computed these
        # has a broken idea of the contract, and accepting the payload while
        # discarding those fields would leave that belief in place.
        raise ObservationError(
            f"derived field(s) must not be sent: {', '.join(sorted(extra))}"
        )

    observed = {}
    for field in _INT_FIELDS:
        try:
            observed[field] = int(observed_in[field])
        except (TypeError, ValueError):
            raise ObservationError(f"'{field}' must be an integer")
        if observed[field] < 0:
            raise ObservationError(f"'{field}' must not be negative")

    for field in _STR_FIELDS:
        value = observed_in[field]
        if not isinstance(value, str) or not value:
            raise ObservationError(f"'{field}' must be a non-empty string")
        observed[field] = value

    if observed["protocol_type"] not in VALID_PROTOCOLS:
        raise ObservationError(
            f"unknown protocol_type '{observed['protocol_type']}'"
        )
    if observed["flag"] not in VALID_FLAGS:
        raise ObservationError(f"unknown flag '{observed['flag']}'")

    meta = {}
    for field in _REQUIRED_META:
        if field not in payload:
            raise ObservationError(f"missing '{field}'")
    meta["src_ip"] = str(payload["src_ip"])
    meta["dst_ip"] = str(payload["dst_ip"])
    for field in ("src_port", "dst_port"):
        try:
            meta[field] = int(payload[field])
        except (TypeError, ValueError):
            raise ObservationError(f"'{field}' must be an integer")
    meta["sensor"] = str(payload.get("sensor", "unknown"))[:64]

    return observed, meta


class FeatureAssembler:
    """
    Owns the collector's single view of the connection stream.

    One instance, shared by every sender and by the local sniffer, so that all
    traffic to a given host lands in the same window. The trackers keep their
    own internal locks for their own state; the lock here makes add-then-read
    atomic, so a concurrent sender cannot slip a connection in between this
    one's write and its read and shift the denominator underneath it.
    """

    def __init__(self, window_sec=2.0, buffer_size=100):
        self._time = TimeWindowTracker(window_sec=window_sec)
        self._host = HostTracker(buffer_size=buffer_size)
        self._lock = threading.Lock()

    def assemble(self, observed, meta, now=None):
        """Return the full live feature vector for one observed connection."""
        import time as _time

        timestamp = _time.time() if now is None else now
        host = meta["dst_ip"]
        service = observed["service"]
        flag = observed["flag"]
        src_port = meta["src_port"]

        with self._lock:
            self._time.add(timestamp, host, service, flag)
            self._host.add(host, service, flag, src_port)
            features = dict(observed)
            features.update(self._time.get_features(host, service))
            features.update(self._host.get_features(host, service, src_port))

        return features
