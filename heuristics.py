"""
Narrow detectors for flow shapes the model provably cannot see.

This layer exists because of a measured limitation, not a hunch. Sweeping the
live model over the shapes in question (findings.md section 17):

    src_bytes 1 KB .. 10 MB, dst_bytes 0   -> Normal, ~99% throughout
    duration 1 s .. 42,908 s, 20 B each way -> Normal, rising to 100.0%

The second is the striking one: the longer a beacon runs, the *more* confident
the model becomes that it is benign.

The model is not malfunctioning. It is reporting what NSL-KDD taught it:

    duration > 900 s      -> 60.9% of those rows are labelled normal
    duration > 3600 s     -> 49.1% normal
    src_bytes > 1 MB      -> 78.0% normal

A multi-megabyte upload really is benign in that corpus most of the time. No
threshold on the model's output can undo a labelled fact, and no class
rebalancing or dataset swap reaches it either — which is why this layer never
consults the model and the model never consults this layer.

WHAT THIS IS NOT. These are hand-written rules, not learned detectors. They
encode two specific hypotheses about what suspicious traffic looks like, and
they will miss any attack that does not take those shapes. They are reported
alongside the model's verdict, never merged into it: a rule firing is a
different kind of evidence from a classifier output, and averaging the two
would make both unreadable.
"""

import os

# ── Thresholds ───────────────────────────────────────────────────────
#
# Chosen by sweeping against the 67,343 benign rows of KDDTrain+ and reading
# off where the false-positive count collapses, rather than by picking round
# numbers. Measured benign hit rates:
#
#   bulk outbound   1 MB -> 232 rows (0.34%)    5 MB -> 9 rows (0.013%)
#   low-and-slow    512 B cap -> ~2% (unusable) 128 B cap -> 0.024%
#
# CAVEAT, and it is a real one: NSL-KDD is 1998-scale traffic. A 5 MB upload
# was extraordinary then and is unremarkable now, so the true false-positive
# rate on modern traffic is certainly higher than 0.013%. These are starting
# points to be recalibrated against a benign capture from the network being
# monitored, which this project does not yet have (its alert log records only
# attacks — see findings.md section 8).
BULK_OUTBOUND_BYTES = int(os.environ.get("IDS_BULK_OUTBOUND_BYTES", 5_000_000))
BULK_OUTBOUND_RATIO = float(os.environ.get("IDS_BULK_OUTBOUND_RATIO", 20))
BEACON_MIN_DURATION = int(os.environ.get("IDS_BEACON_MIN_DURATION", 900))
BEACON_MAX_BYTES = int(os.environ.get("IDS_BEACON_MAX_BYTES", 128))


def _bulk_outbound(f):
    """
    Far more data leaving than arriving — the shape of bulk exfiltration.

    The ratio matters as much as the volume. A large upload to a service that
    also replies at length is a file sync; a large upload that draws almost no
    response is not a conversation.
    """
    src, dst = f.get("src_bytes", 0), f.get("dst_bytes", 0)
    if src <= BULK_OUTBOUND_BYTES:
        return None
    if dst * BULK_OUTBOUND_RATIO >= src:
        return None
    return {
        "rule": "bulk_outbound",
        "label": "Bulk outbound transfer",
        "detail": f"{src:,} B out vs {dst:,} B in "
                  f"(>{BULK_OUTBOUND_BYTES:,} B and >{BULK_OUTBOUND_RATIO:g}:1)",
    }


def _low_and_slow(f):
    """
    A connection held open for a long time carrying almost nothing — the shape
    of command-and-control beaconing.

    This is the case the model inverts: its confidence in `Normal` *increases*
    with duration, because long flows in NSL-KDD are mostly benign sessions.
    """
    dur = f.get("duration", 0)
    src, dst = f.get("src_bytes", 0), f.get("dst_bytes", 0)
    if dur < BEACON_MIN_DURATION:
        return None
    if src >= BEACON_MAX_BYTES or dst >= BEACON_MAX_BYTES:
        return None
    return {
        "rule": "low_and_slow",
        "label": "Low-and-slow session",
        "detail": f"{dur:,}s carrying {src:,}/{dst:,} B "
                  f"(>{BEACON_MIN_DURATION:,}s and <{BEACON_MAX_BYTES} B each way)",
    }


RULES = (_bulk_outbound, _low_and_slow)


def evaluate(features):
    """
    Return a list of rule hits for one assembled feature vector.

    Empty list means no rule fired. It does not mean the connection is safe,
    and it is not a second opinion on the model's verdict — these rules only
    look for two specific shapes.
    """
    return [hit for hit in (rule(features) for rule in RULES) if hit]
