"""Shared NSL-KDD feature profiles for training and live inference."""

FULL_FEATURES = (
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
)

# NSL-KDD fields 10-22 describe authenticated session and host activity. A
# packet sensor or generic HTTP reverse proxy cannot observe them reliably,
# especially when payloads are encrypted. They must not be model inputs for
# the live detector.
CONTENT_FEATURES = (
    "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
)

LIVE_FEATURES = tuple(
    feature for feature in FULL_FEATURES if feature not in CONTENT_FEATURES
)

# ── Who can observe what ─────────────────────────────────────────────
#
# The 28 live features are not one kind of thing, and the difference decides
# where each one has to be computed.
#
# OBSERVED_FEATURES are properties of a single connection. Only whoever
# watched that connection can know them, so they must travel with it.
#
# The other 19 are properties of the *stream*, not of any connection:
# "how many connections to this host in the last 2 seconds", "what fraction
# of the last 100 hit the same service". A single record cannot contain them
# — they only exist relative to a window of other records.
#
# That is why a collector that receives from several senders must derive them
# itself rather than accept them. Measured: split one host's 60 connections
# across two senders with private trackers and each reports
# dst_host_count=30, while dst_host_same_src_port_rate doubles because the
# denominator halved. See findings.md section 14.
OBSERVED_FEATURES = (
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent",
)

# Derived over a short time window (NSL-KDD fields 23-31).
TIME_WINDOW_FEATURES = (
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
)

# Derived over a rolling buffer of recent connections (NSL-KDD fields 32-41).
HOST_WINDOW_FEATURES = (
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
)

DERIVED_FEATURES = TIME_WINDOW_FEATURES + HOST_WINDOW_FEATURES

# The split must partition the live profile exactly: every live feature is
# either sent or derived, never both and never neither. Asserted at import so
# that editing one tuple without the other fails loudly instead of silently
# zero-filling a model input.
assert set(OBSERVED_FEATURES).isdisjoint(DERIVED_FEATURES)
assert set(OBSERVED_FEATURES) | set(DERIVED_FEATURES) == set(LIVE_FEATURES)


FEATURE_PROFILES = {
    "live": LIVE_FEATURES,
    "full": FULL_FEATURES,
}

DEFAULT_FEATURE_PROFILE = "live"


def get_profile_features(profile):
    """Return raw feature names for a supported profile."""
    try:
        return FEATURE_PROFILES[profile]
    except KeyError as exc:
        choices = ", ".join(sorted(FEATURE_PROFILES))
        raise ValueError(
            f"Unknown feature profile {profile!r}. Choose one of: {choices}."
        ) from exc


def unavailable_live_features(transformed_columns):
    """Return content fields that are still present in a trained schema."""
    columns = set(transformed_columns)
    return sorted(set(CONTENT_FEATURES).intersection(columns))


def require_live_compatible(transformed_columns):
    """Reject models whose inputs cannot be populated by live sensors."""
    unavailable = unavailable_live_features(transformed_columns)
    if unavailable:
        joined = ", ".join(unavailable)
        raise RuntimeError(
            "This model was trained with NSL-KDD content fields that the live "
            f"sensor cannot observe ({joined}). Retrain it with: "
            "python train.py --feature-profile live"
        )

