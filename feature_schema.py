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

