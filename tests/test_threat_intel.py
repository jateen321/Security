"""Tests for the severity and MITRE ATT&CK mappings."""

from ids.preprocess import ATTACK_MAP
from ids.threat_intel import (
    MITRE_MAPPING,
    SEVERITY_MAP,
    mitre_for,
    severity_for,
)

CLASSES = set(ATTACK_MAP.values())


def test_every_class_has_a_severity_and_a_mitre_entry():
    assert CLASSES <= set(SEVERITY_MAP)
    assert CLASSES <= set(MITRE_MAPPING)


def test_severity_records_are_well_formed():
    for name, record in SEVERITY_MAP.items():
        assert {"level", "score", "color"} <= set(record), name
        assert 0 <= record["score"] <= 10, name
        assert record["color"].startswith("#"), name


def test_normal_traffic_is_the_only_zero_severity_class():
    zero = {c for c, r in SEVERITY_MAP.items() if r["score"] == 0}
    assert zero == {"Normal"}


def test_unknown_class_falls_back_to_benign_severity():
    assert severity_for("not-a-class") == SEVERITY_MAP["Normal"]


def test_unknown_class_has_no_mitre_mapping():
    assert mitre_for("not-a-class") is None
