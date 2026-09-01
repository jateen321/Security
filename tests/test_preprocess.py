"""Tests for label mapping and the feature-name contract."""

import pytest

from ids.preprocess import ATTACK_MAP, COLUMN_NAMES, FEATURE_NAMES

FIVE_CLASSES = {"Normal", "DoS", "Probe", "R2L", "U2R"}


def test_column_names_match_nsl_kdd_layout():
    # 41 features + label + difficulty
    assert len(COLUMN_NAMES) == 43
    assert COLUMN_NAMES[-2:] == ["label", "difficulty"]


def test_feature_names_are_the_41_model_inputs():
    assert len(FEATURE_NAMES) == 41
    assert "label" not in FEATURE_NAMES
    assert "difficulty" not in FEATURE_NAMES


def test_attack_map_only_produces_the_five_classes():
    assert set(ATTACK_MAP.values()) == FIVE_CLASSES


@pytest.mark.parametrize(
    "label,expected",
    [
        ("normal", "Normal"),
        ("neptune", "DoS"),
        ("smurf", "DoS"),
        ("satan", "Probe"),
        ("guess_passwd", "R2L"),
        ("httptunnel", "R2L"),
        ("buffer_overflow", "U2R"),
        ("rootkit", "U2R"),
    ],
)
def test_representative_labels_map_correctly(label, expected):
    assert ATTACK_MAP[label] == expected


def test_every_label_in_the_test_set_is_mapped(test_set_labels):
    """
    An unmapped label is silently dropped by the preprocessing pipeline,
    which would quietly shrink the evaluation set.
    """
    unmapped = sorted(test_set_labels - set(ATTACK_MAP))
    assert not unmapped, f"labels missing from ATTACK_MAP: {unmapped}"
