"""Tests for the shared classifier contract."""

import numpy as np
import pytest

from ids.predict import EXAMPLE_SAMPLE
from ids.preprocess import FEATURE_NAMES

pytestmark = pytest.mark.usefixtures("classifier")


def test_example_sample_carries_every_model_feature():
    assert set(EXAMPLE_SAMPLE) == set(FEATURE_NAMES)


def test_transform_produces_the_training_feature_width(classifier):
    X = classifier.transform(EXAMPLE_SAMPLE)
    assert X.shape == (1, len(classifier.feature_columns))
    assert np.isfinite(X).all()


def test_predict_returns_a_known_class_and_calibrated_probabilities(classifier):
    predicted, confidence, proba = classifier.predict(EXAMPLE_SAMPLE)

    assert predicted in classifier.class_names
    assert 0.0 <= confidence <= 1.0
    assert set(proba) == set(classifier.class_names)
    assert sum(proba.values()) == pytest.approx(1.0, abs=1e-3)
    assert proba[predicted] == pytest.approx(confidence, abs=1e-3)


def test_unseen_categorical_value_does_not_crash(classifier):
    """A service absent from training must degrade, not raise."""
    sample = dict(EXAMPLE_SAMPLE, service="not_a_real_service")
    predicted, _, _ = classifier.predict(sample)
    assert predicted in classifier.class_names


def test_prediction_is_deterministic(classifier):
    first = classifier.predict(EXAMPLE_SAMPLE)
    second = classifier.predict(EXAMPLE_SAMPLE)
    assert first == second
