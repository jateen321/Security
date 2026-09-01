"""Shared fixtures. Tests needing the dataset or the trained model skip
cleanly when those artifacts are absent, so the suite runs on a fresh clone."""

import csv
import os

import pytest

from ids import paths


@pytest.fixture(scope="session")
def test_set_path():
    if not os.path.exists(paths.TEST_FILE):
        pytest.skip("NSL-KDD test set not downloaded (run `python -m ids.dataset`)")
    return paths.TEST_FILE


@pytest.fixture(scope="session")
def test_set_labels(test_set_path):
    """The distinct raw labels present in KDDTest+.txt."""
    labels = set()
    with open(test_set_path, newline="") as f:
        for row in csv.reader(f):
            if row:
                labels.add(row[-2].strip().lower())
    return labels


@pytest.fixture(scope="session")
def classifier():
    if not os.path.exists(paths.MODEL_FILE):
        pytest.skip("trained model not present (run `python -m ids.train`)")
    from ids.inference import Classifier

    return Classifier.load()


@pytest.fixture
def dataset_source(test_set_path):
    """A replay source backed by the real NSL-KDD test file."""
    from ids.replay import ReplayFeatureExtractor

    return ReplayFeatureExtractor(dataset_path=test_set_path, rate=200.0, seed=5)
