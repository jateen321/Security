"""Tests for the offline replay traffic source."""

import time

import pytest

from ids.preprocess import FEATURE_NAMES
from ids.replay import ReplayFeatureExtractor

META_KEYS = {"src_ip", "dst_ip", "src_port", "dst_port", "timestamp", "true_label"}


@pytest.fixture
def scenario_source():
    """Force the fallback path: no dataset file present."""
    return ReplayFeatureExtractor(
        dataset_path="/nonexistent/KDDTest+.txt", rate=200.0, seed=7
    )


def _drain(source, seconds=0.4):
    source.start()
    try:
        time.sleep(seconds)
    finally:
        source.stop()
    return source.get_pending_results()


def test_falls_back_to_scenarios_when_dataset_is_missing(scenario_source):
    assert "simulate" in scenario_source.source_name
    assert scenario_source.records


def test_emitted_records_carry_exactly_the_model_features(scenario_source):
    results = _drain(scenario_source)
    assert results

    for result in results:
        assert set(result["features"]) == set(FEATURE_NAMES)
        assert META_KEYS <= set(result["meta"])


def test_attack_traffic_gets_a_distinct_source_address(scenario_source):
    results = _drain(scenario_source)

    attack_sources = {
        r["meta"]["src_ip"] for r in results if r["meta"]["true_label"] != "Normal"
    }
    normal_sources = {
        r["meta"]["src_ip"] for r in results if r["meta"]["true_label"] == "Normal"
    }
    # Attacker addresses are reserved, so top-talker panels stay meaningful.
    assert attack_sources
    assert not (attack_sources & normal_sources)


def test_seeding_makes_a_replay_reproducible():
    def first_metas():
        source = ReplayFeatureExtractor(
            dataset_path="/nonexistent/x.txt", rate=200.0, seed=99
        )
        return [r["meta"]["src_port"] for r in _drain(source)][:5]

    assert first_metas() == first_metas()


def test_get_pending_results_drains_the_buffer(scenario_source):
    _drain(scenario_source)
    assert scenario_source.get_pending_results() == []


def test_dataset_replay_matches_the_real_file(dataset_source):
    results = _drain(dataset_source, seconds=0.3)
    assert results
    for result in results:
        assert set(result["features"]) == set(FEATURE_NAMES)
        assert result["meta"]["true_label"] in {
            "Normal", "DoS", "Probe", "R2L", "U2R",
        }
