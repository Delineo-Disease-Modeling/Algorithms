"""Sensitivity check runs end to end on a tiny made-up town and flags nothing. No network."""
from v2 import schedule
from v2.sensitivity import METRICS, check, demo_town, measure, trip_settings


def test_measure_counts_trips_and_sharing():
    patterns = {'60': {'homes': {'H1': ['1']}, 'places': {'p': ['2', '3']}},
                '120': {'homes': {'H1': ['1', '2']}, 'places': {'p': ['3']}}}
    m = measure(patterns, 3)
    assert m['share_hours_away'] == 3 / 6
    assert m['avg_others_at_place'] == (1 + 1 + 0) / 3


def test_check_on_tiny_town():
    people, homes, places = demo_town(households=30)
    report = check(people, homes, places, seeds=2, settings_seeds=1)
    assert set(report['baseline']) == set(METRICS)
    assert set(report['settings']) == set(trip_settings())
    assert report['flagged'] == []
    assert schedule.WORSHIP_SHARE == 0.25   # settings are restored after the check
