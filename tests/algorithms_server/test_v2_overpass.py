import json
from io import BytesIO
from urllib.error import HTTPError

import pytest

from v2.overpass import OverpassError, fetch_overpass

ENDPOINTS = ('https://first.test/api', 'https://second.test/api', 'https://third.test/api')


def test_timeout_moves_to_next_mirror_before_retrying_first():
    requests = []
    messages = []

    def opener(request, timeout):
        requests.append(request.full_url)
        if len(requests) == 1:
            raise TimeoutError()
        return BytesIO(json.dumps({'elements': []}).encode())

    result = fetch_overpass('query', endpoints=ENDPOINTS, opener=opener, progress_callback=messages.append)
    assert result.payload['elements'] == []
    assert result.source == ENDPOINTS[1]
    assert result.fetched_at.endswith('+00:00')
    assert requests == list(ENDPOINTS[:2])
    assert any('attempt 2/9' in message for message in messages)
    assert any('60s' in message for message in messages)


def test_retries_use_remaining_budget_and_end_with_error():
    now = [0.0]
    timeouts = []

    def opener(request, timeout):
        timeouts.append(timeout)
        now[0] += timeout
        raise TimeoutError()

    with pytest.raises(OverpassError) as error:
        fetch_overpass('query', endpoints=ENDPOINTS, request_timeout=60, deadline_seconds=100,
                       clock=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds), opener=opener)
    assert timeouts == [60, 40]
    assert error.value.reason == 'timeout'
    assert len(error.value.attempts) == 2


def test_bad_query_fails_without_trying_other_mirrors():
    calls = []

    def opener(request, timeout):
        calls.append(request.full_url)
        raise HTTPError(request.full_url, 400, 'bad query', {}, None)

    with pytest.raises(OverpassError) as error:
        fetch_overpass('query', endpoints=ENDPOINTS, opener=opener)
    assert error.value.reason == 'bad_query'
    assert len(calls) == 1


def test_retry_after_is_capped_to_remaining_budget():
    now = [0.0]
    waits = []

    def opener(request, timeout):
        raise HTTPError(request.full_url, 429, 'limited', {'Retry-After': '60'}, None)

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    with pytest.raises(OverpassError):
        fetch_overpass('query', endpoints=ENDPOINTS, deadline_seconds=10,
                       clock=lambda: now[0], sleep=sleep, opener=opener)
    assert waits == [10]
