from server_app.jobs import ProgressStore, stream_events


def test_stream_resumes_after_last_delivered_event_and_includes_result():
    store = ProgressStore(with_results=True)
    store.update(1, 'tile 1', 10)
    store.update(1, 'tile 2', 20)
    store.update(1, 'Ready', 100, done=True, result={'stage': 'places'})
    messages = list(stream_events(store, 1, include_result_on_done=True, cursor=1))
    assert len(messages) == 2
    assert messages[0].startswith('id: 2\n')
    assert 'tile 1' not in ''.join(messages)
    assert messages[1].startswith('id: 3\n')
    assert '"result": {"stage": "places"}' in messages[1]


def test_reconnected_stream_delivers_terminal_error():
    store = ProgressStore()
    store.update(1, 'Downloading', 0)
    store.update(1, 'Failed', 0, error=True)
    messages = list(stream_events(store, 1, cursor=1))
    assert len(messages) == 1
    assert '"error": true' in messages[0]
