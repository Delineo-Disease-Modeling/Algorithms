from types import SimpleNamespace

import pytest
from flask import Flask

from server_app.jobs import ProgressStore
from v2 import service as module
from v2.routes import create_blueprint
from v2.service import V2RegionService


def download(failed=False):
    return {'total_tiles': 1, 'successful_tiles': 0 if failed else 1,
            'failed_tiles': [{'tile': [1, 2], 'reason': 'timeout', 'message': 'Timed out', 'affected_cbgs': ['a']}] if failed else []}


@pytest.fixture
def setup(monkeypatch):
    # Run jobs synchronously so assertions inspect their completed events/artifacts.
    class InlineThread:
        def __init__(self, target, **kwargs):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(module.threading, 'Thread', InlineThread)
    store = ProgressStore(with_results=True, with_counter=True)
    preview_id = store.next_id()
    store.update(preview_id, 'Ready', 100, done=True, result={
        'region_metadata': {'method': 'v2'}, 'cluster': ['a'], 'population_by_cbg': {'a': 10}})
    service = V2RegionService(store, SimpleNamespace(api_key='test'))
    monkeypatch.setattr(module, 'load_selected_cbgs', lambda cluster: {'a': 'polygon'})
    monkeypatch.setattr(module, 'load_places', lambda *args, **kwargs: ([{'cbg': 'a', 'function': 'school'}], [], download()))
    monkeypatch.setattr(module, 'load_home_points', lambda *args, **kwargs: ({'a': [(1, 2)]}, download()))
    app = Flask(__name__)
    app.register_blueprint(create_blueprint(service))
    return service, store, app.test_client(), preview_id


def test_map_needs_only_preview_and_retains_both_artifacts(setup):
    service, store, client, preview_id = setup
    response = client.post('/v2/places', json={'preview_id': preview_id})
    assert response.status_code == 200
    job = response.json['clustering_id']
    result = store.get_result(job)
    assert result['preview_id'] == preview_id
    assert result['summary']['osm_home_points'] == 1
    assert result['summary']['place_count'] == 1
    assert service.artifacts[job]['home_points'] == {'a': [(1, 2)]}
    assert len(service.artifacts[job]['places']) == 1
    assert 'census_id' not in result


def add_census(store, preview_id):
    job = store.next_id()
    store.update(job, 'Ready', 100, done=True, result={
        'stage': 'census_inputs', 'preview_id': preview_id, 'cluster': ['a'], 'seed': 42, 'census': {}})
    return job


def test_agents_use_retained_points_without_running_movement(setup, monkeypatch):
    from v2 import town
    service, store, client, preview_id = setup
    places_id = service.start_places_job(preview_id)
    census_id = add_census(store, preview_id)
    monkeypatch.setattr(module, 'load_home_points', lambda *args, **kwargs: pytest.fail('Must reuse map artifact'))
    monkeypatch.setattr(module, 'load_manifest', lambda: {})
    monkeypatch.setattr(module, 'load_commute_flows', lambda *args, **kwargs: {})
    monkeypatch.setattr(town, 'run_movement', lambda *args, **kwargs: pytest.fail('Must not run movement'))

    def generate(census, geometries, places, homes, flows, seed, progress):
        assert homes is service.artifacts[places_id]['home_points']
        assert places is service.artifacts[places_id]['places']
        assert seed == 42
        return [], [], {'population': {}, 'commute': {}}

    monkeypatch.setattr(town, 'generate_town', generate)
    response = client.post('/v2/agents', json={'places_id': places_id, 'census_id': census_id})
    assert response.status_code == 200
    job = response.json['clustering_id']
    assert store.get_result(job)['stage'] == 'agents'
    assert service.artifacts[job]['people'] == []


def test_rejects_mismatched_regions_and_missing_jobs(setup):
    service, store, client, preview_id = setup
    places_id = service.start_places_job(preview_id)
    census_id = add_census(store, preview_id + 100)
    assert client.post('/v2/agents', json={'places_id': places_id, 'census_id': census_id}).status_code == 409
    assert client.post('/v2/places', json={'preview_id': 999}).status_code == 409
    assert client.post('/v2/places', json={'census_id': census_id}).status_code == 400
    assert client.post('/v2/agents', json={'places_id': places_id}).status_code == 400


def test_map_failure_can_retry_without_losing_census(setup, monkeypatch):
    service, store, client, preview_id = setup
    census_id = add_census(store, preview_id)
    original = module.load_places

    def fail(*args, **kwargs):
        raise RuntimeError('Map service unavailable')

    monkeypatch.setattr(module, 'load_places', fail)
    failed = service.start_places_job(preview_id)
    assert store.events_since(failed)[0][-1]['error']
    assert failed not in service.artifacts
    assert store.get_result(census_id)['stage'] == 'census_inputs'
    monkeypatch.setattr(module, 'load_places', original)
    retry = service.start_places_job(preview_id)
    assert store.get_result(retry)['stage'] == 'places'


@pytest.mark.parametrize('path', ['/v2/agents', '/v2/town'])
def test_partial_map_runs_homes_and_requires_explicit_acceptance(setup, monkeypatch, path):
    from v2 import town
    service, store, client, preview_id = setup
    monkeypatch.setattr(module, 'load_places', lambda *args, **kwargs: ([], [], download(True)))
    places_id = service.start_places_job(preview_id)
    result = store.get_result(places_id)
    assert result['complete'] is False
    assert result['downloads']['homes']['successful_tiles'] == 1
    assert service.artifacts[places_id]['home_points'] == {'a': [(1, 2)]}
    terminal = store.events_since(places_id)[0][-1]
    assert terminal['done'] and 'error' not in terminal
    assert terminal['message'] == 'Map preparation incomplete'
    census_id = add_census(store, preview_id)
    body = {'places_id': places_id, 'census_id': census_id}
    assert client.post(path, json=body).status_code == 409
    assert client.post(path, json={**body, 'allow_incomplete_map': False}).status_code == 409
    assert client.post(path, json={**body, 'allow_incomplete_map': 'true'}).status_code == 400
    monkeypatch.setattr(module, 'load_manifest', lambda: {})
    monkeypatch.setattr(module, 'load_commute_flows', lambda *args, **kwargs: {})
    monkeypatch.setattr(town, 'generate_town', lambda *args, **kwargs: ([], [], {'population': {}, 'commute': {}}))
    monkeypatch.setattr(town, 'run_movement', lambda *args, **kwargs: {})
    accepted = client.post(path, json={**body, 'allow_incomplete_map': True})
    assert accepted.status_code == 200
    generated = store.get_result(accepted.json['clustering_id'])
    assert generated['map_complete'] is False
    assert generated['allow_incomplete_map'] is True
    assert generated['map_downloads'] == result['downloads']


def test_no_tiles_retrieved_still_returns_explicit_incomplete_result(setup, monkeypatch):
    service, store, client, preview_id = setup
    monkeypatch.setattr(module, 'load_places', lambda *args, **kwargs: ([], [], download(True)))
    monkeypatch.setattr(module, 'load_home_points', lambda *args, **kwargs: ({}, download(True)))
    job = service.start_places_job(preview_id)
    result = store.get_result(job)
    assert result['complete'] is False
    assert result['downloads']['places']['successful_tiles'] == 0
    assert result['downloads']['homes']['successful_tiles'] == 0
    assert service.artifacts[job] == {'places': [], 'home_points': {}}


def test_town_runs_real_mesa_and_reports_hourly_progress(setup, monkeypatch):
    from test_v2_schedule import anchored, PLACES
    from v2 import town
    from v2.storage import expand_moves

    service, store, client, preview_id = setup
    places_id = service.start_places_job(preview_id)
    service.artifacts[places_id]['places'] = PLACES
    census_id = add_census(store, preview_id)
    people, homes = anchored()
    monkeypatch.setattr(module, 'load_manifest', lambda: {})
    monkeypatch.setattr(module, 'load_commute_flows', lambda *a, **kw: {})
    monkeypatch.setattr(town, 'generate_town', lambda *a, **kw: (
        people, homes, {'population': {}, 'commute': {}}))
    response = client.post('/v2/town', json={
        'places_id': places_id, 'census_id': census_id, 'hours': 12})
    job = response.json['clustering_id']
    result = store.get_result(job)
    assert result['stage'] == 'town' and result['hours'] == 12
    activity = client.get(f'/v2/town/{job}/activity')
    assert activity.status_code == 200
    assert len(activity.json['frames']) == 12
    assert sum(activity.json['frames'][0][key] for key in ('home', 'work', 'school', 'other')) == len(people)
    assert client.get('/v2/town/999999/activity').status_code == 404
    assert result['sample_trace']
    patterns = expand_moves(service.artifacts[job]['moves'], 12)
    assert len(patterns) == 12
    for step in patterns.values():
        members = [pid for bucket in step.values() for ids in bucket.values() for pid in ids]
        assert sorted(members) == sorted(p.person_id for p in people)
    events = store.events_since(job)[0]
    messages = [event['message'] for event in events]
    assert 'Creating Mesa person agents...' in messages
    assert 'Running Mesa schedule: hour 12 of 12' in messages
    assert events[-1]['done'] and events[-1]['progress'] == 100


def test_movement_failure_is_reported_without_success(setup, monkeypatch):
    from v2 import town
    service, store, client, preview_id = setup
    places_id = service.start_places_job(preview_id)
    census_id = add_census(store, preview_id)
    monkeypatch.setattr(module, 'load_manifest', lambda: {})
    monkeypatch.setattr(module, 'load_commute_flows', lambda *a, **kw: {})
    monkeypatch.setattr(town, 'generate_town', lambda *a, **kw: ([], [], {'population': {}, 'commute': {}}))
    def fail(*args, **kwargs):
        raise RuntimeError('Movement failed')
    monkeypatch.setattr(town, 'run_movement', fail)
    response = client.post('/v2/town', json={'places_id': places_id, 'census_id': census_id})
    job = response.json['clustering_id']
    assert store.get_result(job) is None
    assert job not in service.artifacts
    terminal = store.events_since(job)[0][-1]
    assert terminal['error'] and terminal['message'] == 'Movement failed'
