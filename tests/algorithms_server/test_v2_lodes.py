import gzip
from unittest.mock import Mock

import pytest
import requests

from v2 import lodes, prepare_lodes, service

CORE = '240010001001'
A = '420010001001'
B = '540010001001'
C = '510010001001'


class MemoryStore:
    def __init__(self):
        self.records = {}
        self.rows = {}

    def lodes_claim(self, signature, state, force=False):
        record = self.records.get(state)
        if record and record['status'] in ('READY', 'UNAVAILABLE') and not force:
            return record
        record = {**signature, 'id': state, 'workplaceState': state, 'status': 'PREPARING', 'owner': 'owner', 'sources': []}
        self.records[state] = record
        self.rows[state] = {}
        return record.copy()

    def lodes_update(self, claim, action, **fields):
        state = claim['id']
        if action == 'append':
            for row in fields['rows']:
                self.rows[state][row['homeCbg'], row['workCbg']] = int(row['jobs'])
        elif action == 'finish':
            self.records[state].update(fields)

    def lodes_list(self, signature):
        return list(self.records.values())

    def flows(self, ids, cbgs, mode, allowed_states=None):
        for id in ids:
            for (home, work), jobs in self.rows[id].items():
                if allowed_states is not None and (home[:2] not in allowed_states or work[:2] not in allowed_states):
                    continue
                if home in cbgs or (mode == 'connections' and work in cbgs):
                    yield home, work, jobs


@pytest.fixture
def store(monkeypatch):
    store = MemoryStore()
    monkeypatch.setattr(lodes, 'V2DataStore', lambda: store)
    monkeypatch.setattr(prepare_lodes, 'V2DataStore', lambda: store)
    return store


def source_rows(part):
    return ([(CORE + '001', A + '001', 60), (CORE + '002', A + '002', 35),
             (CORE + '001', B + '001', 5), (CORE + '001', CORE + '002', 1000)] if part == 'main' else
            [(B + '001', CORE + '001', 95), (C + '001', CORE + '001', 5)])


def download_fixture(url, path, **kwargs):
    part = 'main' if '_main_' in url else 'aux'
    with gzip.open(path, 'wt') as output:
        output.write('h_geocode,w_geocode,S000,createdate\n')
        for home, work, jobs in source_rows(part):
            output.write(f'{home},{work},{jobs},20260101\n')
    return path


@pytest.fixture(autouse=True)
def downloads(monkeypatch):
    monkeypatch.setattr(prepare_lodes, 'download_cached', download_fixture)


def test_preparation_and_queries_match_existing_aggregation(store):
    prepare_lodes.prepare({'md'})
    manifest = lodes.load_manifest()
    assert manifest['coverage_complete'] is False
    assert sorted(store.rows['md'].values()) == [5, 5, 95, 95, 1000]
    cluster, coverage = lodes.expand_cbgs([CORE], manifest, coverage_target=.95)
    assert cluster == sorted([CORE, A, B])
    assert coverage['inbound_achieved'] == .95
    assert coverage['outbound_achieved'] == 1.0
    assert lodes.load_commute_flows([CORE], manifest) == {CORE: {A: 95, B: 5, CORE: 1000}}
    inbound, outbound = lodes.calculate_core_connections([CORE], manifest, allowed_state_fips={'24', '42'})
    assert inbound == {}
    assert outbound == {A: 95}


def test_resume_after_interruption_and_force(store, monkeypatch):
    original = prepare_lodes.prepare_state
    def interrupted(state, *args):
        if state == 'pa':
            raise RuntimeError('interrupted')
        return original(state, *args)
    monkeypatch.setattr(prepare_lodes, 'prepare_state', interrupted)
    with pytest.raises(RuntimeError):
        prepare_lodes.prepare({'md', 'pa'})
    assert lodes.load_manifest()['states'] == ['md']
    assert store.records['pa']['status'] == 'FAILED'
    wrapped = Mock(wraps=original)
    monkeypatch.setattr(prepare_lodes, 'prepare_state', wrapped)
    prepare_lodes.prepare({'md', 'pa'})
    assert [call.args[0] for call in wrapped.call_args_list] == ['pa']
    assert len(lodes.load_manifest()['sources']) == 4
    wrapped.reset_mock()
    prepare_lodes.prepare({'md'}, force=True)
    assert wrapped.call_count == 1
    # Preparing a smaller region does not erase another region's shared datasets.
    assert lodes.load_manifest()['states'] == ['md', 'pa']


@pytest.mark.parametrize('jobs', [-1, 1.5, 2**63, ''])
def test_invalid_source_counts_never_complete(store, monkeypatch, jobs):
    monkeypatch.setattr(__import__(__name__, fromlist=['source_rows']), 'source_rows', lambda part: [(CORE + '001', A + '001', jobs)])
    with pytest.raises(ValueError):
        prepare_lodes.prepare({'md'})
    assert store.records['md']['status'] == 'FAILED'
    with pytest.raises(ValueError, match='not prepared'):
        lodes.load_manifest()


def test_raw_files_are_temporary(store, monkeypatch):
    paths = []
    def tracked(url, path, **kwargs):
        paths.append(path)
        return download_fixture(url, path, **kwargs)
    monkeypatch.setattr(prepare_lodes, 'download_cached', tracked)
    prepare_lodes.prepare({'md'})
    assert paths and all(not path.exists() for path in paths)


def test_unavailable_state_distinct_from_empty_counts(store, monkeypatch):
    original = prepare_lodes.prepare_state
    def missing(state, *args):
        if state == 'pa':
            response = requests.Response()
            response.status_code = 404
            raise requests.HTTPError(response=response)
        return original(state, *args)
    monkeypatch.setattr(prepare_lodes, 'prepare_state', missing)
    prepare_lodes.prepare({'md', 'pa'})
    assert lodes.load_manifest()['unavailable_states'] == ['pa']
    assert store.records['pa']['status'] == 'UNAVAILABLE'


def test_service_scopes_shared_datasets_to_region(store, monkeypatch):
    prepare_lodes.prepare({'md', 'pa'})
    scoped = service.ensure_lodes_ready({'md'}, Mock())
    assert scoped['states'] == ['md']
    assert lodes.dataset_ids(scoped) == ['md']
