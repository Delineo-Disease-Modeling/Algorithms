import pytest
from shapely.geometry import box

from v2 import osm
from v2.overpass import OverpassDownload
from v2.places import classify_tags, load_home_points, load_places

CBG = '240230001001'
OTHER = '240230001002'
POLYGONS = {CBG: box(-79.42, 39.40, -79.41, 39.42), OTHER: box(-79.41, 39.40, -79.40, 39.42)}


def elements():
    return [
        {'type': 'node', 'id': 1, 'lat': 39.41, 'lon': -79.415, 'tags': {'amenity': 'school', 'name': 'Oak'}},
        {'type': 'node', 'id': 2, 'lat': 39.411, 'lon': -79.416, 'tags': {'shop': 'supermarket', 'name': 'Mart'}},
        {'type': 'way', 'id': 3, 'center': {'lat': 39.412, 'lon': -79.405}, 'tags': {'office': 'yes', 'name': 'Firm'}},
        {'type': 'node', 'id': 4, 'lat': 39.413, 'lon': -79.417, 'tags': {'amenity': 'pharmacy'}},
        {'type': 'node', 'id': 5, 'lat': 10.0, 'lon': 10.0, 'tags': {'shop': 'bakery', 'name': 'Far'}},
        {'type': 'node', 'id': 6, 'lat': 39.41, 'lon': -79.41, 'tags': {'amenity': 'bench'}},
    ]


@pytest.fixture(autouse=True)
def memory_cache(monkeypatch):
    class Cache:
        def __init__(self):
            self.rows = {}
        def read(self, key):
            return self.rows.get(tuple(key.values()))
        def save(self, key, download):
            self.rows[tuple(key.values())] = download.payload
    cache = Cache()
    monkeypatch.setattr(osm, 'OsmTileCache', lambda: cache)
    return cache


def downloaded(payload):
    return OverpassDownload(payload, 'https://example.test/api', '2026-12-01T00:00:00+00:00')


@pytest.fixture
def fake_fetch(tmp_path, monkeypatch):
    calls = []

    def fetch(query, min_elements=0):
        calls.append(query)
        if 'building' in query:
            return downloaded({'elements': [{'type': 'way', 'id': 9, 'center': {'lat': 39.405, 'lon': -79.415}},
                                 {'type': 'way', 'id': 10, 'center': {'lat': 39.406, 'lon': -79.405}}]})
        return downloaded({'elements': elements()})

    fetch.calls = calls
    return fetch


def test_classify_tags():
    assert classify_tags({'amenity': 'kindergarten'}) == ('school', 'preschool')
    assert classify_tags({'amenity': 'university'}) == ('school', 'college')
    assert classify_tags({'shop': 'convenience'}) == ('grocery', None)
    assert classify_tags({'shop': 'clothes'}) == ('workplace', None)
    assert classify_tags({'amenity': 'bench'}) is None


def test_load_places_assigns_cbg_and_caches(fake_fetch):
    places, missing, download = load_places(POLYGONS, fetch=fake_fetch)
    assert {p['name']: p['cbg'] for p in places} == {'Oak': CBG, 'Mart': CBG, 'Firm': OTHER, 'pharmacy': CBG}
    assert missing == []
    calls = len(fake_fetch.calls)
    assert calls >= 1
    load_places(POLYGONS, fetch=fake_fetch)
    assert len(fake_fetch.calls) == calls  # second run is served from the tile cache


def test_load_home_points(fake_fetch):
    points, download = load_home_points(POLYGONS, fetch=fake_fetch)
    assert points == {CBG: [(-79.415, 39.405)], OTHER: [(-79.405, 39.406)]}


def test_failed_tile_does_not_stop_remaining_tiles_or_cache_empty_failure(tmp_path, monkeypatch, memory_cache):
    from v2.overpass import OverpassError
    geometries = {'a': box(0.01, 0.01, 0.29, 0.09)}
    calls = []
    failing = [True]

    def fetch(query, **kwargs):
        calls.append(query)
        if query == '0.1' and failing[0]:
            raise OverpassError('timeout', 'Timed out')
        return downloaded({'elements': []})

    query = lambda bounds: str(bounds[1])
    elements, report = osm.fetch_tiles('places', query, geometries, fetch=fetch)
    assert elements == []
    assert calls == ['0.0', '0.1', '0.2']
    assert report['successful_tiles'] == 2  # empty successful responses count
    assert report['failed_tiles'][0]['affected_cbgs'] == ['a']
    assert report['failed_tiles'][0]['tile'] == [1, 0]
    assert len(memory_cache.rows) == 2
    failing[0] = False
    calls.clear()
    _, report = osm.fetch_tiles('places', query, geometries, fetch=fetch)
    assert calls == ['0.1']  # only the failed tile needs another download
    assert report['successful_tiles'] == 3
    assert report['failed_tiles'] == []


def test_empty_region_is_distinguished_from_unknown_coverage(tmp_path, monkeypatch):
    from v2.overpass import OverpassError

    def fail(query, **kwargs):
        raise OverpassError('timeout', 'Timed out')

    _, missing, report = load_places(POLYGONS, fetch=fail)
    assert report['successful_tiles'] == 0
    assert all(field['reason'] == 'coverage_unknown' for field in missing)
    _, missing, report = load_places(POLYGONS, fetch=lambda *args, **kwargs: downloaded({'elements': []}))
    assert not report['failed_tiles']
    assert all(field['reason'] == 'none_in_region' for field in missing)


def test_unexpected_errors_remain_fatal(tmp_path, monkeypatch):

    def broken(query, **kwargs):
        raise ValueError('Programming error')

    with pytest.raises(ValueError, match='Programming error'):
        load_places(POLYGONS, fetch=broken)


def test_rejected_query_remains_fatal(tmp_path, monkeypatch):
    from v2.overpass import OverpassError

    def rejected(query, **kwargs):
        raise OverpassError('bad_query', 'Query rejected')

    with pytest.raises(OverpassError, match='Query rejected'):
        load_places(POLYGONS, fetch=rejected)


def test_database_save_failure_is_fatal_and_not_a_missing_osm_tile(memory_cache, monkeypatch):
    from v2.osm_cache import OsmCacheError

    def fail(*args):
        raise OsmCacheError('Database unavailable')

    monkeypatch.setattr(memory_cache, 'save', fail)
    with pytest.raises(OsmCacheError, match='Database unavailable'):
        load_places(POLYGONS, fetch=lambda *args, **kwargs: downloaded({'elements': []}))
    assert memory_cache.rows == {}


def test_database_read_failure_does_not_trigger_download(memory_cache, monkeypatch):
    from v2.osm_cache import OsmCacheError

    def fail(*args):
        raise OsmCacheError('Database unavailable')

    monkeypatch.setattr(memory_cache, 'read', fail)
    with pytest.raises(OsmCacheError):
        load_places(POLYGONS, fetch=lambda *args, **kwargs: pytest.fail('Must not fetch on storage error'))
