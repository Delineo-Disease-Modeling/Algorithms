from datetime import datetime

import pytest
import requests

from v2.osm_cache import OsmCacheError, OsmTileCache
from v2.overpass import OverpassDownload

KEY = {'kind': 'homes', 'tileX': -794, 'tileY': 395, 'tileSize': '0.1', 'queryVersion': 1}


class Response:
    def __init__(self, status, data):
        self.status_code, self.data = status, data

    def json(self):
        return self.data


def test_empty_tile_persists_and_is_read_by_new_client():
    rows = {}

    def request(method, url, **kwargs):
        assert 'headers' not in kwargs
        assert kwargs['timeout'] == (5, 30)
        assert kwargs['allow_redirects'] is False
        if method == 'PUT':
            rows.update(kwargs['json'])
            return Response(200, {'saved': True})
        return Response(200, {'payload': rows['payload']}) if rows else Response(404, {'code': 'OSM_TILE_NOT_FOUND'})

    cache = OsmTileCache(request=request)
    assert cache.read(KEY) is None
    download = OverpassDownload({'elements': []}, 'https://test.example/api', '2026-12-01T00:00:00+00:00')
    cache.save(KEY, download)
    assert rows['source'] == download.source
    assert datetime.fromisoformat(rows['fetchedAt']).tzinfo is not None
    assert OsmTileCache(request=request).read(KEY) == {'elements': []}


@pytest.mark.parametrize('status,data', [
    (401, {}), (503, {}), (404, {}), (200, {'payload': None}), (302, {})
])
def test_storage_failures_are_not_cache_misses(status, data):
    cache = OsmTileCache(request=lambda *a, **k: Response(status, data))
    with pytest.raises(OsmCacheError):
        cache.read(KEY)


def test_connection_failure():

    def fail(*args, **kwargs):
        raise requests.ConnectionError('test connection failure')

    with pytest.raises(OsmCacheError, match='unreachable'):
        OsmTileCache(request=fail).read(KEY)
