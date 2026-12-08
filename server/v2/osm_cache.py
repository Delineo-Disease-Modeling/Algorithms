"""OSM tile persistence via Fullstack. Storage errors must never become cache misses."""
import os

import requests

from .overpass import OverpassError, validate_payload


class OsmCacheError(RuntimeError):
    pass


class OsmTileCache:
    def __init__(self, base_url=None, request=requests.request):
        self.url = (base_url or os.getenv('FULLSTACK_URL', 'http://localhost:3000')).rstrip('/') + '/api/internal/osm-tiles'
        self.request = request

    def _request(self, method, **kwargs):
        try:
            response = self.request(method, self.url,
                                    timeout=(5, 30), allow_redirects=False, **kwargs)
        except requests.RequestException as exc:
            raise OsmCacheError('OSM database cache is unreachable. Check Fullstack and PostgreSQL; retry map inputs.') from exc
        try:
            data = response.json()
        except ValueError as exc:
            raise OsmCacheError('OSM database cache returned an invalid response.') from exc
        if method == 'GET' and response.status_code == 404 and isinstance(data, dict) and data.get('code') == 'OSM_TILE_NOT_FOUND':
            return None
        if response.status_code != 200 or not isinstance(data, dict):
            raise OsmCacheError(f'OSM database cache {method} failed (HTTP {response.status_code}). Check storage configuration; retry map inputs.')
        return data

    def read(self, key):
        data = self._request('GET', params=key)
        if data is None:
            return None
        try:
            return validate_payload(data.get('payload'))
        except OverpassError as exc:
            raise OsmCacheError('OSM database cache contains an invalid tile payload.') from exc

    def save(self, key, download):
        data = self._request('PUT', json={**key, 'payload': {'elements': download.payload['elements']},
                                         'fetchedAt': download.fetched_at, 'source': download.source})
        if data.get('saved') is not True:
            raise OsmCacheError('OSM database cache did not confirm the tile was saved.')
