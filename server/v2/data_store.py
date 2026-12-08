"""Shared v2 inputs via Fullstack; no persistent Algorithms filesystem fallback."""
import os
from datetime import datetime, timezone

import requests


class DataStoreError(RuntimeError):
    pass


class V2DataStore:
    def __init__(self, base_url=None, request=requests.request):
        self.url = (base_url or os.getenv('FULLSTACK_URL', 'http://localhost:3000')).rstrip('/') + '/api/internal/v2-data'
        self.request = request

    def call(self, path, method='POST', *, missing=False, **kwargs):
        try:
            response = self.request(method, f'{self.url}/{path}', timeout=(10, 180), allow_redirects=False, **kwargs)
            data = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise DataStoreError('V2 database is unreachable or returned an invalid response. Check Fullstack and PostgreSQL.') from exc
        if missing and response.status_code == 404 and isinstance(data, dict) and data.get('code') == 'NOT_FOUND':
            return None
        if response.status_code != 200 or not isinstance(data, dict):
            raise DataStoreError(f'V2 database {path} request failed (HTTP {response.status_code}).')
        return data

    def census_read(self, key):
        result = self.call('census', json=key, missing=True)
        return None if result is None else result['payload']

    def census_save(self, key, payload):
        self.call('census', 'PUT', json={**key, 'payload': payload, 'fetchedAt': datetime.now(timezone.utc).isoformat()})

    def geography_read(self, key, path):
        offset = 0
        with path.open('wb') as output:
            while True:
                try:
                    with self.request('GET', f'{self.url}/geography', params={**key, 'offset': offset},
                                      stream=True, timeout=(10, 180), allow_redirects=False) as response:
                        if response.status_code == 404 and offset == 0 and response.json().get('code') == 'NOT_FOUND':
                            return False
                        if response.status_code != 200:
                            raise DataStoreError(f'Geography database read failed (HTTP {response.status_code}).')
                        size = int(response.headers['X-Archive-Size'])
                        received = 0
                        for chunk in response.iter_content(1024 * 1024):
                            output.write(chunk)
                            received += len(chunk)
                        if not received or offset + received > size:
                            raise DataStoreError('Truncated or invalid geography archive response.')
                        offset += received
                        if offset == size:
                            return True
                except (requests.RequestException, ValueError, KeyError) as exc:
                    raise DataStoreError('Geography database read failed.') from exc

    def geography_save(self, key, path):
        with path.open('rb') as archive:
            self.call('geography', 'PUT', params=key, data=archive,
                      headers={'Content-Type': 'application/zip'})

    def lodes_list(self, signature):
        return self.call('lodes', json=signature)['datasets']

    def lodes_claim(self, signature, state, force=False):
        return self.call('lodes', 'PUT', json={**signature, 'workplaceState': state, 'force': force})

    def lodes_update(self, claim, action, **fields):
        return self.call('lodes', 'PATCH', json={'id': claim['id'], 'owner': claim['owner'], 'action': action, **fields})

    def flows(self, dataset_ids, cbgs, mode, allowed_states=None):
        if not dataset_ids or not cbgs:
            return
        ordered = sorted(cbgs)
        for start in range(0, len(ordered), 1000):
            query = {'datasetIds': dataset_ids, 'cbgs': ordered[start:start + 1000], 'mode': mode}
            if allowed_states is not None:
                query['allowedStates'] = sorted(allowed_states)
            while True:
                result = self.call('flows', json=query)
                for row in result['rows']:
                    yield row['homeCbg'], row['workCbg'], int(row['jobs'])
                if not result['next']:
                    break
                query['after'] = result['next']
