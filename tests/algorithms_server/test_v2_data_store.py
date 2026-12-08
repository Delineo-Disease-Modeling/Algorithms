import json
from unittest.mock import Mock

import geopandas as gpd
import pytest
from shapely.geometry import Polygon

from v2 import geography
from v2.population import PopulationTotalsClient
from v2.census import CensusInputsClient
from v2.data_store import V2DataStore, DataStoreError


class CensusStore:
    def __init__(self):
        self.rows = {}
    def census_read(self, key):
        return self.rows.get(json.dumps(key, sort_keys=True))
    def census_save(self, key, payload):
        self.rows[json.dumps(key, sort_keys=True)] = payload


def test_population_reuses_county_response_across_clients():
    store = CensusStore()
    client = PopulationTotalsClient(api_key='secret', store=store)
    client.fetch_table = Mock(return_value=[['NAME', 'B01003_001E', 'state', 'county', 'tract', 'block group'],
        ['one', '100', '24', '005', '000100', '1'], ['two', '200', '24', '005', '000100', '2']])
    assert client.pull_cbg_population_totals(['240050001001']) == {'240050001001': 100}
    second = PopulationTotalsClient(store=store)
    second.fetch_table = Mock(side_effect=AssertionError('unexpected Census download'))
    assert second.pull_cbg_population_totals(['240050001002']) == {'240050001002': 200}
    assert 'secret' not in json.dumps(store.rows)


def test_demographic_batches_reuse_and_validate():
    store = CensusStore()
    client = CensusInputsClient(store=store)
    client.fetch_table = Mock(return_value=[['X', 'state', 'county', 'tract', 'block group'], ['4', '24', '005', '000100', '1']])
    assert client.load_counts('24005', 'test', ['X'], {'240050001001'}) == {'240050001001': {'X': '4'}}
    client.load_counts('24005', 'different_label', ['X'], {'240050001001'})
    assert client.fetch_table.call_count == 1
    with pytest.raises(ValueError, match='missing'):
        client.load_counts('24005', 'test', ['X'], {'240050001002'})


def test_storage_failure_is_not_cache_miss():
    response = Mock(status_code=503)
    response.json.return_value = {'message': 'unavailable'}
    store = V2DataStore(request=Mock(return_value=response))
    with pytest.raises(DataStoreError):
        store.census_read({'year': 2023})
    response.status_code = 404
    response.json.return_value = {'code': 'NOT_FOUND'}
    assert store.census_read({'year': 2023}) is None
    response.json.return_value = []
    with pytest.raises(DataStoreError):
        store.census_read({'year': 2023})


def test_geography_saves_complete_archive_and_reuses_for_other_cbgs(tmp_path, monkeypatch):
    archive = tmp_path / 'fixture.zip'
    frame = gpd.GeoDataFrame({'GEOID': ['240050001001', '240050001002']}, geometry=[
        Polygon([(0,0),(1,0),(1,1),(0,0)]), Polygon([(1,0),(2,0),(2,1),(1,0)])], crs='EPSG:4326')
    # GeoJSON inside ZIP is readable by GDAL and exercises the same archive lifecycle.
    from zipfile import ZipFile
    with ZipFile(archive, 'w') as output:
        output.writestr('features.geojson', frame.to_json())
    saved = {}
    class ArchiveStore:
        def geography_read(self, key, path):
            if not saved:
                return False
            path.write_bytes(saved['payload'])
            return True
        def geography_save(self, key, path):
            saved['payload'] = path.read_bytes()
    downloads = []
    def download(url, path):
        downloads.append(path)
        path.write_bytes(archive.read_bytes())
        return path
    monkeypatch.setattr(geography, 'V2DataStore', ArchiveStore)
    monkeypatch.setattr(geography, 'download_cached', download)
    first = geography.load_archive('BLOCK_GROUP', '24', 'https://example.test/source')
    second = geography.load_archive('BLOCK_GROUP', '24', 'https://example.test/source')
    assert list(first.GEOID) == list(second.GEOID) == ['240050001001', '240050001002']
    assert first.geometry.equals(second.geometry)
    assert len(downloads) == 1 and not downloads[0].exists()
