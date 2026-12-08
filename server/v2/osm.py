"""Tiled Overpass queries with a shared PostgreSQL cache accessed through Fullstack."""
import math

from shapely.geometry import box

from .osm_cache import OsmTileCache
from .overpass import BAD_QUERY, OverpassError, fetch_overpass, validate_payload

TILE_DEGREES = 0.1
CACHE_VERSION = 2   # 2: places query adds social/community amenities and leisure

PLACE_AMENITIES = ('school|kindergarten|college|university|pharmacy|clinic|doctors|dentist|hospital|'
                   'place_of_worship|restaurant|cafe|fast_food|bar|pub|cinema|theatre|'
                   'library|community_centre|social_centre')
PLACE_LEISURE = 'park|playground|fitness_centre|sports_centre'
HOME_BUILDINGS = ('house|residential|apartments|detached|semidetached_house|terrace|bungalow|'
                  'duplex|dormitory|farm|cabin|static_caravan')


def tile_bounds(i, j):
    """(south, west, north, east) of grid tile (i, j)."""
    return (round(j * TILE_DEGREES, 6), round(i * TILE_DEGREES, 6),
            round((j + 1) * TILE_DEGREES, 6), round((i + 1) * TILE_DEGREES, 6))


def tiles_for(geometries):
    """Sorted grid tiles that intersect at least one CBG polygon."""
    found = set()
    for geometry in geometries.values():
        minx, miny, maxx, maxy = geometry.bounds
        for i in range(math.floor(minx / TILE_DEGREES), math.floor(maxx / TILE_DEGREES) + 1):
            for j in range(math.floor(miny / TILE_DEGREES), math.floor(maxy / TILE_DEGREES) + 1):
                if (i, j) in found:
                    continue
                south, west, north, east = tile_bounds(i, j)
                if geometry.intersects(box(west, south, east, north)):
                    found.add((i, j))
    return sorted(found)


def places_query(bbox):
    south, west, north, east = bbox
    box_text = f'{south},{west},{north},{east}'
    return (
        '[out:json][timeout:45];('
        f'nwr["amenity"~"^({PLACE_AMENITIES})$"]({box_text});'
        f'nwr["shop"]({box_text});'
        f'nwr["office"]({box_text});'
        f'nwr["leisure"~"^({PLACE_LEISURE})$"]({box_text});'
        ');out center tags qt;'
    )


def homes_query(bbox):
    south, west, north, east = bbox
    return (
        '[out:json][timeout:45];'
        f'nwr["building"~"^({HOME_BUILDINGS})$"]({south},{west},{north},{east});'
        'out center ids qt;'
    )


def element_point(element):
    """(longitude, latitude) of a node or a way/relation center, else None."""
    lat, lon = element.get('lat'), element.get('lon')
    if lat is None or lon is None:
        center = element.get('center') or {}
        lat, lon = center.get('lat'), center.get('lon')
    if lat is None or lon is None:
        return None
    return float(lon), float(lat)


def fetch_tiles(kind, query_for, geometries, progress_callback=None, fetch=fetch_overpass, cache=None):
    """Deduplicated OSM elements for every tile touching the region.

    ``progress_callback(message, fraction)`` is optional; fraction runs 0..1.
    Returns (elements, download_report). Exhausted API failures are recorded;
    other errors still fail the job. Failed tiles are never cached.
    """
    tiles = tiles_for(geometries)
    cache = cache if cache is not None else OsmTileCache()
    elements = {}
    report = {"total_tiles": len(tiles), "successful_tiles": 0, "failed_tiles": []}
    for index, (i, j) in enumerate(tiles):
        label = f'OSM {kind} tile {index + 1}/{len(tiles)}'
        key = {'kind': kind, 'tileX': i, 'tileY': j, 'tileSize': str(TILE_DEGREES), 'queryVersion': CACHE_VERSION}
        payload = cache.read(key)
        if progress_callback:
            progress_callback(f'{label}: using database cache' if payload is not None else f'{label}: downloading...', index / max(len(tiles), 1))
        if payload is None:
            options = {}
            if fetch is fetch_overpass and progress_callback:
                options['progress_callback'] = lambda message: progress_callback(f'{label}: {message}', index / max(len(tiles), 1))
            try:
                download = fetch(query_for(tile_bounds(i, j)), min_elements=0, **options)
            except OverpassError as exc:
                if exc.reason == BAD_QUERY:
                    raise
                south, west, north, east = tile_bounds(i, j)
                tile = box(west, south, east, north)
                report['failed_tiles'].append({
                    'tile': [i, j], 'reason': exc.reason, 'message': str(exc),
                    'affected_cbgs': sorted(cbg for cbg, geometry in geometries.items()
                                            if geometry.intersects(tile)),
                })
                if progress_callback:
                    progress_callback(f'{label} failed ({exc.reason}); continuing with remaining tiles.', (index + 1) / len(tiles))
                continue
            payload = validate_payload(download.payload)
            cache.save(key, download)
            if progress_callback:
                progress_callback(f'{label}: saved to database', (index + 1) / len(tiles))
        report['successful_tiles'] += 1
        for element in payload['elements']:
            elements[(element.get('type'), element.get('id'))] = element
    return list(elements.values()), report
