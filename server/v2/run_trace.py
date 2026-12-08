"""Run the whole v2 chain for one ZIP code and print a movement trace.

From Algorithms/server:
    python -m v2.run_trace --zip 21550 [--coverage 5] [--hours 48] [--seed 42] [--full-patterns]

Needs CENSUS_API_KEY and Fullstack/PostgreSQL.
Census, geography, LODES, and OSM inputs are stored in PostgreSQL
and reused through Fullstack.

Writes run metadata, people, homes, places, and movement changes to
server/data/v2/runs/<zip>_<seed>/.
--full-patterns also saves hourly snapshots.
"""
import argparse
import json
import os
from datetime import datetime, timedelta

from . import CACHE_DIR
from .census import CensusInputsClient
from .geography import load_selected_cbgs
from .lodes import load_commute_flows, load_manifest
from .osm_cache import OsmTileCache
from .places import load_home_points, load_places
from .population import PopulationTotalsClient
from .service import V2RegionService
from .storage import person_moves, run_metadata, save_run
from .town import generate_town, run_movement, sample_trace


def say(message, *_):
    print(message, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--zip', required=True, help='five-digit ZIP code')
    parser.add_argument('--coverage', type=float, default=5.0,
                        help='percent of commuting jobs to cover when expanding the region (default 5)')
    parser.add_argument('--hours', type=int, default=48, help='hours to simulate (default 48)')
    parser.add_argument('--allow-incomplete-map', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--start', default='2026-10-12', help='midnight start date, default a Monday')
    parser.add_argument('--full-patterns', action='store_true', help='also save hourly snapshots')
    args = parser.parse_args()
    if not os.environ.get('CENSUS_API_KEY'):
        raise SystemExit('Set CENSUS_API_KEY first (https://api.census.gov/data/key_signup.html).')

    say('1/6 Region: ZIP -> core CBGs -> commuting expansion -> population totals')
    preview = V2RegionService(None, PopulationTotalsClient()).build_region(
        args.zip, say, args.coverage / 100)
    cluster = preview['cluster']
    say(f'    {len(cluster)} CBGs, population {preview["size"]}')

    say('2/6 Census inputs (households, age/sex, employment, enrollment)')
    census = CensusInputsClient().prepare(cluster, preview['population_by_cbg'], say)

    say('3/6 OSM places and residential buildings')
    geometries = load_selected_cbgs(cluster)
    osm_cache = OsmTileCache()
    places, missing, places_download = load_places(geometries, say, cache=osm_cache)
    home_points, homes_download = load_home_points(geometries, say, cache=osm_cache)
    say(f'    {len(places)} places, {sum(len(v) for v in home_points.values())} home points; '
        f'missing: {[m["field"] for m in missing] or "none"}')

    map_complete = not (places_download['failed_tiles'] or homes_download['failed_tiles'])
    downloads = {'places': places_download, 'homes': homes_download}
    if not map_complete:
        say('Map preparation incomplete: ' + json.dumps(downloads))
        if not args.allow_incomplete_map:
            raise SystemExit('Retry missing tiles or explicitly pass --allow-incomplete-map.')

    say('4/6 LODES commuting flows')
    flows = load_commute_flows(cluster, load_manifest(), say)

    say('5/6 People, households and workplaces')
    people, homes, summary = generate_town(census, geometries, places, home_points, flows, args.seed, say)
    say(json.dumps(summary, indent=2))

    say(f'6/6 Mesa movement for {args.hours} hours')
    start = datetime.fromisoformat(args.start)
    patterns = run_movement(people, args.hours, start, args.seed, homes, places)
    trace = sample_trace(people, patterns)
    for pid, entry in trace.items():
        print(f'person {pid} ({entry["role"]}, work: {entry["work_type"]})')
        for minute, kind, location in entry['moves'][:12]:
            print(f'    {start + timedelta(minutes=minute):%a %H:%M}  {kind} {location}')

    moves = person_moves(patterns)
    meta = run_metadata(args.seed, start, args.hours, people, homes, places, {
        'zip': args.zip, 'map_complete': map_complete, 'map_downloads': downloads,
        'allow_incomplete_map': args.allow_incomplete_map, 'summary': summary, 'trace': trace})
    folder = CACHE_DIR / 'runs' / f'{args.zip}_{args.seed}'
    sizes = save_run(folder, meta, people, homes, places, moves)
    snapshot_bytes = len(json.dumps(patterns, separators=(',', ':')))
    say(f'Wrote {folder}/ (moves {sizes["moves"]:,} bytes vs {snapshot_bytes:,} for hourly snapshots)')
    if args.full_patterns:
        (folder / 'patterns.json').write_text(json.dumps(patterns))
        say(f'Wrote {folder}/patterns.json')


if __name__ == '__main__':
    main()
