"""Convert a v2 town into the papdata + patterns that Simulation reads.

Upstream:  people/homes/places from town.generate_town and hourly snapshots from
           mesa_model.run_patterns (or storage.expand_moves on a saved run).
Downstream: server_app.fullstack_client.FullstackClient.upload_patterns(czone_id,
           papdata, patterns) -> Fullstack -> Simulation's runner.load_data.

What Simulation reads (checked against Simulation/simulator/world.py,
patterns_codec.py and runner.py):

  papdata = {
    "people": {pid:  {"sex": 0|1, "age": int, "home": home_id, "home_cbg": cbg}},
    "homes":  {hid:  {"cbg": str, "members": int, "latitude": f, "longitude": f}},
    "places": {plid: {"label": str, "cbg": str, "latitude": f, "longitude": f,
                      "top_category": str, [capacity, area, catchment_fj]}},
  }
  patterns = {"60": {"homes": {hid: [pid]}, "places": {plid: [pid]}}, "120": ...}

Rules the real code enforces:
  * ids are integer-like strings (the codec sorts with key=int);
  * a person whose "home" is not in "homes" is silently dropped by seed_population;
  * every person is in exactly one location in every snapshot (a full snapshot),
    or build_arrays_from_legacy raises;
  * home and place ids live in separate id spaces, so 1 can be both.

v2 uses OSM ids ("way/123") for places and may use text ids for homes, so ids are
renumbered here and the mapping is returned so results can be traced back.

DECISION: area, catchment_fj and capacity are left out (Simulation then uses its
defaults). gen_pop fills area/catchment_fj from SafeGraph; v2 has no source yet.

Command line, on a run saved by run_trace:
    python -m v2.papdata_v2 --run data/v2/runs/21550_42 [--simulation ../../Simulation]
"""
import argparse
import json
import re
from pathlib import Path

INT_LIKE = re.compile(r'^\d+$')

TOP_CATEGORY = {      # DECISION: readable labels for the map; Simulation does not read this
    'workplace': 'Workplace', 'grocery': 'Grocery', 'pharmacy': 'Pharmacy', 'clinic': 'Health care',
    'school': 'School', 'restaurant': 'Restaurant', 'park': 'Park', 'worship': 'Place of worship',
    'social': 'Social', 'community': 'Community',
}


def _numeric_ids(ids):
    """old id -> integer-like string. Keeps ids that already are numeric and unique."""
    ids = [str(i) for i in ids]
    if all(INT_LIKE.match(i) for i in ids) and len({int(i) for i in ids}) == len(ids):
        return {i: str(int(i)) for i in ids}
    return {old: str(new) for new, old in enumerate(ids, 1)}


def to_papdata(people, homes, places):
    """(papdata, id_map). id_map = {'people','homes','places'}: old id -> numeric id."""
    id_map = {'people': _numeric_ids(p.person_id for p in people),
              'homes': _numeric_ids(h.home_id for h in homes),
              'places': {place['osm_id']: str(i) for i, place in enumerate(places, 1)}}
    papdata = {'people': {}, 'homes': {}, 'places': {}}
    for home in homes:
        papdata['homes'][id_map['homes'][home.home_id]] = {
            'cbg': home.cbg, 'members': home.members,
            'latitude': home.latitude, 'longitude': home.longitude}
    for person in people:
        if person.home_id not in id_map['homes']:
            raise ValueError(f'person {person.person_id} lives in unknown home {person.home_id}')
        papdata['people'][id_map['people'][person.person_id]] = {
            'sex': person.sex, 'age': person.age,
            'home': id_map['homes'][person.home_id], 'home_cbg': person.home_cbg}
    for place in places:
        entry = {'label': place.get('name') or place['function'], 'cbg': place.get('cbg'),
                 'latitude': place['latitude'], 'longitude': place['longitude'],
                 'top_category': TOP_CATEGORY.get(place['function'], place['function'].title()),
                 'osm_id': place['osm_id']}                       # extra: trace back to OSM
        if place.get('school_level'):
            entry['school_level'] = place['school_level']
        papdata['places'][id_map['places'][place['osm_id']]] = entry
    return papdata, id_map


def to_patterns(patterns, id_map):
    """Hourly snapshots from mesa_model with every id renumbered to match papdata."""
    out = {}
    for minute in sorted(patterns, key=int):
        step = patterns[minute]
        out[str(minute)] = {
            kind: {id_map[kind][str(location)]: sorted((id_map['people'][str(p)] for p in members), key=int)
                   for location, members in step[kind].items()}
            for kind in ('homes', 'places')}
    return out


def convert_run(people, homes, places, patterns):
    """(papdata, patterns, id_map) ready for FullstackClient.upload_patterns."""
    papdata, id_map = to_papdata(people, homes, places)
    return papdata, to_patterns(patterns, id_map), id_map


def validate(papdata, patterns, limit=10):
    """Problems Simulation or the codec would hit, as a list of strings (empty = ok)."""
    problems = []

    def add(text):
        if len(problems) < limit:
            problems.append(text)

    for table in ('people', 'homes', 'places'):
        for key in papdata.get(table, {}):
            if not INT_LIKE.match(str(key)):
                add(f'{table} id {key!r} is not an integer-like string')
    for pid, person in papdata['people'].items():
        if person.get('sex') not in (0, 1) or not isinstance(person.get('age'), int):
            add(f'person {pid} has sex={person.get("sex")!r} age={person.get("age")!r}')
        if str(person.get('home')) not in papdata['homes']:
            add(f'person {pid} has home {person.get("home")!r} that is not in homes (Simulation drops them)')
    for plid, place in papdata['places'].items():
        for field in ('label', 'latitude', 'longitude'):
            if place.get(field) is None:
                add(f'place {plid} has no {field}')
    people = set(papdata['people'])
    last = 0
    for minute in sorted(patterns, key=int):
        if int(minute) <= last or int(minute) % 60:
            add(f'timestep {minute} is not an increasing multiple of 60')
        last = int(minute)
        seen = {}
        for kind, table in (('homes', papdata['homes']), ('places', papdata['places'])):
            for location, members in patterns[minute][kind].items():
                if location not in table:
                    add(f'minute {minute}: {kind[:-1]} {location} is not in papdata')
                for pid in members:
                    seen[pid] = seen.get(pid, 0) + 1
        if set(seen) != people or any(n != 1 for n in seen.values()):
            add(f'minute {minute}: not a full snapshot ({len(people - set(seen))} people missing, '
                f'{sum(n > 1 for n in seen.values())} in two places)')
    return problems


def binary_roundtrip(papdata, patterns):
    """Encode with the Algorithms codec (what the uploader sends) and decode it again.
    Raises if the decoded snapshots differ. Returns the encoded size in bytes."""
    from patterns_codec import build_arrays_from_legacy, decode_patterns_binary, encode_patterns_binary
    arrays = build_arrays_from_legacy(patterns, papdata)
    blob = encode_patterns_binary(*arrays)
    decoded = decode_patterns_binary(blob)
    for minute, step in decoded.items():
        want = patterns[minute]
        for kind in ('homes', 'places'):
            got = {k: sorted(v, key=int) for k, v in step[kind].items()}
            if got != {k: sorted(v, key=int) for k, v in want[kind].items()}:
                raise ValueError(f'binary round trip changed {kind} at minute {minute}')
    return len(blob)


def simulate(papdata, patterns, simulation_dir, hours, infected=5, seed=1):
    """Run Simulation's own SimulationRunner on this town, no Fullstack or network.

    The patterns go through the same path as production: encoded with the
    Algorithms codec, decoded by Simulation's codec, then handed to the runner as
    the data_loader result. Returns {'infected_by_hour': [...], 'error': ...}.
    """
    import sys
    sys.path.insert(0, str(Path(simulation_dir).resolve()))
    from simulator.patterns_codec import decode_patterns_binary as simulation_decode
    from simulator.runner import SimulationRunner
    from patterns_codec import build_arrays_from_legacy, encode_patterns_binary

    binary = simulation_decode(encode_patterns_binary(*build_arrays_from_legacy(patterns, papdata)))
    simdata = {'czone_id': 1, 'length': hours * 60, 'randseed': False, 'random_seed': seed,
               'initial_infected_count': infected, 'dmp_mode': 'off',
               'interventions': [{'time': 0, 'mask': 0.0, 'vaccine': 0.0, 'capacity': 1.0,
                                  'lockdown': 0.0, 'selfiso': 0.0}]}
    runner = SimulationRunner(simdata, enable_logging=False,
                              data_loader=lambda url, timeout=None: (papdata, binary))
    result = runner.run()
    if 'error' in result:
        return {'error': result['error']}
    steps = result['result']
    ever = set()
    counts = []
    for minute in sorted(steps, key=int):
        for variant_map in steps[minute].values():
            ever.update(variant_map)
        counts.append(len(ever))
    return {'error': None, 'timesteps': len(steps), 'ever_infected_by_hour': counts,
            'seeded': result['metadata']['initial_infected_ids']}


def main():
    from . import schedule  # noqa: F401  (keeps the package import consistent with run_trace)
    from .schema import Home, Person
    from .storage import expand_moves, load_run

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run', required=True, help='folder written by run_trace')
    parser.add_argument('--simulation', help='path to the Simulation repo; also runs its SimulationRunner')
    parser.add_argument('--infected', type=int, default=5)
    args = parser.parse_args()

    run = load_run(args.run)
    hours = run['meta']['hours']
    people = [Person(**p) for p in run['people']]
    homes = [Home(**h) for h in run['homes']]
    papdata, patterns, id_map = convert_run(people, homes, run['places'], expand_moves(run['moves'], hours))

    problems = validate(papdata, patterns)
    print(f'{len(papdata["people"])} people, {len(papdata["homes"])} homes, {len(papdata["places"])} places, '
          f'{len(patterns)} timesteps')
    print('contract check:', 'ok' if not problems else '\n  ' + '\n  '.join(problems))
    if problems:
        raise SystemExit(1)
    print(f'binary round trip: ok ({binary_roundtrip(papdata, patterns):,} bytes)')

    out = Path(args.run) / 'simulation'
    out.mkdir(exist_ok=True)
    for name, data in (('papdata', papdata), ('patterns', patterns), ('id_map', id_map)):
        (out / f'{name}.json').write_text(json.dumps(data, separators=(',', ':')))
    print(f'wrote {out}')

    if args.simulation:
        print('Simulation run:', simulate(papdata, patterns, args.simulation, hours, args.infected))


if __name__ == '__main__':
    main()
