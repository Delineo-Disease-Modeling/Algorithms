"""How much do movement results move when the seed or a rule setting changes?

From Algorithms/server:
    python -m v2.sensitivity --demo                       # small made-up town, no network
    python -m v2.sensitivity --run data/v2/runs/21550_42  # a town saved by run_trace

Two checks, each on one simulated week:
  1. Seeds: same town, different seeds. Outputs should barely change (low spread).
  2. Settings: each trip probability in schedule.py raised and lowered by 20%.
     Elasticity = % change in an output / % change in the setting. Around 1 or
     below is expected; above 2 means the model is overly sensitive to it.
Outputs: trips per person per day, share of hours away from home, and average
number of other people sharing a place with someone who is out.
Writes the full report as JSON next to the run (or to data/v2/sensitivity_demo.json).
"""
import argparse
import json
import random
import statistics
from datetime import datetime

from . import CACHE_DIR, schedule
from .mesa_model import run_patterns
from .schema import Home, Person
from .storage import load_run

START = datetime(2026, 10, 12)   # a Monday
HOURS = 24 * 7
OVERLY_SENSITIVE = 2.0           # DECISION: elasticity above this gets flagged
METRICS = ('trips_per_person_day', 'share_hours_away', 'avg_others_at_place')


def trip_settings():
    """The schedule.py constants that are probabilities (0 < value < 1)."""
    return sorted(name for name, value in vars(schedule).items()
                  if name.isupper() and isinstance(value, float) and 0 < value < 1
                  and name != 'MIN_DISTANCE_KM')


def measure(patterns, n_people):
    trips = away = 0
    others = []
    last = {}
    for minute in sorted(patterns, key=int):
        step = patterns[minute]
        for location, members in step['places'].items():
            away += len(members)
            others.extend([len(members) - 1] * len(members))
            for pid in members:
                if last.get(pid) != location:
                    trips += 1
                last[pid] = location
        for members in step['homes'].values():
            for pid in members:
                last[pid] = None
    days = len(patterns) / 24
    return {
        'trips_per_person_day': trips / n_people / days,
        'share_hours_away': away / (n_people * len(patterns)),
        'avg_others_at_place': statistics.fmean(others) if others else 0.0,
    }


def run_once(people, homes, places, seed):
    # Re-pick schools and worship each run, so settings used there (WORSHIP_SHARE) count too.
    people, _ = schedule.assign_anchors(people, homes, places, seed)
    return measure(run_patterns(people, START, HOURS, seed, homes, places), len(people))


def summarize(results):
    out = {}
    for metric in METRICS:
        values = [r[metric] for r in results]
        mean = statistics.fmean(values)
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        out[metric] = {'mean': mean, 'sd': sd, 'cv': sd / mean if mean else 0.0}
    return out


def check(people, homes, places, seeds=5, settings_seeds=3, change=0.2):
    seed_list = list(range(1, seeds + 1))
    by_seed = [run_once(people, homes, places, s) for s in seed_list]
    baseline = summarize(by_seed)
    base_means = {m: statistics.fmean(r[m] for r in by_seed[:settings_seeds]) for m in METRICS}

    settings = {}
    for name in trip_settings():
        original = getattr(schedule, name)
        row = {}
        for direction in (-change, change):
            setattr(schedule, name, min(1.0, original * (1 + direction)))
            try:
                runs = [run_once(people, homes, places, s) for s in seed_list[:settings_seeds]]
            finally:
                setattr(schedule, name, original)
            for metric in METRICS:
                mean = statistics.fmean(r[metric] for r in runs)
                pct = (mean - base_means[metric]) / base_means[metric] if base_means[metric] else 0.0
                row.setdefault(metric, {})['up' if direction > 0 else 'down'] = pct
        for metric in METRICS:
            up, down = row[metric]['up'], row[metric]['down']
            row[metric]['elasticity'] = (up - down) / (2 * change)
        settings[name] = row
    flagged = [(name, metric, round(row[metric]['elasticity'], 2))
               for name, row in settings.items() for metric in METRICS
               if abs(row[metric]['elasticity']) > OVERLY_SENSITIVE]
    return {'seeds': seed_list, 'baseline': baseline, 'settings': settings, 'flagged': flagged}


def demo_town(households=250, seed=0):
    """Small made-up town around one point: homes, a few of each place, mixed households."""
    rng = random.Random(seed)
    center = (39.30, -76.60)
    jitter = lambda: (center[0] + rng.uniform(-0.02, 0.02), center[1] + rng.uniform(-0.02, 0.02))
    places = []
    counts = {'workplace': 40, 'grocery': 8, 'pharmacy': 4, 'clinic': 3, 'restaurant': 15, 'social': 8,
              'community': 4, 'park': 6, 'worship': 6}
    for function, n in counts.items():
        for i in range(n):
            lat, lon = jitter()
            places.append({'osm_id': f'{function}/{i}', 'function': function, 'cbg': 'demo',
                           'latitude': lat, 'longitude': lon, 'school_level': None})
    for level, n in (('preschool', 3), ('k12', 4), ('college', 1)):
        for i in range(n):
            lat, lon = jitter()
            places.append({'osm_id': f'school/{level}{i}', 'function': 'school', 'cbg': 'demo',
                           'latitude': lat, 'longitude': lon, 'school_level': level})
    workplaces = [p['osm_id'] for p in places if p['function'] == 'workplace']
    homes, people, pid = [], [], 0
    for h in range(households):
        lat, lon = jitter()
        home_id = f'H{h}'
        homes.append(Home(home_id, 'demo', lat, lon))
        ages = [rng.randint(25, 60)]
        if rng.random() < 0.6:
            ages.append(max(18, ages[0] + rng.randint(-5, 5)))
        if ages[0] < 55 and rng.random() < 0.45:
            ages += [rng.randint(0, 17) for _ in range(rng.randint(1, 3))]
        if rng.random() < 0.15:
            ages = [rng.randint(65, 90)]
        elif rng.random() < 0.10:   # students sharing a place
            ages = [rng.randint(18, 22) for _ in range(rng.randint(1, 3))]
        for age in ages:
            pid += 1
            if age < 5:
                role, level = ('student', 'preschool') if rng.random() < 0.4 else ('home', None)
            elif age < 18:
                role, level = 'student', 'k12'
            elif age < 23 and rng.random() < 0.6:
                role, level = 'student', 'college'
            elif age < 65 and rng.random() < 0.75:
                role, level = 'worker', None
            else:
                role, level = 'home', None
            work = rng.choice(workplaces) if role == 'worker' else None
            people.append(Person(str(pid), home_id, 'demo', rng.randint(0, 1), age, role,
                                 work_osm_id=work, work_type='poi' if work else None, school_level=level))
    return people, homes, places


def town_from_run(folder):
    run = load_run(folder)
    people = [Person(**p) for p in run['people']]
    homes = [Home(**h) for h in run['homes']]
    return people, homes, run['places']


def print_report(report):
    print('Seeds (same town, different random draws), one week:')
    for metric, s in report['baseline'].items():
        print(f'  {metric:22} mean {s["mean"]:.3f}   spread (sd/mean) {s["cv"]:.1%}')
    print('\nEach setting raised/lowered 20%: elasticity (% output change / % setting change)')
    print(f'  {"setting":28}' + ''.join(f'{m:>24}' for m in METRICS))
    for name, row in report['settings'].items():
        print(f'  {name:28}' + ''.join(f'{row[m]["elasticity"]:>24.2f}' for m in METRICS))
    if report['flagged']:
        print(f'\nOverly sensitive (elasticity above {OVERLY_SENSITIVE}):')
        for name, metric, value in report['flagged']:
            print(f'  {name} -> {metric}: {value}')
    else:
        print(f'\nNothing above elasticity {OVERLY_SENSITIVE}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--demo', action='store_true', help='use a small made-up town (no network)')
    source.add_argument('--run', help='folder written by run_trace (people/homes/places)')
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--settings-seeds', type=int, default=3)
    args = parser.parse_args()

    people, homes, places = demo_town() if args.demo else town_from_run(args.run)
    report = check(people, homes, places, args.seeds, args.settings_seeds)
    print_report(report)
    path = (CACHE_DIR / 'sensitivity_demo.json') if args.demo else (CACHE_DIR / 'runs' / args.run.rstrip('/').split('/')[-1] / 'sensitivity.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1))
    print(f'\nWrote {path}')


if __name__ == '__main__':
    main()
