"""Saving a v2 run: inputs once, movement as moves, plus what's needed to rerun it.

Upstream:  people/homes from town.generate_town, places from places.py, hourly
           snapshots from mesa_model.run_patterns.
Downstream: run_trace.py and service.py keep runs in this form; expand_moves
           rebuilds the hourly snapshots exactly when a consumer needs them
           (e.g. the later papdata/patterns conversion).

A run folder holds:
  meta.json    seed, start, hours, counts, and every schedule.py setting used
  people.json, homes.json, places.json    inputs, stored once
  moves.json   person_id -> [[minute, 'home'|'place', location_id], ...]
               (only when the location changes; minute 60 is everyone's first spot)
Hourly snapshots repeat "still at home" for most people most hours, so moves
are several times smaller and lose nothing.
"""
import json
from dataclasses import asdict
from pathlib import Path

from . import schedule

FILES = ('meta', 'people', 'homes', 'places', 'moves')


def person_moves(patterns, person_ids=None):
    """Hourly snapshots -> person_id -> location changes. person_ids limits who's kept."""
    wanted = None if person_ids is None else set(person_ids)
    moves = {}
    for minute in sorted(patterns, key=int):
        step = patterns[minute]
        for kind, bucket in (('home', step['homes']), ('place', step['places'])):
            for location, members in bucket.items():
                for pid in members:
                    if wanted is not None and pid not in wanted:
                        continue
                    history = moves.setdefault(pid, [])
                    if not history or history[-1][1:] != [kind, location]:
                        history.append([int(minute), kind, location])
    return moves


def expand_moves(moves, hours, step_minutes=60):
    """Rebuild the hourly snapshots (mesa_model output format) from moves."""
    patterns = {str(m): {'homes': {}, 'places': {}} for m in range(step_minutes, hours * step_minutes + 1, step_minutes)}
    for pid, history in moves.items():
        for i, (start, kind, location) in enumerate(history):
            end = history[i + 1][0] if i + 1 < len(history) else hours * step_minutes + 1
            for minute in range(start, end, step_minutes):
                key = str(minute)
                if key in patterns:
                    bucket = patterns[key]['places' if kind == 'place' else 'homes']
                    bucket.setdefault(location, []).append(pid)
    for step in patterns.values():   # same member order as mesa_model (sorted ids)
        for bucket in step.values():
            for members in bucket.values():
                members.sort(key=lambda p: (len(p), p))
    return patterns


def schedule_settings():
    """Every rule setting in schedule.py (the UPPER_CASE constants), JSON-ready."""
    settings = {}
    for name, value in vars(schedule).items():
        if name.isupper() and isinstance(value, (int, float, tuple, range)):
            settings[name] = list(value) if isinstance(value, (tuple, range)) else value
    return settings


def run_metadata(seed, start, hours, people, homes, places, extra=None):
    meta = {
        'seed': seed,
        'start': start.isoformat(),
        'hours': hours,
        'counts': {'people': len(people), 'homes': len(homes), 'places': len(places)},
        'schedule_settings': schedule_settings(),
    }
    meta.update(extra or {})
    return meta


def save_run(folder, meta, people, homes, places, moves):
    """Write the five run files; returns {file: bytes written}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = {'meta': meta, 'people': [asdict(p) for p in people], 'homes': [asdict(h) for h in homes],
            'places': places, 'moves': moves}
    sizes = {}
    for name in FILES:
        text = json.dumps(data[name], separators=(',', ':'))
        (folder / f'{name}.json').write_text(text)
        sizes[name] = len(text)
    return sizes


def load_run(folder):
    folder = Path(folder)
    return {name: json.loads((folder / f'{name}.json').read_text()) for name in FILES}
