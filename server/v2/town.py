"""Glue for a first end-to-end run: people -> workplaces -> Mesa movement -> a readable trace.

Used by both the HTTP job (service.start_town_job, POST /v2/town) and the command
line runner (python -m v2.run_trace). Inputs are the outputs of earlier v2 steps:
the census_inputs ``census`` dict, CBG polygons, OSM places and home points, and
LODES flows.
"""
from datetime import datetime

from .commute import assign_workplaces
from .people import attach_workplaces, build_population, worker_counts
from .schedule import assign_anchors


def generate_town(census, geometries, places, home_points, flows, seed=42, progress_callback=None):
    """People and homes with workplaces attached. Returns (people, homes, summary)."""
    people, homes, population_summary = build_population(
        census, geometries, home_points, seed,
        (lambda message, fraction: progress_callback(message, fraction * 0.7)) if progress_callback else None)
    if progress_callback:
        progress_callback('Assigning workplaces from commuting flows...', 0.72)
    assignments, commute_summary = assign_workplaces(
        worker_counts(people), flows, places, set(census['block_groups']), seed)
    people = attach_workplaces(people, assignments)
    if progress_callback:
        progress_callback('Assigning school and household worship anchors...', 0.88)
    people, anchor_summary = assign_anchors(people, homes, places, seed)
    summary = {'population': population_summary, 'commute': commute_summary,
               'anchors': anchor_summary, 'places': len(places)}
    if progress_callback:
        progress_callback('People, households and anchors ready.', 1.0)
    return people, homes, summary


def run_movement(people, hours=48, start=datetime(2026, 10, 12), seed=42, homes=None, places=None, progress_callback=None):
    """Run the Mesa model. ``start`` should be midnight; the default is a Monday.

    Pass homes and places so errand, school and social trips have somewhere to go;
    without them only the work rule fires.
    """
    from .mesa_model import run_patterns   # Mesa is only needed for this step
    return run_patterns(people, start, hours, seed, homes, places, progress_callback)


def sample_trace(people, patterns, workers=5, others=2):
    """Where a few people are over time, as location changes only.

    Returns {person_id: {'role', 'work_type', 'moves': [[minute, 'home'|'place', location_id]]}}.
    Picks workers with a matched OSM workplace first, so the trace shows movement,
    then ``others`` non-workers spread across students, retirees, adults at home and kids.
    """
    from .schedule import person_type
    chosen = [p for p in people if p.work_type == 'poi'][:workers]
    groups = {}
    for person in people:
        if person.role != 'worker':
            groups.setdefault(person_type(person), []).append(person)
    queues = [groups[k] for k in sorted(groups)]
    while len(chosen) < workers + others and any(queues):
        for queue in queues:
            if queue and len(chosen) < workers + others:
                chosen.append(queue.pop(0))
    from .storage import person_moves
    moves = person_moves(patterns, {p.person_id for p in chosen})
    return {p.person_id: {'role': p.role, 'work_type': p.work_type, 'moves': moves.get(p.person_id, [])}
            for p in chosen}
