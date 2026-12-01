"""Run storage: moves instead of hourly snapshots, with exact round trips. No network."""
from test_v2_schedule import MONDAY, PLACES, anchored

from v2.storage import expand_moves, load_run, person_moves, run_metadata, save_run


def normalized(patterns):
    return {m: {k: {loc: sorted(ids) for loc, ids in bucket.items()} for k, bucket in step.items()}
            for m, step in patterns.items()}


def week():
    from v2.mesa_model import run_patterns
    people, homes = anchored()
    return people, homes, run_patterns(people, MONDAY, 24 * 7, seed=3, homes=homes, places=PLACES)


def test_moves_rebuild_the_exact_snapshots():
    _, _, patterns = week()
    moves = person_moves(patterns)
    assert normalized(expand_moves(moves, 24 * 7)) == normalized(patterns)
    assert all(history[0][0] == 60 for history in moves.values())   # everyone's first spot
    assert len(str(moves)) < len(str(patterns)) / 3                  # several times smaller


def test_save_and_load_run(tmp_path):
    people, homes, patterns = week()
    meta = run_metadata(3, MONDAY, 24 * 7, people, homes, PLACES, {'zip': '00000'})
    assert meta['schedule_settings']['WORSHIP_SHARE'] == 0.25
    assert meta['schedule_settings']['WORK_HOURS'] == [9, 17]
    sizes = save_run(tmp_path / 'run', meta, people, homes, PLACES, person_moves(patterns))
    assert set(sizes) == {'meta', 'people', 'homes', 'places', 'moves'}
    run = load_run(tmp_path / 'run')
    assert run['meta']['seed'] == 3 and run['meta']['zip'] == '00000'
    assert len(run['people']) == len(people) and run['places'] == PLACES
    assert normalized(expand_moves(run['moves'], 24 * 7)) == normalized(patterns)
