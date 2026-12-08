from v2.activity import build_activity
from v2.schema import Home, Person


def test_activity_counts_assignments_and_aggregates_homes():
    people = [Person('1', '1', 'a', 0, 30, 'worker', work_osm_id='w'),
              Person('2', '2', 'a', 1, 10, 'student', school_osm_id='s')]
    homes = [Home('1', 'a', 39, -79), Home('2', 'a', 39.2, -79.2)]
    places = [{'osm_id': key, 'function': function, 'latitude': 39, 'longitude': -79}
              for key, function in [('w', 'workplace'), ('s', 'school'), ('g', 'grocery')]]
    moves = {'1': [[60, 'home', '1'], [120, 'place', 'w'], [180, 'place', 'g']],
             '2': [[60, 'home', '2'], [120, 'place', 's']]}
    result = build_activity(people, homes, places, moves, 3)
    frames = result['frames']
    assert frames[0]['occupancy'] == {'home:a': 2}
    assert frames[1]['work'] == frames[1]['school'] == 1
    assert frames[2]['other'] == frames[2]['school'] == 1
    for frame in frames:
        assert sum(frame[k] for k in ('home', 'work', 'school', 'other')) == 2
        assert sum(frame['occupancy'].values()) == 2
    assert result['locations']['home:a']['latitude'] == 39.1
