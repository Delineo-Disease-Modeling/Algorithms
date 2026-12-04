"""Schedule rules (schedule.py + mesa_model.py) on a small hand-built town. No network."""
import random
from datetime import datetime

import pytest

from v2.places import classify_tags
from v2 import schedule
from v2.schedule import DayPlanner, PlaceIndex, assign_anchors, person_type
from v2.schema import Home, Person

CBG = '240230001001'
MONDAY, SATURDAY, SUNDAY = datetime(2026, 10, 12), datetime(2026, 10, 17), datetime(2026, 10, 18)


def place(osm_id, function, lat, lon, level=None):
    return {'osm_id': osm_id, 'function': function, 'cbg': CBG, 'latitude': lat, 'longitude': lon,
            'school_level': level}


PLACES = [
    place('work/1', 'workplace', 39.400, -79.400),
    place('school/k12', 'school', 39.401, -79.401, 'k12'),
    place('school/far', 'school', 39.500, -79.500, 'k12'),
    place('school/pre', 'school', 39.402, -79.402, 'preschool'),
    place('school/college', 'school', 39.403, -79.403, 'college'),
    place('grocery/1', 'grocery', 39.404, -79.404),
    place('pharmacy/1', 'pharmacy', 39.405, -79.405),
    place('clinic/1', 'clinic', 39.406, -79.406),
    place('food/1', 'restaurant', 39.407, -79.407),
    place('social/1', 'social', 39.408, -79.408),
    place('community/1', 'community', 39.409, -79.409),
    place('park/1', 'park', 39.410, -79.410),
    place('worship/1', 'worship', 39.411, -79.411),
]
FUNCTION = {p['osm_id']: p['function'] for p in PLACES}


def person(pid, home, age, role, **extra):
    return Person(person_id=str(pid), home_id=home, home_cbg=CBG, sex=0, age=age, role=role, **extra)


def town():
    """H1: working parents + k12 kid + toddler. H2: retiree. H3: college student + adult at home."""
    homes = [Home('H1', CBG, 39.405, -79.405), Home('H2', CBG, 39.406, -79.406),
             Home('H3', CBG, 39.407, -79.407)]
    people = [
        person(1, 'H1', 40, 'worker', work_osm_id='work/1', work_type='poi'),
        person(2, 'H1', 38, 'worker', work_osm_id='work/1', work_type='poi'),
        person(3, 'H1', 9, 'student', school_level='k12'),
        person(4, 'H1', 2, 'home'),
        person(5, 'H2', 70, 'home'),
        person(6, 'H3', 20, 'student', school_level='college'),
        person(7, 'H3', 45, 'home'),
    ]
    return people, homes


def anchored(seed=1):
    people, homes = town()
    people, _ = assign_anchors(people, homes, PLACES, seed)
    return people, homes


def at(planner, people, when):
    return {p.person_id: planner.location(p, when) for p in people}


def test_person_types():
    people, _ = town()
    assert [person_type(p) for p in people] == [
        'worker', 'worker', 'k12', 'child', 'retiree', 'college', 'adult_at_home']


def test_new_osm_place_types():
    assert classify_tags({'amenity': 'place_of_worship'}) == ('worship', None)
    assert classify_tags({'amenity': 'cafe'}) == ('restaurant', None)
    assert classify_tags({'amenity': 'library'}) == ('community', None)
    assert classify_tags({'leisure': 'playground'}) == ('park', None)
    assert classify_tags({'leisure': 'fitness_centre'}) == ('social', None)


def test_schools_are_random_but_match_level():
    people, _ = anchored()
    school = {p.person_id: p.school_osm_id for p in people}
    assert school['3'] in ('school/k12', 'school/far')
    assert school['6'] == 'school/college'
    homes = [Home(f'H{i}', CBG, 39.4, -79.4) for i in range(200)]
    kids, _ = assign_anchors([person(i, f'H{i}', 9, 'student', school_level='k12') for i in range(200)],
                             homes, PLACES)
    assert {k.school_osm_id for k in kids} == {'school/k12', 'school/far'}   # both get used
    assert school['1'] is None and school['4'] is None
    # A preschooler only goes to a preschool, never a k12 school.
    homes = [Home('H9', CBG, 39.4, -79.4)]
    tot, _ = assign_anchors([person(9, 'H9', 3, 'student', school_level='preschool')], homes,
                            [p for p in PLACES if p['osm_id'] != 'school/pre'])
    assert tot[0].school_osm_id is None


def test_weekday_core_hours():
    people, homes = anchored()
    planner = DayPlanner(people, homes, PLACES, seed=1)
    ten = at(planner, people, MONDAY.replace(hour=10))
    assert ten['1'] == ten['2'] == ('place', 'work/1')
    assert ten['3'] == ('place', people[2].school_osm_id)
    assert ten['6'] == ('place', 'school/college')
    night = at(planner, people, MONDAY.replace(hour=2))
    assert all(kind == 'home' for kind, _ in night.values())
    eight = at(planner, people, MONDAY.replace(hour=8))
    assert eight['3'] == ('place', people[2].school_osm_id) and eight['6'][0] == 'home'   # k12 starts at 8, college at 9


def test_toddler_follows_adults_on_trips_but_never_to_work():
    people, homes = anchored()
    planner = DayPlanner(people, homes, PLACES, seed=1)
    for day in range(12, 17):
        for hour in range(24):
            when = MONDAY.replace(day=day, hour=hour)
            adults = [planner.location(p, when) for p in people if p.home_id == 'H1' and p.age >= 18]
            kid = planner.location(people[3], when)
            if ('home', 'H1') in adults:
                assert kid == ('home', 'H1')
            assert kid != ('place', 'work/1')
            if kid != ('home', 'H1'):
                assert kid in adults          # out only with an adult on a trip


def test_toddler_goes_on_errand_with_parent_who_is_out(monkeypatch):
    monkeypatch.setattr(schedule, 'WORKER_GROCERY_AFTER_WORK', 1.0)
    homes = [Home('H1', CBG, 39.405, -79.405)]
    people = [person(1, 'H1', 30, 'worker', work_osm_id='work/1', work_type='poi'), person(2, 'H1', 1, 'home')]
    planner = DayPlanner(people, homes, PLACES, seed=1)
    evening = [(planner.location(people[0], MONDAY.replace(hour=h)),
                planner.location(people[1], MONDAY.replace(hour=h))) for h in (17, 18)]
    assert any(parent == kid == ('place', 'grocery/1') for parent, kid in evening)


def test_trips_only_go_to_the_right_kind_of_place():
    people, homes = anchored()
    planner = DayPlanner(people, homes, PLACES, seed=1)
    allowed = {
        '5': {'grocery', 'pharmacy', 'clinic', 'community'},          # retiree, weekday
        '7': {'grocery', 'pharmacy', 'clinic', 'community'},          # adult at home, weekday
    }
    for day in range(5):
        for hour in range(24):
            when = MONDAY.replace(day=12 + day, hour=hour)
            for p in people:
                kind, where = planner.location(p, when)
                if kind == 'place' and p.person_id in allowed:
                    assert FUNCTION[where] in allowed[p.person_id]
                if kind == 'place' and p.person_id in ('1', '2') and FUNCTION[where] != 'workplace':
                    assert (hour == 12 and FUNCTION[where] == 'restaurant') or \
                        (hour in (17, 18) and FUNCTION[where] == 'grocery')


def test_weekend_no_work_or_school_and_worship_together(monkeypatch):
    monkeypatch.setattr(schedule, 'WORSHIP_SHARE', 1.0)   # every household attends, to test the rule
    people, homes = anchored()
    planner = DayPlanner(people, homes, PLACES, seed=1)
    for day in (SATURDAY, SUNDAY):
        for hour in range(24):
            for p in people:
                kind, where = planner.location(p, day.replace(hour=hour))
                assert kind == 'home' or FUNCTION[where] not in ('workplace', 'school')
    for hour in (10, 11):
        assert all(planner.location(p, SUNDAY.replace(hour=hour)) == ('place', 'worship/1') for p in people)
    assert all(planner.location(p, SATURDAY.replace(hour=10)) != ('place', 'worship/1') for p in people)


def test_kids_copy_an_adult_on_weekends():
    people, homes = anchored()
    planner = DayPlanner(people, homes, PLACES, seed=3)
    for day in (SATURDAY, SUNDAY):
        kid = [planner.location(people[2], day.replace(hour=h)) for h in range(24)]
        adults = [[planner.location(people[i], day.replace(hour=h)) for h in range(24)] for i in (0, 1)]
        assert kid in adults


def test_trip_rates_roughly_match_params():
    """Over many retirees and weekdays, about 25% go to a community place."""
    homes = [Home(f'H{i}', CBG, 39.4 + i * 1e-4, -79.4) for i in range(400)]
    people = [person(i, f'H{i}', 70, 'home') for i in range(400)]
    planner = DayPlanner(people, homes, PLACES, seed=7)
    visits = 0
    for day in range(12, 17):
        for p in people:
            hours = [planner.location(p, MONDAY.replace(day=day, hour=h)) for h in (13, 14)]
            visits += ('place', 'community/1') in hours
    assert abs(visits / (400 * 5) - schedule.RETIREE_COMMUNITY) < 0.03


def test_nearest_k_and_distance_weighting():
    index = PlaceIndex([place(f'g/{i}', 'grocery', 39.4 + i * 0.01, -79.4) for i in range(15)])
    rng = random.Random(0)
    picks = [index.pick('grocery', (39.4, -79.4), rng) for _ in range(2000)]
    assert set(picks) <= {f'g/{i}' for i in range(10)}               # only the 10 nearest
    assert picks.count('g/0') > picks.count('g/9')                   # closer is more likely


def test_mesa_run_is_repeatable_and_uses_the_rules():
    pytest.importorskip('mesa')
    from v2.mesa_model import run_patterns
    people, homes = anchored()
    first = run_patterns(people, MONDAY, 48, seed=5, homes=homes, places=PLACES)
    assert first == run_patterns(people, MONDAY, 48, seed=5, homes=homes, places=PLACES)
    assert first != run_patterns(people, MONDAY, 48, seed=6, homes=homes, places=PLACES)
    ten_am = first['600']['places']
    assert '3' in ten_am[people[2].school_osm_id] and '6' in ten_am['school/college']
    assert sum(len(v) for v in first['600']['homes'].values()) + sum(len(v) for v in ten_am.values()) == len(people)


def test_one_household_change_leaves_everyone_else_alone():
    """Sensitivity: adding a household must not reshuffle other households' days."""
    people, homes = anchored()
    extra_home = Home('H99', CBG, 39.41, -79.41)
    extra = person(99, 'H99', 30, 'home')
    before = DayPlanner(people, homes, PLACES, seed=4)
    after = DayPlanner(people + [extra], homes + [extra_home], PLACES, seed=4)
    for day in range(12, 19):
        for hour in range(24):
            when = MONDAY.replace(day=day, hour=hour)
            for p in people:
                assert before.location(p, when) == after.location(p, when)
    # Same for anchors: schools and worship don't move when someone new is added.
    first, _ = assign_anchors(people, homes, PLACES, seed=4)
    second, _ = assign_anchors(people + [extra], homes + [extra_home], PLACES, seed=4)
    assert first == second[:len(first)]
