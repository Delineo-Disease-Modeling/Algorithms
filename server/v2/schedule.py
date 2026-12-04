"""Daily schedule rules: where each person is at each hour.

Upstream:  Person/Home records from people.py (role, age, school_level) with
           workplaces from commute.py, and OSM places from places.py.
Downstream: mesa_model.py asks DayPlanner.location(person, when) every step.

Who's who (Person.role + age):
  worker                          work 9-5 on weekdays at work_osm_id
  student, school_level k12       school 8-3 (preschool the same)
  student, school_level college   school 9-3
  home, 65+ / 18-64 / under 18    retiree / adult at home / child (stays with an adult)
Picked once (assign_anchors): a random school of the student's level, and a place
of worship for some households. Picked per trip: one of the nearest places of
that kind, weighted by 1 / distance.
Every hour of a day is planned at once per household, so kids can copy an adult.
Random draws: every household gets its own RNG per day (seed + home_id + date),
and every anchor draw its own (seed + home_id / person_id). Runs repeat exactly,
and adding, removing or changing one household leaves everyone else's draws
alone, so results move smoothly with small input changes (see sensitivity.py).
"""
import heapq
import math
import random
from dataclasses import replace

HOME = 'home'
PLACE = 'place'

WORKER, K12, PRESCHOOL, COLLEGE = 'worker', 'k12', 'preschool', 'college'
ADULT, RETIREE, CHILD = 'adult_at_home', 'retiree', 'child'

WORK_HOURS = (9, 17)       # [start, end); DECISION: placeholder, replace with a cited schedule
SCHOOL_HOURS = (8, 15)     # preschool and k12
COLLEGE_HOURS = (9, 15)
WEEKDAYS = range(5)
NEAREST = 10               # candidates per trip
NEAREST_PARKS = 5
MIN_DISTANCE_KM = 0.05     # so a place next door doesn't get infinite weight

# DECISION: trip odds are first guesses (planning doc, schedule tables).
WORKER_LUNCH = 0.15
WORKER_GROCERY_AFTER_WORK = 0.25
COLLEGE_LUNCH = 0.20
COLLEGE_AFTERNOON_ERRAND = 0.20
K12_PARK_AFTER_SCHOOL = 0.15
HOME_MORNING_ERRAND = 0.30
HOME_NOON_ERRAND = 0.25
ADULT_COMMUNITY = 0.15
RETIREE_COMMUNITY = 0.25
WEEKEND_GROCERY = 0.50
WEEKEND_HEALTH = 0.10      # pharmacy or clinic
WEEKEND_RESTAURANT = 0.30
WEEKEND_PARK = 0.25
WEEKEND_PARK_WITH_KIDS = 0.40
WEEKEND_SOCIAL = 0.20      # adults only, evening
WEEKEND_ERRAND_HOURS = (10, 18)
FOLLOW_AGE_WEEKEND = 12    # kids under this copy an adult's weekend day

# DECISION: share of households that attend weekly; check Pew/Gallup numbers for Maryland.
WORSHIP_SHARE = 0.25
WORSHIP_DAY = 6            # Sunday
WORSHIP_HOURS = (10, 12)


def person_type(person):
    if person.role == 'worker':
        return WORKER
    if person.role == 'student':
        return {'college': COLLEGE, 'preschool': PRESCHOOL}.get(person.school_level, K12)
    if person.age < 18:
        return CHILD
    return RETIREE if person.age >= 65 else ADULT


def distance_km(a, b):
    """Approximate distance between (lat, lon) points; fine at town scale."""
    lat = math.radians((a[0] + b[0]) / 2)
    dx = math.radians(b[1] - a[1]) * math.cos(lat)
    dy = math.radians(b[0] - a[0])
    return 6371.0 * math.hypot(dx, dy)


class PlaceIndex:
    """Places by function with nearest-k lookups. Places without coordinates are skipped."""

    def __init__(self, places):
        self.coords, self.by_function, self._cache = {}, {}, {}
        for place in places or ():
            lat, lon = place.get('latitude'), place.get('longitude')
            if lat is None or lon is None:
                continue
            self.coords[place['osm_id']] = (lat, lon)
            self.by_function.setdefault(place['function'], []).append(
                (place['osm_id'], (lat, lon), place.get('school_level')))

    def nearest(self, function, origin, k, school_level=None):
        """[(distance_km, osm_id)] for the k nearest places of a function."""
        if origin is None:
            return []
        key = (function, origin, k, school_level)
        if key not in self._cache:
            options = [(distance_km(origin, point), osm_id)
                       for osm_id, point, level in self.by_function.get(function, ())
                       if school_level is None or level == school_level]
            self._cache[key] = heapq.nsmallest(k, options)
        return self._cache[key]

    def pick(self, function, origin, rng, k=NEAREST):
        """One of the k nearest places, weighted by 1 / distance; None if there are none."""
        options = self.nearest(function, origin, k)
        if not options:
            return None
        weights = [1.0 / max(d, MIN_DISTANCE_KM) for d, _ in options]
        return rng.choices([osm_id for _, osm_id in options], weights=weights, k=1)[0]


def household_rng(seed, home_id, day=None):
    """Independent random stream for one household (and one day, if given)."""
    return random.Random(f'{seed}|{home_id}|{day.isoformat() if day else "anchors"}')


def _home_coords(homes):
    return {h.home_id: (h.latitude, h.longitude) for h in homes or ()}


def assign_anchors(people, homes, places, seed=42):
    """Students get their school; WORSHIP_SHARE of households get a place of worship.

    School: a random school with the student's school_level, else a random school of
    any level (k12/college only; a preschooler with no kindergarten stays home).
    DECISION: random for now, like workplaces; nearest-to-home is the next step.
    Worship: the place of worship nearest home, shared by every member.
    Returns (people, summary).
    """
    index = PlaceIndex(places)
    home_at = _home_coords(homes)
    worship_by_home = {}
    for home_id in {p.home_id for p in people}:
        if household_rng(seed, home_id).random() < WORSHIP_SHARE:
            nearest = index.nearest('worship', home_at.get(home_id), 1)
            if nearest:
                worship_by_home[home_id] = nearest[0][1]

    schools = {}
    for osm_id, _, level in index.by_function.get('school', ()):
        schools.setdefault(level, []).append(osm_id)
    all_schools = sorted(osm_id for ids in schools.values() for osm_id in ids)
    summary = {'students_with_school': 0, 'students_without_school': 0,
               'households_with_worship': len(worship_by_home)}
    updated = []
    for person in people:
        school = None
        if person.role == 'student':
            options = schools.get(person.school_level) or (
                [] if person.school_level == 'preschool' else all_schools)
            rng = random.Random(f'{seed}|school|{person.person_id}')
            school = rng.choice(options) if options else None
            summary['students_with_school' if school else 'students_without_school'] += 1
        updated.append(replace(person, school_osm_id=school,
                               worship_osm_id=worship_by_home.get(person.home_id)))
    return updated, summary


class DayPlanner:
    """Plans every person's 24 hours, one household and one day at a time."""

    def __init__(self, people, homes=None, places=None, seed=42):
        self.seed = seed
        self.index = PlaceIndex(places)
        self.home_at = _home_coords(homes)
        self.households = {}
        for person in people:
            self.households.setdefault(person.home_id, []).append(person)
        self._day, self._plans = None, {}

    def location(self, person, when):
        """('home', home_id) or ('place', osm_id) at a clock time."""
        if self._day != when.date():
            self._plans, self._day = self.plan_day(when.date()), when.date()
        return self._plans[person.person_id][when.hour]

    def plan_day(self, day):
        plans = {}
        for home_id, members in self.households.items():
            rng = household_rng(self.seed, home_id, day)
            plans.update(self._plan_household(members, day, rng))
        return plans

    def _origin(self, where):
        kind, ident = where
        return self.home_at.get(ident) if kind == HOME else self.index.coords.get(ident)

    def _trip(self, plan, hours, function, origin, rng, k=NEAREST, overwrite=False):
        """Send someone to a place of `function` for one hour picked from `hours`."""
        free = [h for h in hours if overwrite or plan[h][0] == HOME]
        if not free:
            return
        place = self.index.pick(function, origin, rng, k)
        if place is not None:
            plan[rng.choice(free)] = (PLACE, place)

    @staticmethod
    def _errand(rng):
        roll = rng.random()   # DECISION: grocery most of the time
        return 'grocery' if roll < 0.8 else 'pharmacy' if roll < 0.9 else 'clinic'

    def _plan_household(self, members, day, rng):
        weekday = day.weekday() in WEEKDAYS
        home = (HOME, members[0].home_id)
        home_point = self.home_at.get(members[0].home_id)
        plans, followers = {}, []
        for person in members:
            kind = person_type(person)
            plan = plans[person.person_id] = [home] * 24
            if weekday:
                if kind == CHILD:
                    followers.append(person)
                    continue
                self._weekday(person, kind, plan, home_point, rng)
                if kind == PRESCHOOL:
                    followers.append(person)   # with an adult outside preschool hours
            elif person.age < FOLLOW_AGE_WEEKEND:
                followers.append(person)
            else:
                has_kids = any(m.age < FOLLOW_AGE_WEEKEND for m in members)
                self._weekend(person, plan, home_point, rng, has_kids)

        if day.weekday() == WORSHIP_DAY and members[0].worship_osm_id:
            for plan in plans.values():   # the whole household goes together
                for hour in range(*WORSHIP_HOURS):
                    plan[hour] = (PLACE, members[0].worship_osm_id)

        adults = [m for m in members if m.age >= 18]
        for kid in followers:
            if adults:
                self._follow(kid, plans, adults, home, weekday, rng)
        return plans

    def _weekday(self, person, kind, plan, home_point, rng):
        if kind == WORKER:
            if person.work_type == 'poi' and person.work_osm_id:
                work = (PLACE, person.work_osm_id)
                for hour in range(*WORK_HOURS):
                    plan[hour] = work
                if rng.random() < WORKER_LUNCH:
                    self._trip(plan, [12], 'restaurant', self._origin(work), rng, overwrite=True)
            # DECISION: out_of_zone / unmatched / no_flows workers stay home in work hours.
            if rng.random() < WORKER_GROCERY_AFTER_WORK:
                self._trip(plan, [17, 18], 'grocery', home_point, rng)
        elif kind in (K12, PRESCHOOL, COLLEGE):
            if person.school_osm_id:
                school = (PLACE, person.school_osm_id)
                for hour in range(*(COLLEGE_HOURS if kind == COLLEGE else SCHOOL_HOURS)):
                    plan[hour] = school
                if kind == COLLEGE and rng.random() < COLLEGE_LUNCH:
                    self._trip(plan, [12], 'restaurant', self._origin(school), rng, overwrite=True)
            if kind == K12 and rng.random() < K12_PARK_AFTER_SCHOOL:
                self._trip(plan, [15, 16], 'park', home_point, rng, k=NEAREST_PARKS)
            if kind == COLLEGE and rng.random() < COLLEGE_AFTERNOON_ERRAND:
                self._trip(plan, [15, 16], self._errand(rng), home_point, rng)
        else:   # adult at home or retiree
            if rng.random() < HOME_MORNING_ERRAND:
                self._trip(plan, [9, 10, 11], self._errand(rng), home_point, rng)
            if rng.random() < HOME_NOON_ERRAND:
                self._trip(plan, [12], self._errand(rng), home_point, rng)
            if rng.random() < (RETIREE_COMMUNITY if kind == RETIREE else ADULT_COMMUNITY):
                self._trip(plan, [13, 14], 'community', home_point, rng)

    def _weekend(self, person, plan, home_point, rng, has_kids):
        errand_hours = list(range(*WEEKEND_ERRAND_HOURS))
        if rng.random() < WEEKEND_GROCERY:
            self._trip(plan, errand_hours, 'grocery', home_point, rng)
        if rng.random() < WEEKEND_HEALTH:
            self._trip(plan, errand_hours, rng.choice(('pharmacy', 'clinic')), home_point, rng)
        if rng.random() < WEEKEND_RESTAURANT:
            self._trip(plan, [rng.choice((12, 18))], 'restaurant', home_point, rng)
        if rng.random() < (WEEKEND_PARK_WITH_KIDS if has_kids else WEEKEND_PARK):
            self._trip(plan, [14, 15], 'park', home_point, rng, k=NEAREST_PARKS)
        if person.age >= 18 and rng.random() < WEEKEND_SOCIAL:
            self._trip(plan, [20, 21], 'social', home_point, rng)

    def _follow(self, kid, plans, adults, home, weekday, rng):
        plan = plans[kid.person_id]
        if not weekday:
            # Weekends: copy one adult's whole day (worship is already shared).
            plan[:] = plans[rng.choice(adults).person_id]
            return
        # Weekdays: stay home if any adult is home, else go along on an adult's trip.
        # Kids never come along to an adult's work or school hours (incl. a work lunch);
        # they stay home then. DECISION: childcare/daycare isn't modeled yet.
        for hour in range(24):
            if plan[hour] != home:      # preschool hours stay as planned
                continue
            if any(plans[a.person_id][hour] == home for a in adults):
                continue
            for adult in adults:
                if hour not in self._busy_hours(adult):
                    plan[hour] = plans[adult.person_id][hour]
                    break

    @staticmethod
    def _busy_hours(adult):
        kind = person_type(adult)
        if kind == WORKER and adult.work_type == 'poi' and adult.work_osm_id:
            return range(*WORK_HOURS)
        if kind == COLLEGE and adult.school_osm_id:
            return range(*COLLEGE_HOURS)
        return range(0)
