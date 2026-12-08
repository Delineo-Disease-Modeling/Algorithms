"""v2 Mesa model: every person is somewhere every hour, following schedule.py.

One Mesa step = one hour. Every person is placed somewhere every step, because
the existing patterns format needs a full snapshot. Snapshots are keyed by
cumulative minutes ("60", "120", ...) like gen_patterns. Output shape:
    {"60": {"homes": {home_id: [person_id]}, "places": {osm_id: [person_id]}}, ...}
Place keys are OSM IDs here; converting them to the numeric place IDs the
existing papdata/codec require is a later step.

The rules (work, school, errands, social and community trips, weekends, kids
following adults) live in schedule.py. Without homes and places only the work
rule can fire, since every other trip needs a place to go to.

DECISIONS still open: calibration against gen_patterns, out_of_zone workers.
"""
from datetime import timedelta

from mesa import Agent, Model

from .schedule import DayPlanner


class PersonAgent(Agent):
    def __init__(self, model, person):
        super().__init__(model)
        self.person = person
        self.kind, self.location = 'home', person.home_id

    def step(self):
        self.kind, self.location = self.model.planner.location(self.person, self.model.when)


class TownModel(Model):
    def __init__(self, people, start, seed=42, homes=None, places=None):
        super().__init__()
        self.start, self.when = start, start
        self.planner = DayPlanner(people, homes, places, seed)
        self.patterns = {}
        for person in people:
            PersonAgent(self, person)

    def step(self):
        self.when += timedelta(hours=1)
        self.agents.do('step')
        homes, places = {}, {}
        for agent in self.agents:
            bucket = places if agent.kind == 'place' else homes
            bucket.setdefault(agent.location, []).append(agent.person.person_id)
        self.patterns[str(int((self.when - self.start).total_seconds() // 60))] = {
            'homes': homes, 'places': places}


def run_patterns(people, start, hours, seed=42, homes=None, places=None, progress_callback=None):
    if progress_callback:
        progress_callback('Creating Mesa person agents...', 0)
    model = TownModel(people, start, seed, homes, places)
    for hour in range(hours):
        model.step()
        if progress_callback:
            progress_callback(f'Running Mesa schedule: hour {hour + 1} of {hours}', (hour + 1) / hours)
    return model.patterns
