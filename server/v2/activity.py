"""Compact hourly activity totals and occupancy, without individual traces over HTTP."""


def build_activity(people, homes, places, moves, hours):
    locations = {}
    home_locations = {}
    centers = {}
    for home in homes:
        key = f'home:{home.cbg}'
        home_locations[home.home_id] = key
        center = centers.setdefault(key, [0, 0, 0])
        center[0] += home.longitude
        center[1] += home.latitude
        center[2] += 1
        locations[key] = {'name': f'Homes · {home.cbg}', 'category': 'home'}
    for key, (lon, lat, n) in centers.items():
        locations[key].update(longitude=lon / n, latitude=lat / n)
    for place in places:
        locations[f'place:{place["osm_id"]}'] = {
            'name': place.get('name') or place['function'],
            'category': place['function'],
            'longitude': place['longitude'], 'latitude': place['latitude'],
        }
    frames = [{'hour': h, 'home': 0, 'work': 0, 'school': 0, 'other': 0, 'occupancy': {}}
              for h in range(1, hours + 1)]
    for person in people:
        history = moves.get(person.person_id, [])
        for index, (minute, kind, location) in enumerate(history):
            end = history[index + 1][0] if index + 1 < len(history) else (hours + 1) * 60
            key = home_locations[location] if kind == 'home' else f'place:{location}'
            category = ('home' if kind == 'home' else
                        'work' if person.role == 'worker' and location == person.work_osm_id else
                        'school' if person.role == 'student' and location == person.school_osm_id else 'other')
            for hour in range(max(1, minute // 60), min(hours + 1, end // 60)):
                frame = frames[hour - 1]
                frame[category] += 1
                frame['occupancy'][key] = frame['occupancy'].get(key, 0) + 1
    return {'locations': locations, 'frames': frames}
