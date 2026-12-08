import math
import re

from flask import Blueprint, jsonify, request

from .lodes import COMMUTING_COVERAGE_TARGET


def create_blueprint(service):
    blueprint = Blueprint('v2_regions', __name__, url_prefix='/v2')

    @blueprint.post('/region')
    def region():
        payload = request.get_json(silent=True)
        if (not isinstance(payload, dict) or 'zip_code' not in payload
                or set(payload) - {'zip_code', 'coverage_percent'}):
            return jsonify(message='Provide zip_code and an optional coverage_percent.'), 400
        zip_code = payload['zip_code']
        if not isinstance(zip_code, str) or not re.fullmatch(r'[0-9]{5}', zip_code):
            return jsonify(message='zip_code must be exactly five digits.'), 400
        coverage_percent = payload.get('coverage_percent', COMMUTING_COVERAGE_TARGET * 100)
        if (isinstance(coverage_percent, bool) or not isinstance(coverage_percent, (int, float))
                or not 0 <= coverage_percent <= 100 or not math.isfinite(coverage_percent)):
            return jsonify(message='coverage_percent must be a number from 0 to 100.'), 400
        return jsonify(clustering_id=service.start_region_job(zip_code, coverage_percent / 100))

    @blueprint.post('/population')
    def population():
        payload = request.get_json(silent=True)
        if (not isinstance(payload, dict) or 'preview_id' not in payload
                or set(payload) - {'preview_id', 'seed'}):
            return jsonify(message='Provide preview_id and an optional integer seed.'), 400
        preview_id, seed = payload['preview_id'], payload.get('seed', 42)
        if type(preview_id) is not int or preview_id <= 0:
            return jsonify(message='preview_id must be a positive integer.'), 400
        if type(seed) is not int or not 0 <= seed <= 4294967295:
            return jsonify(message='seed must be an integer from 0 to 4294967295.'), 400
        try:
            job_id = service.start_population_job(preview_id, seed)
        except ValueError as exc:
            return jsonify(message=str(exc)), 409
        return jsonify(clustering_id=job_id)

    @blueprint.post('/places')
    def places():
        payload = request.get_json(silent=True)
        if (not isinstance(payload, dict) or set(payload) != {'preview_id'}
                or type(payload['preview_id']) is not int or payload['preview_id'] <= 0):
            return jsonify(message='Provide preview_id as a positive integer.'), 400
        preview_id = payload['preview_id']
        try:
            return jsonify(clustering_id=service.start_places_job(preview_id))
        except ValueError as exc:
            return jsonify(message=str(exc)), 409

    @blueprint.post('/agents')
    @blueprint.post('/town')
    def town():
        payload = request.get_json(silent=True)
        if (not isinstance(payload, dict) or not {'places_id', 'census_id'} <= payload.keys()
                or set(payload) - {'places_id', 'census_id', 'seed', 'hours', 'allow_incomplete_map'}):
            return jsonify(message='Provide places_id, census_id and optional seed and hours.'), 400
        allow_incomplete_map = payload.get('allow_incomplete_map', False)
        if type(allow_incomplete_map) is not bool:
            return jsonify(message='allow_incomplete_map must be a boolean.'), 400
        census_id = payload['census_id']
        if type(census_id) is not int or census_id <= 0:
            return jsonify(message='census_id must be a positive integer.'), 400
        places_id, seed, hours = payload['places_id'], payload.get('seed'), payload.get('hours', 48)
        if type(places_id) is not int or places_id <= 0:
            return jsonify(message='places_id must be a positive integer.'), 400
        if seed is not None and (type(seed) is not int or not 0 <= seed <= 4294967295):
            return jsonify(message='seed must be an integer from 0 to 4294967295.'), 400
        if type(hours) is not int or not 1 <= hours <= 24 * 14:
            return jsonify(message='hours must be a whole number from 1 to 336.'), 400
        try:
            return jsonify(clustering_id=service.start_town_job(places_id, census_id, seed, None if request.path.endswith('/agents') else hours, allow_incomplete_map))
        except ValueError as exc:
            return jsonify(message=str(exc)), 409

    @blueprint.get('/town/<int:job_id>/activity')
    def activity(job_id):
        try:
            return jsonify(service.get_activity(job_id))
        except ValueError as exc:
            return jsonify(message=str(exc)), 404

    return blueprint
