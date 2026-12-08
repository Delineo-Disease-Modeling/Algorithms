"""One-hop region expansion from cached LODES primary-job OD flows."""
from collections import Counter

from .data_store import V2DataStore
from . import GEOGRAPHY_YEAR, LODES_JOB_TYPE, LODES_RELEASE, LODES_YEAR

PREPARATION_VERSION = 1
CACHE_SIGNATURE = {
    'release': LODES_RELEASE, 'year': LODES_YEAR, 'job_type': LODES_JOB_TYPE,
    'geography_vintage': GEOGRAPHY_YEAR, 'preparation_version': PREPARATION_VERSION,
}
# Development target: restore 0.95 for normal regional coverage.
COMMUTING_COVERAGE_TARGET = 0.05
# Coverage claim is for the 50 states and DC, not territories.
STATE_ABBRS = tuple('al ak az ar ca co ct de dc fl ga hi id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh nj nm ny nc nd oh ok or pa ri sc sd tn tx ut vt va wa wv wi wy'.split())


def database_signature():
    return {'release': LODES_RELEASE, 'year': LODES_YEAR, 'jobType': LODES_JOB_TYPE,
            'geographyYear': GEOGRAPHY_YEAR, 'preparationVersion': PREPARATION_VERSION}


def load_manifest():
    records = V2DataStore().lodes_list(database_signature())
    loaded = sorted(r['workplaceState'] for r in records if r['status'] == 'READY')
    unavailable = sorted(r['workplaceState'] for r in records if r['status'] == 'UNAVAILABLE')
    if not loaded and not unavailable:
        raise ValueError('LODES data is not prepared. Run python -m v2.prepare_lodes or preview a region.')
    ready = [r for r in records if r['status'] == 'READY']
    return {**CACHE_SIGNATURE, 'states': loaded, 'requested_states': sorted(loaded + unavailable),
            'unavailable_states': unavailable, 'coverage_complete': set(loaded) == set(STATE_ABBRS),
            'coverage_scope': '50 US states and District of Columbia workplaces; excludes territories',
            'sources': [source for r in ready for source in r['sources']],
            'dataset_ids': {r['workplaceState']: r['id'] for r in ready}}


def dataset_ids(manifest):
    return [manifest['dataset_ids'][state] for state in manifest['states']]


def calculate_core_connections(core_cbgs, manifest, progress_callback=None, *, allowed_state_fips=None):
    core = set(core_cbgs)
    inbound, outbound = Counter(), Counter()
    if progress_callback:
        progress_callback('Reading commuting connections from database...', 20)
    for home, work, jobs in V2DataStore().flows(dataset_ids(manifest), core, 'connections', allowed_state_fips):
        if home in core and work not in core:
            outbound[work] += jobs
        if work in core and home not in core:
            inbound[home] += jobs
    return inbound, outbound


def load_commute_flows(cluster, manifest, progress_callback=None):
    """Read selected residents' flows across all prepared workplace states."""
    if progress_callback:
        progress_callback('Reading commuting flows from database...', 0)
    flows = {}
    for home, work, jobs in V2DataStore().flows(dataset_ids(manifest), set(cluster), 'homes'):
        destinations = flows.setdefault(home, {})
        destinations[work] = destinations.get(work, 0) + jobs
    return flows


def select_connected_cbgs(counts_by_cbg, coverage_target=COMMUTING_COVERAGE_TARGET):
    total = sum(counts_by_cbg.values())
    selected, cumulative = [], 0
    if total == 0 or coverage_target == 0:
        return selected
    for cbg, count in sorted(counts_by_cbg.items(), key=lambda item: (-item[1], item[0])):
        selected.append(cbg)
        cumulative += count
        if cumulative >= coverage_target * total:
            break
    return selected


def expand_cbgs(core_cbgs, manifest, progress_callback=None, *, allowed_state_fips=None,
                coverage_target=COMMUTING_COVERAGE_TARGET):
    inbound, outbound = calculate_core_connections(
        core_cbgs, manifest, progress_callback, allowed_state_fips=allowed_state_fips
    )
    added = set(select_connected_cbgs(inbound, coverage_target)) | set(select_connected_cbgs(outbound, coverage_target))
    cluster = sorted(set(core_cbgs) | added)
    def coverage(counts):
        total = sum(counts.values())
        return sum(counts.get(cbg, 0) for cbg in cluster) / total if total else None
    return cluster, {
        'target': coverage_target,
        'inbound_achieved': coverage(inbound), 'outbound_achieved': coverage(outbound),
        'inbound_external_jobs': int(sum(inbound.values())),
        'outbound_external_jobs': int(sum(outbound.values())),
    }
