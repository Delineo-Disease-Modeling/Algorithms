"""Prepare shared PostgreSQL LODES counts. Raw files are temporary, not cached.

Run from Algorithms/server: python -m v2.prepare_lodes [--states md pa wv].
"""
import argparse
import hashlib
import time
import threading
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd
import requests

from . import LODES_JOB_TYPE, LODES_RELEASE, LODES_YEAR, download_cached
from .lodes import database_signature, STATE_ABBRS
from .data_store import V2DataStore, DataStoreError


def report(message, progress_callback):
    print(message, flush=True)
    if progress_callback is not None:
        progress_callback(message)


def prepare_state(state, directory, progress_callback=None):
    flows = Counter()
    sources = []
    total_jobs = 0
    for part in ('main', 'aux'):
        name = f'{state}_od_{part}_{LODES_JOB_TYPE}_{LODES_YEAR}.csv.gz'
        url = f'https://lehd.ces.census.gov/data/lodes/{LODES_RELEASE}/{state}/od/{name}'
        report(f'Loading {name}', progress_callback)
        path = download_cached(
            url, directory / name,
            progress_callback=lambda message: report(message, progress_callback),
        )
        createdates = set()
        report(f'Processing {name}...', progress_callback)
        processed_rows = 0
        last_report = time.monotonic()
        for frame in pd.read_csv(path, dtype={'h_geocode': str, 'w_geocode': str, 'createdate': str},
                                 usecols=['h_geocode', 'w_geocode', 'S000', 'createdate'], chunksize=250_000):
            for column in ('h_geocode', 'w_geocode'):
                if not frame[column].str.fullmatch(r'\d{15}', na=False).all():
                    raise ValueError(f'Invalid block GEOID in {name}')
            jobs = pd.to_numeric(frame.S000, errors='raise')
            if jobs.isna().any() or (jobs < 0).any() or (jobs >= 2**63).any() or (jobs % 1 != 0).any():
                raise ValueError(f'Invalid job count in {name}')
            # Python integers prevent overflow before pandas groups int64 counts.
            total_jobs += sum(int(value) for value in jobs)
            if total_jobs >= 2**63:
                raise ValueError(f'Job totals exceed int64 capacity for {state}')
            frame['home_cbg'] = frame.h_geocode.str[:12]
            frame['work_cbg'] = frame.w_geocode.str[:12]
            frame['S000'] = jobs.astype('int64')
            flows.update(frame.groupby(['home_cbg', 'work_cbg']).S000.sum().to_dict())
            createdates.update(frame.createdate.dropna().unique())
            processed_rows += len(frame)
            if time.monotonic() - last_report >= 10:
                report(f'Processing {name}: {processed_rows:,} rows', progress_callback)
                last_report = time.monotonic()
        report(f'Recording source checksum for {name}...', progress_callback)
        with path.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        sources.append({'url': url, 'sha256': digest, 'createdates': sorted(createdates)})
    return flows, sources


def prepare(states, force=False, progress_callback=None, store=None):
    states = sorted(set(states))
    if not states or not set(states) <= set(STATE_ABBRS):
        raise ValueError('Provide at least one valid workplace state.')
    store = store or V2DataStore()
    unavailable = []
    ready = 0
    for index, state in enumerate(states, start=1):
        report(f'Preparing commuting data: {state.upper()} ({index}/{len(states)})', progress_callback)
        while True:
            claim = store.lodes_claim(database_signature(), state, force)
            if claim['status'] != 'BUSY':
                break
            report(f'Waiting for shared {state.upper()} commuting preparation...', progress_callback)
            time.sleep(5)
        if claim['status'] == 'READY':
            ready += 1
            report(f'Reusing prepared {state.upper()} from database', progress_callback)
            continue
        if claim['status'] == 'UNAVAILABLE':
            unavailable.append(state)
            continue
        stop = threading.Event()
        heartbeat_errors = []

        def heartbeat(stop=stop, claim=claim, heartbeat_errors=heartbeat_errors):
            while not stop.wait(20):
                try:
                    store.lodes_update(claim, 'heartbeat')
                except Exception as exc:
                    heartbeat_errors.append(exc)
                    return

        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            with TemporaryDirectory(prefix='delineo-lodes-') as directory:
                flows, sources = prepare_state(state, Path(directory), progress_callback)
            if heartbeat_errors:
                raise heartbeat_errors[0]
            batch = []
            count = 0
            for (home, work), jobs in sorted(flows.items()):
                if not jobs:
                    continue
                batch.append({'homeCbg': home, 'workCbg': work, 'jobs': str(jobs)})
                count += 1
                if len(batch) == 5000:
                    store.lodes_update(claim, 'append', rows=batch)
                    batch = []
            if batch:
                store.lodes_update(claim, 'append', rows=batch)
            store.lodes_update(claim, 'finish', status='READY', flowCount=count, sources=sources, error=None)
            ready += 1
            report(f'Saved {state.upper()}: {count:,} commuting connections to database', progress_callback)
        except Exception as exc:
            missing = isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code == 404
            try:
                store.lodes_update(claim, 'finish', status='UNAVAILABLE' if missing else 'FAILED',
                                   flowCount=0, sources=[], error=str(exc)[:2000])
            except DataStoreError:
                pass  # Lease expiry allows recovery if storage itself is unavailable.
            if not missing:
                raise
            unavailable.append(state)
            report(f'{state.upper()}: required LODES sources unavailable (HTTP 404).', progress_callback)
        finally:
            stop.set()
            thread.join(timeout=1)
    if not ready:
        raise ValueError('No complete LODES sources were available for the requested states.')
    report('Commuting data is ready.' if not unavailable else
           f'Commuting data ready with missing workplace states: {", ".join(unavailable).upper()}.', progress_callback)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--states', nargs='+', choices=STATE_ABBRS, default=list(STATE_ABBRS),
                        help='Workplace states to load. Defaults to all 50 states and DC; unavailable sources are reported.')
    parser.add_argument('--force', action='store_true',
                        help='Rebuild database counts from fresh downloads. Run while no generation jobs are active.')
    args = parser.parse_args()
    prepare(set(args.states), force=args.force)


if __name__ == '__main__':
    main()
