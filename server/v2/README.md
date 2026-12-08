- Setup → set `CENSUS_API_KEY` and configure the shared v2 database below; start PostgreSQL, Fullstack, and Algorithms.
- UI → `POST /v2/region` (ZIP code + commuting coverage percentage).
- `routes.py` → `service.py` (start preview job; return job ID).
- `service.py` → `geography.py` (ZIP → core CBGs + neighboring states).
- `prepare_lodes.py` → PostgreSQL (temporary source downloads; aggregate home/work CBG job counts).
- `lodes.py` → selected CBG list (core + commuting partners within coverage target).
- `service.py` → `population.py` (selected CBG list → Census population totals).
- `service.py` → `geography.py` (selected CBG list → map GeoJSON).
- Preview job → UI (CBG list, population, map, commuting coverage).
- UI confirmation → `POST /v2/population` (preview ID + seed).
- `service.py` → saved preview (retrieve confirmed CBG list + population totals).
- `service.py` → `census.py` (confirmed CBG list + population totals).
- `census.py` → Census API/cache (age/sex, households, employment, enrollment, commuting).
- Census county batches → selected CBG records (exclude unselected CBGs from region totals).
- County age/sex distributions → later employment/enrollment assignment guidance.
- Missing demographic values → `null` + `missing_fields`; population and age/sex remain required.
- Census job → UI (population summary; complete, partial, or unavailable counts).
- Job progress → `/clustering-progress/<id>` (existing progress stream).
- Census/geography/LODES → shared PostgreSQL through Fullstack. Geography archives and raw LODES inputs use temporary files during processing; no persistent input files are written to `server/data/v2/`.
- Preview and prepared results → in-memory `ProgressStore` (cleared on server restart).
- UI region confirmation -> `POST /v2/places` ({preview_id}), in parallel with Census preparation -> `osm.py`/`places.py` (tiled, cached Overpass: places + residential buildings, assigned to selected CBGs).
- `lodes.load_commute_flows` -> home CBG -> work CBG job counts for the selected CBGs (used by agent/town generation).
- OSM tiles -> PostgreSQL `OsmTile` through Fullstack (0.1 degree grid, shared across regions).
- Quick run without the UI: `cd server; python -m v2.run_trace --zip 21550` (needs CENSUS_API_KEY and Fullstack/PostgreSQL) -> region, census, OSM, LODES flows, people + workplaces (`people.py`, `commute.py`), Mesa movement (`mesa_model.py`), printed trace + run files in `server/data/v2/runs/<zip>_<seed>/`; `--full-patterns` also saves hourly snapshots.
- Same chain over HTTP: `POST /v2/region` -> parallel `/v2/population` and `/v2/places` -> review summaries -> `POST /v2/agents` ({census_id, places_id, seed?}). `/v2/town` accepts the same IDs plus hours to also run movement; each returns a `clustering_id` streamed at `/clustering-progress/<id>`.

- Map jobs retain places and residential points in memory. Generation rejects Census/map jobs from different previews. The UI retries failed preparation steps independently; successful tile downloads are reused. Agents are retained in memory; restarting the server requires preparing the region again.

- Exhausted Overpass failures are recorded per tile; remaining places and home tiles still run. Map results include `complete` and separate `downloads.places` / `downloads.homes` reports with failed tiles and potentially affected CBGs. Successful empty responses count as retrieved; failures are never cached.
- Retry missing tiles by repeating `/v2/places` with the same preview ID. Successful cached tiles are reused. Incomplete inputs require `allow_incomplete_map: true` on `/v2/agents` or `/v2/town`; generated results retain the coverage report and acceptance. The CLI uses `--allow-incomplete-map` for the same explicit choice. Unexpected non-API errors remain fatal.
<<<<<<< HEAD
### Household + Agent Generation & Assignment

Stage 1: draft households and people (draft_households)
Inputs are one block group's Census tables.

Step 1. Fix the number and type of households.

The Census gives the exact number of family and nonfamily households (B11001).
Example: 10 family and 4 nonfamily households, so 14 homes.
Step 2. Give each household a size.

Sizes come from the Census size counts (B11016), for example 4 family homes of size 2, 3 of size 3 and 3 of size 4.
_fit_sizes uses that list of sizes directly. It drops a few at random if there are too many and draws extras in proportion to the counts if there are too few.
Step 3. Make sizes add up to the household population.

The population in households (B25008) comes from a separate table, so the sizes rarely sum to it exactly.
Example: the sizes sum to 34 but the household population is 36, so a gap of 2.
A positive gap adds a person to a household, one at a time. Households of size 7 or more go first, then a random home.
A negative gap removes a person from a random home that is above its minimum (2 for family, 1 for nonfamily).
The amount moved is logged as size_adjustment_people.
Step 4. Choose which families have children.

The Census says how many families have their own children under 18 (B11003).
Exactly that many family households are chosen at random.
Each one gets between 1 and size minus 1 children. Nonfamily households get none.
Step 5. Generate the people in each household. This is where age and sex come in:

The block group's Census table gives counts per sex and age bucket (B01001), for example "Female 35–39: 412".
For each adult slot, _sample_person picks a bucket from the 18-and-over buckets. The pick is in proportion to the counts.
It then picks a uniform whole-number age within the bucket. Children use the same method with the under-18 buckets.
Draws are made independently, with replacement. So the age and sex mix of the whole block group matches the Census closely but not exactly.
Step 6. Add group quarters.

Total population minus household population becomes one-person homes of type group_quarters, with adults only.
The result is a list of drafts like {'type': 'family', 'members': [('F', 41), ('M', 43), ('F', 9)]}. There are no jobs, roles or IDs at this point.

Stage 2: employed and enrolled counts, locations and roles (build_population)
Step 7. Look up the rates.

For each person, the county rates for their sex and age group come from B23001 (employment, ages 16 and up) and B14003 (enrollment, ages 3 and up).
Example: the weight for a 43-year-old man is the county employment rate for men 35–44.
Step 8. Pick exactly the Census number of employed and enrolled.

The block group totals are the Census's civilian_employed and enrolled, for example 15 employed.
All drafted people from all households are put in one list with their weights.
_select picks exactly that many distinct people, favoring higher weights. That is how age and sex affect who is employed, while the total stays exact.
Step 9. Place the homes.

Each household gets an OSM building point if any are left, otherwise a random point in the block group.
Step 10. Create the records.

Each draft becomes one Home. Each member becomes one Person with home_id, household_size and household_type.
The role is set from the two picks. An enrolled person under 18 is a student. An employed person is a worker. An enrolled adult who isn't employed is a student. Everyone else is home.
Result on ZIP 21550
=======

## Movement schedules and run outputs
>>>>>>> 443679b12c76e1a5283a8942817a3d7bffb7cb50

- `town.generate_town` -> `schedule.assign_anchors` (students -> random school of their `school_level`; 25% of households -> nearest place of worship).
- `mesa_model.py` -> `schedule.DayPlanner` each hour (whole day planned per household; one seeded RNG per day, so runs repeat).
- Weekdays -> workers at work 9-5, preschool/k12 at school 8-3, college 9-3; chance-based lunch, grocery, park, errand and community trips (odds = constants at the top of `schedule.py`).
- Weekends -> no work or school; errands, restaurants, parks, evening social (adults); Sunday 10-12 worship as a household.
- Kids -> stay home if an adult is home, else go along on an adult's trip (never to work or school hours); weekends, kids under 12 copy one adult's day.
- Trip places -> one of the 10 nearest of that function (5 for parks), weighted by 1 / distance.
- New OSM functions (`places.py`) -> worship, restaurant, social, community, park. `CACHE_VERSION = 2` maps to PostgreSQL `OsmTile.queryVersion = 2`, so older version-1 tiles do not satisfy the expanded query. Both places and homes use this version; missing version-2 tiles are downloaded and stored on the next run.
- `run_movement(people, hours, start, seed, homes, places)` -> without homes and places only the work rule fires.
- Random draws -> one stream per household per day (seed + home_id + date), so changing one household leaves everyone else's movement unchanged.
- Run storage (`storage.py`) -> `server/data/v2/runs/<zip>_<seed>/` with meta (seed, start, hours, every `schedule.py` setting), people, homes, places, and moves (location changes only); `expand_moves` rebuilds the hourly snapshots exactly. `run_trace --full-patterns` also saves the snapshots.
<<<<<<< HEAD
- Sensitivity: `python -m v2.sensitivity --demo` (or `--run <run folder>`) -> one week per run; spread across seeds, and elasticity of trips / hours away / people sharing a place when each trip probability moves ±20% (flags anything above 2).
=======
- Sensitivity: `python -m v2.sensitivity --demo` (or `--run <run folder>`) -> one week per run; spread across seeds, and elasticity of trips / hours away / people sharing a place when each trip probability moves ±20% (flags anything above 2).

## Shared v2 database setup

1. In Fullstack, with `PRISMA_DB_URL` configured, run `pnpm exec prisma migrate deploy` and `pnpm exec prisma generate`. The combined `4_add_v2_source_data` migration creates `OsmTile`, `Census`, `GeographyShapefiles`, `Lodes`, and `LodesJobCount`; it does not import old files. **If your local database already applied `4_add_osm_tiles`, do not deploy the renamed migration onto it. Back up required data and recreate that local database separately. Never rewrite/reset a shared production migration history.**
2. Algorithms uses `FULLSTACK_URL` (default `http://localhost:3000`). Docker Compose uses the internal Fullstack address. Apply the migration and start Fullstack before requesting any v2 preview or preparation.
3. Run a small region. New tiles report `saved to database`; subsequent runs report `using database cache`. Successful empty responses are persisted. Download timestamps and successful source endpoints are saved with each tile. Ordinary cache reads do not refresh timestamps.

Database reads/writes use `GET`/`PUT /api/internal/osm-tiles`. These endpoints currently use no service authentication, matching the existing Algorithms upload flow. Only an explicit tile-not-found response causes a fresh Overpass download. Storage/configuration failures stop the job and are not treated as missing OSM coverage. Save each tile before counting it as completed; no transaction is held during an Overpass request. Repeated writes upsert the same tile identity. Simultaneous jobs can still download the same missing tile; the unique key prevents duplicate rows, not duplicate requests.

There is no filesystem fallback, import, automatic refresh, or deletion. Existing OSM JSON files may be deleted later after verifying database storage. Existing Census/geography/LODES files are also left untouched and are no longer read. Preview/Census job state and generated artifacts remain in memory; `run_trace` output still uses `server/data/v2/runs/`. Increment `CACHE_VERSION` when query changes require fresh downloads.

Tests: run the v2 Python tests and `node --test src/server/services/osm-tiles.test.mjs` from Fullstack. For real Prisma integration, apply the combined v2 migration to a **new disposable database** and set `OSM_TEST_DATABASE_URL` for that Node test. It expects an empty OsmTile table and leaves its test row in that disposable database; never point it at an application database.

### Census, geography, and commuting storage

- `Census`: validated ACS response JSON, identified by year, dataset and canonical query (variables + geography). Credentials never enter the key or stored query. Reads still validate the requested CBGs before use.
- `GeographyShapefiles`: original compressed TIGER archives keyed by kind, scope, publication year and geography vintage. Downloads use 8 MiB binary responses; uploads use a temporary Fullstack file, then one binary PostgreSQL parameter. The final insert requires archive-sized memory in Fullstack; the national ZCTA archive is about 503 MiB. The upload limit is 750 MiB. Deploy with sufficient memory and HTTP/proxy timeouts for this first import. Parsed GeoPandas frames still use bounded in-process LRU caches.
- `Lodes`: each workplace state's source checksums, creation dates and readiness. Only explicit upstream 404s become `UNAVAILABLE`; database/network errors fail preparation. `--force` retries unavailable states and rebuilds ready datasets; run it while generation jobs are stopped. Raw sources are redownloaded on failed-state retry, while completed states are reused.
- `LodesJobCount`: indexed home/work CBG counts. Queries page 5,000 rows and split CBG selections into batches of 1,000. Big integer counts cross HTTP as decimal strings.
- Preparation claims are serialized in PostgreSQL; owners heartbeat every 20 seconds. Claims older than two minutes can be recovered. Stale owners cannot append or finish. Failed imports are never served as complete; final publication validates the row count and both source records.
- Endpoints are under `/api/internal/v2-data/{census,geography,lodes,flows}` and follow the existing unauthenticated internal-service convention. Algorithms uses `FULLSTACK_URL`. There is no disk fallback on database failure.

Integration tests: use only a disposable database with the combined migration applied. Run `V2_TEST_DATABASE_URL=... node --test src/server/services/v2-data.test.mjs` from Fullstack. These tests delete fixture tables. Optionally set `V2_TEST_GEOGRAPHY_ARCHIVE` to an existing national ZCTA ZIP to test the real large binary round-trip without upstream downloads. The fixture data stays in the disposable database. No test imports existing input files into your app database.
>>>>>>> 443679b12c76e1a5283a8942817a3d7bffb7cb50
