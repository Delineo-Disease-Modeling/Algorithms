- Setup → set `CENSUS_API_KEY`; start Algorithms and Fullstack.
- UI → `POST /v2/region` (ZIP code + commuting coverage percentage).
- `routes.py` → `service.py` (start preview job; return job ID).
- `service.py` → `geography.py` (ZIP → core CBGs + neighboring states).
- `prepare_lodes.py` → LODES cache (download state files; aggregate home/work CBG pairs).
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
- Source files → `server/data/v2/` cache (override with `DELINEO_V2_CACHE_DIR`; reuse across requests).
- Preview and prepared results → in-memory `ProgressStore` (cleared on server restart).
- UI region confirmation -> `POST /v2/places` ({preview_id}), in parallel with Census preparation -> `osm.py`/`places.py` (tiled, cached Overpass: places + residential buildings, assigned to selected CBGs).
- `lodes.load_commute_flows` -> home CBG -> work CBG job counts for the selected CBGs (used by agent/town generation).
- OSM tiles -> `server/data/v2/osm/` cache (0.1 degree grid, shared across regions).
- Quick run without the UI: `cd server; python -m v2.run_trace --zip 21550` (needs CENSUS_API_KEY) -> region, census, OSM, LODES flows, people + workplaces (`people.py`, `commute.py`), Mesa movement (`mesa_model.py`), printed trace + JSON in `server/data/v2/runs/`.
- Same chain over HTTP: `POST /v2/region` -> parallel `/v2/population` and `/v2/places` -> review summaries -> `POST /v2/agents` ({census_id, places_id, seed?}). `/v2/town` accepts the same IDs plus hours to also run movement; each returns a `clustering_id` streamed at `/clustering-progress/<id>`.

- Map jobs retain places and residential points in memory. Generation rejects Census/map jobs from different previews. The UI retries failed preparation steps independently; successful tile downloads are reused. Agents are retained in memory; restarting the server requires preparing the region again.

- Exhausted Overpass failures are recorded per tile; remaining places and home tiles still run. Map results include `complete` and separate `downloads.places` / `downloads.homes` reports with failed tiles and potentially affected CBGs. Successful empty responses count as retrieved; failures are never cached.
- Retry missing tiles by repeating `/v2/places` with the same preview ID. Successful cached tiles are reused. Incomplete inputs require `allow_incomplete_map: true` on `/v2/agents` or `/v2/town`; generated results retain the coverage report and acceptance. The CLI uses `--allow-incomplete-map` for the same explicit choice. Unexpected non-API errors remain fatal.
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

- `town.generate_town` -> `schedule.assign_anchors` (students -> random school of their `school_level`; 25% of households -> nearest place of worship).
- `mesa_model.py` -> `schedule.DayPlanner` each hour (whole day planned per household; one seeded RNG per day, so runs repeat).
- Weekdays -> workers at work 9-5, preschool/k12 at school 8-3, college 9-3; chance-based lunch, grocery, park, errand and community trips (odds = constants at the top of `schedule.py`).
- Weekends -> no work or school; errands, restaurants, parks, evening social (adults); Sunday 10-12 worship as a household.
- Kids -> stay home if an adult is home, else go along on an adult's trip (never to work or school hours); weekends, kids under 12 copy one adult's day.
- Trip places -> one of the 10 nearest of that function (5 for parks), weighted by 1 / distance.
- New OSM functions (`places.py`) -> worship, restaurant, social, community, park (tile cache now `_v2_`, so the first run re-downloads).
- `run_movement(people, hours, start, seed, homes, places)` -> without homes and places only the work rule fires.
- Random draws -> one stream per household per day (seed + home_id + date), so changing one household leaves everyone else's movement unchanged.
- Run storage (`storage.py`) -> `server/data/v2/runs/<zip>_<seed>/` with meta (seed, start, hours, every `schedule.py` setting), people, homes, places, and moves (location changes only); `expand_moves` rebuilds the hourly snapshots exactly. `run_trace --full-patterns` also saves the snapshots.
- Sensitivity: `python -m v2.sensitivity --demo` (or `--run <run folder>`) -> one week per run; spread across seeds, and elasticity of trips / hours away / people sharing a place when each trip probability moves ±20% (flags anything above 2).