# basic-solar-statistics

Pulls, processes, and organizes solar statistics for U.S. states and jurisdictions. A GitHub Action runs the full pipeline on the 1st of each month, uploading results to a shared Google Drive folder ("The Big Numbers Database").

## What's in this repo

1. **Monthly Big Numbers pipeline** (`notebooks/`, `modules/`, `data/`): pulls and processes the statistics, uploads them to Drive, run by the GitHub Action.
2. **One-off analyses** (`ad_hocs/`): exploratory notebooks, not part of any pipeline.
3. **Local bill-savings export** (`notebooks/export_bill_savings.ipynb`): regenerates `data/bill_savings_csvs/` from dGen outputs; needs the dGen shared drive.

---

## Pipeline architecture

The pipeline runs in two stages, both executed as Jupyter notebooks via `papermill`.

```
Stage 1: pipeline.ipynb
  - Pulls live data from EIA, LBNL, and other sources
  - Processes static input files from data/
  - Uploads all outputs to Google Drive (skipped with -p UPLOAD False)
  - Writes processed DataFrames to output_csvs/

Stage 2: compile_state_stats.ipynb
  - Reads from output_csvs/ (produced by Stage 1)
  - Joins everything into a single state-level summary table
  - Exports output_csvs/state_stats.csv
```

Stage 2 never pulls from the internet — it only reads from `output_csvs/`. This means you can re-run Stage 2 quickly to adjust joins or column names without re-fetching data.

---

## Stage 1 — pipeline.ipynb

### What it does, in order

| Cell | What it does | Source | Output variable |
|------|-------------|--------|----------------|
| Load data | Reads static input files | `data/` | — |
| Ohm static uploads | Loads pre-processed Ohm CSVs and uploads directly to Drive | Ohm Analytics | `cancellation_*`, `permitting_timelines_*`, `inspection_timelines_ahj` |
| Solar capacity | Downloads annual EIA 861 files for 2017–2025, aggregates PV/battery stats | EIA 861 (live) | `capacity` |
| Solar eligibility | Filters ResStock households for rooftop suitability | ResStock metadata | `eligibility` |
| Solar costs | Reads LBNL Tracking the Sun data tool export (state medians in 2025 dollars, inflation-adjusted by LBNL) | `data/tts_state_download_data.xlsx` | `costs` |
| Electricity prices | Pulls state prices from EIA API (2018 onward), utility prices from EIA 861 files (2018–2024); assumed residential fixed charges (2020 on) from URDB and hand-checked tariffs, and the residential price without them | EIA API + EIA 861 (live), `data/urdb_residential_schedules.csv`, `data/residential_fixed_charges_manual.csv` | `state_prices`, `util_prices`, `fixed_by_utility` |
| Permitting fees | Aggregates Solar TRACE fee data by AHJ and state | `data/solartrace_fees.csv` | `ahj_df_fees`, `state_df_fees` |
| Solar TRACE timelines | Reshapes NLR's detailed Solar TRACE file into tidy state, utility and AHJ tables and state distributions; picks the year per state | `data/SolarTRACE_timelines_detailed_data.csv.gz` | `utility_timelines`, `state_timelines`, `ahj_timelines`, `latest_timelines`, `state_timeline_dist` |
| Bill savings | Loads pre-computed dGen savings | `data/bill_savings_csvs/` | `savings` |
| Energy insecurity | Weighted share of households with any energy insecurity by state (EIA's Table HC11.1 definition) | `data/recs2024_energy_insecurity_microdata.csv` | `energy_insecurity` |
| Export CSVs | Writes all processed DataFrames to `output_csvs/` | — | — |

### output_csvs/ written by Stage 1

| File | Source | Contents |
|------|--------|----------|
| `solar_storage_capacity_installations_by_state_sector.csv` | EIA 861 (annual) | Cumulative solar/storage capacity (MW, AC) and install counts by state, sector, year; residential non-net-metered installs are estimated from capacity |
| `solar_eligible_households_by_state.csv` | ResStock | Eligible and suitable household counts by state |
| `potential_solar_generation_by_state.csv` | NREL SLOPE | Technical generation potential in GWh by state |
| `residential_solar_costs_by_state_over_time.csv` | LBNL TTS data tool | Median residential $/kW (2025 dollars: the 2025 value is nominal and LBNL adjusts earlier years to 2025) and system size (kW) by state and year, with sample sizes and 20th/80th percentiles |
| `annual_and_lifetime_solar_savings_by_state.csv` | dGen | Median year-1 and lifetime (25-year, 2026 $) bill savings for a typical solar customer, by state, under the state's export compensation policy (PV only; see "Solar bill savings" below) |
| `electricity_rates_by_state.csv` | EIA API | Avg price ($/kWh) and annual bill by state, sector, year (2018 on, in dollars of the latest year, now 2025), plus a `US` row (national revenue / national sales) for comparison. Residential rows from 2020 also have `fixed_charge_monthly` (assumed, same dollars), `fixed_charge_year`, `fixed_charge_coverage` and `energy_price_per_kwh` (price without the fixed charge); see "Residential fixed charges" below |
| `residential_fixed_charges_by_utility.csv` | URDB + hand checks | Fixed charge per main utility, state and year (2020 on, nominal $/month), with its source; the input to the state values |
| `electricity_rates_by_utility.csv` | EIA 861 | Avg price ($/kWh) and annual bill by utility, sector, year (2018 on, 2025 $) |
| `solartrace_timelines_by_state.csv` | Solar TRACE | All timeline medians by state, year, tech class |
| `solartrace_timeline_distributions_by_state.csv` | Solar TRACE | 10th percentile, quartiles, median, mean and 90th percentile of each timeline by state, year, tech class (long: one row per timeline) |
| `solartrace_timelines_by_utility.csv` | Solar TRACE | NLR's pre-install IX and final IX to PTO medians by utility, state, year, tech class (NLR has no utility permit or inspection values) |
| `solartrace_timelines_by_ahj.csv` | Solar TRACE | NLR's permit and inspection medians by AHJ, year, tech class |
| `solartrace_timelines_latest_by_state.csv` | Solar TRACE | Per state and tech: the year used in state_stats, its installs, four medians and their distributions, plus 2024 values |
| `cancellation_rates_by_state.csv` | Ohm Analytics | Solar permit cancellation rates by state |
| `cancellation_rates_by_ahj.csv` | Ohm Analytics | Solar permit cancellation rates by AHJ |
| `permitting_timeline_distribution_by_state.csv` | Ohm Analytics | Percentile distribution of permitting timelines by state |
| `permitting_timeline_distribution_by_ahj.csv` | Ohm Analytics | Percentile distribution of permitting timelines by AHJ |
| `median_permitting_timeline_by_tech_by_ahj.csv` | Ohm Analytics | Median permitting timeline by AHJ and technology |
| `inspection_timelines_by_ahj.csv` | Ohm Analytics | Median inspection timeline by AHJ |
| `permitting_fees_by_state.csv` | Solar TRACE | Median permitting fee by state |
| `permitting_fees_by_ahj.csv` | Solar TRACE | Median permitting fee by AHJ |
| `interconnection_timelines_by_state.csv` | Solar TRACE | Pre-install IX and final IX to PTO medians by state, year, tech class (Drive sheet "Interconnection Timelines by State") |
| `interconnection_timelines_by_ahj.csv` | Solar TRACE | Pre-install IX and final IX to PTO medians by AHJ-utility pair, year, tech class (Drive sheet "Interconnection Timelines by AHJ") |
| `solar_jobs_by_state.csv` | IREC | Solar jobs by state and category |
| `energy_insecurity_by_state.csv` | EIA RECS 2024 | Households, energy-insecure households and their share (fraction) by state; see "Household energy insecurity" below |
| `state_stats.csv` | All of the above | Final joined state-level summary (written by Stage 2) |

---

## Stage 2 — compile_state_stats.ipynb

Reads from `output_csvs/` and a handful of static files in `data/`, joins everything, and writes `state_stats.csv`.

### Columns in state_stats.csv and where they come from

| Column | Source file | Filter applied |
|--------|------------|---------------|
| State, State (Abbr.) | `data/state_name_abbr.csv` | — |
| Median solar savings in first year | `output_csvs/annual_and_lifetime_solar_savings_by_state.csv` | — |
| Median % bill reduction in first year | same | Median of each household's (bill without solar − bill with solar) ÷ bill without solar, year 1 |
| Median solar savings over lifetime | same | 25 years, 2026 dollars; export policy per state |
| Average electricity retail cost ($/kWh) | `output_csvs/electricity_rates_by_state.csv` | Latest year, residential sector |
| Electricity price excluding fixed charges ($/kWh) | same | Latest year, residential; average price minus the assumed fixed charge per kWh |
| Assumed residential fixed charge ($/month) | same | Latest year, residential (as tariffed, unless borrowed from an earlier year and adjusted) |
| Average annual electricity bill | same | Latest year, residential sector |
| Number of solar installations | `output_csvs/solar_storage_capacity_installations_by_state_sector.csv` | Latest year, residential sector |
| Total installed solar capacity (MW) | same | Latest year, residential sector |
| Total households | `output_csvs/solar_eligible_households_by_state.csv` | — |
| Solar eligible and suitable households | same | — |
| Percent of total households suitable | same | — |
| Solar penetration | computed: installs / eligible households | — |
| Annual technical potential (GWh) | `output_csvs/potential_solar_generation_by_state.csv` | — |
| Percent of households with energy insecurity | `output_csvs/energy_insecurity_by_state.csv` | 2024; a fraction (0.21 to 0.46) |
| Median solar cost ($/kW) | `output_csvs/residential_solar_costs_by_state_over_time.csv` | Most recent of 2025/2024 with a median based on ≥200 systems; blank otherwise. The year used per state is in `output_csvs/solar_costs_latest_by_state.csv` |
| Median solar system size (kW) | same | Same rule, chosen separately from cost |
| Solar permit cancellation rate | `data/state_cancellation_rates.csv` | 2022–2024 combined |
| Median permitting timeline — solar | `output_csvs/solartrace_timelines_latest_by_state.csv` | Business days, systems ≤20 kW, pv_only. Latest year ≤2025 with ≥100 installs and all four shown medians, per state and tech; blank otherwise. Year per state (and every state's 2024 values) in `output_csvs/solartrace_timelines_latest_by_state.csv` |
| Median permitting timeline — solar+storage | same | Same rule, pv_storage |
| Median interconnection timeline — PV only | same | Same rule, pv_only; pre-install IX + final IX to PTO summed |
| Median interconnection timeline — PV+storage | same | Same rule, pv_storage; pre-install IX + final IX to PTO summed |
| Median inspection timeline — PV only | same | Same rule, pv_only |
| Median inspection timeline — PV+storage | same | Same rule, pv_storage |

---

## Data sources: Ohm Analytics vs Solar TRACE

Both Ohm Analytics and Solar TRACE provide permitting, inspection, and interconnection timeline data, and both are partially in use.

**Solar TRACE** (`SolarTRACE_timelines_detailed_data.csv.gz`, NLR, received December 2026) is the **primary source** for all timeline metrics used in `state_stats.csv`. It covers permit time, pre-install IX, inspection time, final IX to PTO, and total project time in business days (10th percentile, quartiles, median, mean, 90th percentile; none below 10 projects), by state, utility, AHJ and AHJ-utility pair, year, project type and size. The pipeline uses residential systems (`Residential_Scale`, up to 20 kW), PV only and PV+storage, 2017–2025. NLR notes 2025 comes from 7 installers, and projects without a PTO date are left out of every median.

- Its state and AHJ-utility medians and install counts equal those in the earlier `SolarTRACE Residential PII Requirements Timelines Dataset_Final.xlsx` (completed 8/31/2026, now in `data/archive/`) on every value both files have. state_stats did not change when the pipeline switched files.
- Utility and AHJ values are NLR's own medians over projects. Before, the pipeline built them as install-weighted medians over AHJ-utility pairs.
- `installs` is NLR's "Total Projects". In 114 state-year-tech rows a timeline's own project count is higher than Total Projects (not yet explained by NLR), so the per-timeline counts are not published.
- The uncompressed CSV (143 MB, over GitHub's file limit) stays local and gitignored.
- The older `SolarTRACE Dataset v9-9-2025.xlsx` and `solartrace_ix.csv` are also in `data/archive/`, and the module that read the CSV in `modules/archive/` (none run in the pipeline).

**Ohm Analytics** (static CSVs in `data/`) is still used for:
- **Cancellation rates** — no Solar TRACE equivalent; used in `state_stats.csv`
- **Permitting timeline distributions** (percentile breakdowns) — uploaded to Drive only, not in `state_stats.csv`
- **AHJ-level permitting and inspection medians** — uploaded to Drive only, not in `state_stats.csv`

The following Ohm files are **no longer used** by the pipeline (replaced by Solar TRACE); `ad_hocs/solartrace_exploration.ipynb` still reads them for comparison:
- `data/state_inspection_timelines_pv.csv`
- `data/state_median_permitting_timelines_by_tech.csv`

---

## Residential fixed charges

EIA's average price (revenue ÷ kWh) includes fixed monthly charges, so it overstates what a kWh costs. `energy_price_per_kwh` takes out an assumed fixed charge per state and year:

- **Main utilities**: from that year's EIA 861, the utilities (no retail suppliers) that together serve 95% of the state's residential customers. Texas delivery utilities come from EIA's Delivery_Companies file.
- **Each utility's charge**: a hand-checked tariff value where one exists (`data/residential_fixed_charges_manual.csv`), otherwise URDB's residential schedule in effect on July 1 (started within 6 years; default schedule, else median of standard ones; over $50/month dropped).
- **State charge**: customer-weighted mean over utilities that have one. If those utilities serve under 50% of the main utilities' customers, the state's nearest year at or above 50% is used (`fixed_charge_year`).
- **Not removed**: retail suppliers' own fixed charges (e.g. Texas REP base charges) and minimum bills.

---

## Solar bill savings

`data/bill_savings_csvs/state_bill_savings_2026_by_export_policy.csv` is generated locally by `notebooks/export_bill_savings.ipynb` (via `modules/solar_bill_savings_update.py`) from dGen runs on the shared drive (`$1 watt solar/2025/Results/Updated tariffs/{STATE}/{run}/baseline.csv`), then committed.

- **Two dGen runs**, identical except export compensation: `synapse_attachrate_75` credits exports at full retail (net metering) and `synapse_attachrate_75_net_billing` at hourly wholesale prices (net billing). California is on its NEM 3.0 net billing in both.
- **Per-state policy** from `data/dsire_iou_net_metering_may2026.csv` (DSIRE, investor-owned utilities, residential): net metering states use the net metering run, net billing states the net billing run, and states credited between retail and avoided cost (NH, NV at 75% of retail, TX) the average of the two. DC (not in the file) uses net metering; TN (no export compensation) uses net billing, which overstates. Overrides and notes are in `SCENARIO_OVERRIDES` / `SCENARIO_NOTES`.
- **Typical solar customer**: weighted medians over the 2026 adopters of the net metering run, in both runs (same households, matched by `agent_id`). Weighting the net billing run by its own adopters would pick a smaller, better-economics group.
- **First-year savings** = bill without solar − bill with solar (PV only), year 1. **First-year % bill reduction** = that savings ÷ the bill without solar, per household (the median of households' percentages, so not median savings ÷ median bill). **Lifetime** = 25 years of savings in 2026 dollars (dGen's discounted savings with the 5% real discount removed).
- The CSV also keeps both runs' values, the policy, the scenario used, and a note per state.
- **National row** (`data/bill_savings_csvs/us_bill_savings_2026.csv`, written by the same export; the pipeline does not read it): the weighted median over all states' households pooled together, with the same weights and measures, each household taking its state's policy value (the average of the two runs per household in NH, NV and TX). 49 states; AK and HI are not modeled.

---

## Household energy insecurity

`modules/energy_insecurity.py` follows EIA's definition in RECS 2024 Table HC11.1 (preliminary release, March 2026). A household counts if, in the past 12 months, it reduced or went without food or medicine to pay energy bills, kept the home at an unhealthy temperature, got a disconnect or delivery stop notice, or could not use its heating or air conditioning (equipment broken and unaffordable to fix, or fuel or electricity cut off for nonpayment). "Unable to pay an energy bill" (`SCALEP`) is asked but is not in EIA's definition.

- The module asserts that the national totals match the table (132.54M households, 43.56M energy-insecure), so a changed definition or input fails loudly.
- State estimates rest on 152 (DE) to 1,025 (NY) surveyed households. Standard errors from the 60 replicate weights are about 1.5 to 4 percentage points, so states a few points apart are not clearly different. state_stats has the percentage only.
- The data are preliminary; EIA may revise them in a later release.

---

## data/ folder — static inputs

| File | Used by | How produced | Notes |
|------|---------|--------------|-------|
| `SolarTRACE_timelines_detailed_data.csv.gz` | `process_solartrace_timelines.py` | from NLR, gzipped | Primary timeline source, with distributions |
| `archive/SolarTRACE Residential PII Requirements Timelines Dataset_Final.xlsx` | — | from NLR | Previous timeline source (same medians); not read by the pipeline |
| `archive/SolarTRACE Dataset v9-9-2025.xlsx` | `ad_hocs/solartrace_exploration.ipynb` | downloaded source snapshot | Previous timeline source; not read by the pipeline |
| `solartrace_fees.csv` | `median_permit_fees.py` | processed outside this repo (no script), from Solar TRACE | Permitting fee data |
| `archive/solartrace_ix.csv` | `modules/archive/median_interconnection_timelines.py` | processed outside this repo (no script), from Solar TRACE | Previous IX data; not read by the pipeline |
| `tts_state_download_data.xlsx` | `median_solar_costs.py` | downloaded source snapshot | LBNL Tracking the Sun data tool export (trackingthesun.lbl.gov, 2026 edition, installs through 2025); replace with a new export to update |
| `resstock_metadata_technical_potential.csv` | `solar_eligible_households.py` | processed outside this repo (no script) | ~34 MB; ResStock household metadata |
| `bill_savings_csvs/` | `solar_bill_savings_update.py` | generated by `notebooks/export_bill_savings.ipynb` | Pre-computed dGen outputs; must exist before pipeline runs |
| `dsire_iou_net_metering_may2026.csv` | `solar_bill_savings_update.py` | processed outside this repo (no script) | State residential export compensation (DSIRE, IOUs), picks the dGen run per state |
| `state_cancellation_rates.csv` | `compile_state_stats.ipynb` | processed outside this repo (no script) | Ohm; used in state_stats |
| `ahj_cancellation_rates.csv` | `pipeline.ipynb` | processed outside this repo (no script) | Ohm; uploaded to Drive only |
| `ahj_distribution_permitting_timelines_pv.csv` | `pipeline.ipynb`, `median_permit_fees.py` | processed outside this repo (no script) | Ohm; provides AHJ population weights for fees module |
| `state_distribution_permitting_timelines_pv.csv` | `pipeline.ipynb` | processed outside this repo (no script) | Ohm; uploaded to Drive only |
| `ahj_median_permitting_timelines_by_tech.csv` | `pipeline.ipynb` | processed outside this repo (no script) | Ohm; uploaded to Drive only |
| `ahj_inspection_timelines_pv.csv` | `pipeline.ipynb` | processed outside this repo (no script) | Ohm; uploaded to Drive only |
| `state_inspection_timelines_pv.csv` | `ad_hocs/solartrace_exploration.ipynb` | processed outside this repo (no script) | Ohm; **no longer used by the pipeline**, superseded by Solar TRACE |
| `state_median_permitting_timelines_by_tech.csv` | `ad_hocs/solartrace_exploration.ipynb` | processed outside this repo (no script) | Ohm; **no longer used by the pipeline**, superseded by Solar TRACE |
| `solar_jobs.csv` | `pipeline.ipynb` | unknown | IREC; uploaded to Drive only |
| `state_name_abbr.csv` | `pipeline.ipynb`, `compile_state_stats.ipynb` | lookup table | State name ↔ abbreviation mapping |
| `nrel_solar_suitability_by_zip.csv` | `solar_eligible_households.py` | downloaded source snapshot | NREL rooftop suitability by ZIP |
| `techpot_baseline_state.csv` | `solar_technical_potential.py` | downloaded source snapshot | NREL SLOPE state totals |
| `urdb_residential_schedules.csv` | `average_electricity_prices.py` | `refresh_urdb_snapshot()` (downloaded 2026-10-27) | OpenEI U.S. Utility Rate Database, residential schedules with a fixed charge |
| `recs2024_energy_insecurity_microdata.csv` | `energy_insecurity.py` | `trim_microdata()` on EIA's `recs2024_public_microdata_v1.csv` (kept local, gitignored with the codebook and Table HC11.1 PDF) | RECS 2024 public microdata: ID, state, final weight and the 9 energy insecurity questions used |
| `residential_fixed_charges_manual.csv` | `average_electricity_prices.py` | checked by hand, October 2026 | Fixed charges for large utilities where URDB was wrong or missing (CA, ME, MS, NE, Texas TDUs), each with source, quote and evidence level |

---

## Modules

| Module | What it does |
|--------|-------------|
| `pull_solar_count_and_capacity.py` | Downloads annual EIA 861 files (861M reader kept, unused); aggregates PV/battery capacity and customer counts by state, sector and year |
| `solar_eligible_households.py` | Filters ResStock metadata to estimate solar-eligible household counts by state |
| `solar_technical_potential.py` | Loads NREL SLOPE residential PV technical generation potential by state |
| `median_solar_costs.py` | Reads LBNL's Tracking the Sun data tool export: residential median $/kW and system size by state and year; `latest_by_state` picks each state's most recent reliable year for state_stats |
| `average_electricity_prices.py` | State prices from EIA API (2018 onward); utility prices from EIA 861 annual files (2018–2024); inflation-adjusted (FRED CPI) to dollars of the latest year with EIA state data, so the latest year is as paid. Also the assumed residential fixed charge per state and year and the price without it (method in the module's "Residential fixed charges" comment) |
| `process_solartrace_timelines.py` | Reshapes the detailed Solar TRACE CSV into tidy tables: `state_timelines`, `utility_timelines`, `ahj_timelines` and the AHJ-utility IX pairs (NLR's medians), `state_timeline_dist` (state distributions), and `latest_timelines` (year rule for state_stats) |
| `median_permit_fees.py` | Aggregates Solar TRACE fee data; population-weighted median fees by state |
| `solar_bill_savings_update.py` | Loads pre-computed dGen bill savings from `data/bill_savings_csvs/` |
| `drive_uploader.py` | Google Drive helpers: authenticate, ensure folder path, upload DataFrame as CSV |
| `manifest.py` | Builds and uploads a JSON manifest of all Drive files |
| `energy_insecurity.py` | Share of households with any energy insecurity by state, from RECS 2024 microdata (EIA's Table HC11.1 definition); `trim_microdata` makes the committed input |
| `storage_attachment_rate.py` | Loads and summarizes Ohm Analytics monthly storage attachment rates by state (raw export `data/ohm_analytics_*.csv` stays local, gitignored). **Not yet wired into the pipeline** |

---

## Running the pipeline

```bash
poetry install --no-interaction
poetry run pre-commit install   # once per clone: runs ruff (pyflakes rules) on every commit

# Stage 1 (computes outputs without publishing)
cd notebooks
poetry run papermill pipeline.ipynb pipeline-output.ipynb -p UPLOAD False

# Stage 2
poetry run papermill compile_state_stats.ipynb compile_state_stats-output.ipynb
```

`pipeline.ipynb` takes one papermill parameter, `UPLOAD` (default `True`, which the GitHub Action uses). With `-p UPLOAD False` it skips Drive authentication, folder creation, sheet uploads, and the manifest, and still writes `output_csvs/`. Uploading overwrites the shared Big Numbers Drive sheets, so use `UPLOAD False` for local runs. Stage 2 never uploads.

### Tests

```bash
poetry run pytest
```

`tests/test_state_stats.py` checks `output_csvs/state_stats.csv` (run both stages first). Columns built only from `data/` must match `tests/golden/state_stats_static.csv` exactly; the five EIA-derived columns (electricity price and bill, installations, capacity, penetration) get range and null checks.

### Authentication

In CI, Workload Identity Federation handles Google Drive auth automatically. Locally:

```bash
gcloud auth application-default login \
  --scopes=https://www.googleapis.com/auth/drive,https://www.googleapis.com/auth/cloud-platform
```

API keys required (set in `.env` or as environment variables):
- `FRED_API_KEY` — for CPI inflation data (electricity prices module)
- `EIA_API_KEY` — for electricity prices

---

MSA utility approval tracking moved out of this repo in October 2026.
