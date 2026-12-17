"""
process_solartrace_timelines.py

Process NLR's detailed Solar TRACE timelines file into tidy DataFrames.

Source: data/SolarTRACE_timelines_detailed_data.csv.gz (NLR, December 2026).
One row per entity (State, Utility, AHJ, AHJ_Utility) x timeline x project
type x size x year, with the project count and the 10th percentile, quartiles,
median, mean and 90th percentile in business days. NLR reports statistics only
for 10 or more projects. This module keeps residential systems
(`Residential_Scale`, up to 20 kW), PV and PV+storage, years 2017-2025.

The state and AHJ-utility values equal those in the earlier xlsx
(`data/archive/SolarTRACE Residential PII Requirements Timelines Dataset_Final.xlsx`)
on every value both files have. Utility and AHJ values are NLR's own medians
over projects. NLR reports only IX (and total project) timelines for utilities.

`installs` is NLR's "Total Projects" count. The per-timeline project counts
are not used: in some states they are higher than Total Projects, which is
not yet explained.

state_df columns:
    state, year, tech_class, installs, permit_time_days, pre_install_ix_days,
    inspection_time_days, final_ix_to_pto_days, project_time_days

utility_df columns:
    state, utility, eia_id, year, tech_class, installs, pre_install_ix_days,
    final_ix_to_pto_days

ahj_df columns:
    state, ahj, geo_id, year, tech_class, installs, permit_time_days, inspection_time_days

pair_df columns (AHJ-utility pairs, IX only):
    state, ahj, geo_id, utility, eia_id, year, tech_class, installs,
    pre_install_ix_days, final_ix_to_pto_days

dist_df columns (state level, long):
    state, year, tech_class, timeline, p10, q1, median, mean, q3, p90

latest_df (from latest_by_state) columns, one row per state:
    for each tech prefix (pv_only_, pv_storage_): year, installs and the four
    shown medians from the chosen year, the p10, q1, mean, q3 and p90 of those
    four timelines in that year (e.g. pv_only_permit_time_days_p10), then
    installs and the four medians from 2024 with a _2024 suffix

tech_class values: "pv_only", "pv_storage"
"""

import pandas as pd

_TIMELINE_MAP = {
    "Permitting": "permit_time_days",
    "Pre-IX": "pre_install_ix_days",
    "Inspection": "inspection_time_days",
    "Post-IX": "final_ix_to_pto_days",
    "Total Project Timeline": "project_time_days",
}
_TECH_MAP = {"PV": "pv_only", "PV+ST": "pv_storage"}
_STAT_MAP = {
    "10th_Percentile": "p10", "1st_Quartile": "q1", "Median": "median",
    "Mean": "mean", "3rd_Quartile": "q3", "90th_Percentile": "p90",
}
_ID_MAP = {
    "State": "state", "AHJ_Census_Name": "ahj", "GeoID": "geo_id",
    "Utility_EIA_Name": "utility", "EIA_ID": "eia_id",
}
FIRST_YEAR = 2017
DIST_STATS = ["p10", "q1", "mean", "q3", "p90"]

# The four medians shown per state (total project time is not shown).
SHOWN = ["permit_time_days", "pre_install_ix_days", "inspection_time_days", "final_ix_to_pto_days"]
IX_COLS = ["pre_install_ix_days", "final_ix_to_pto_days"]
# Year rule (Wael, 2026-11-12): latest year up to LATEST_YEAR with at least
# MIN_INSTALLS installs and all four SHOWN medians, chosen per state and tech.
LATEST_YEAR = 2025
MIN_INSTALLS = 100
HOVER_YEAR = 2024


def load_solartrace(path: str) -> pd.DataFrame:
    """Read the detailed CSV; keep residential PV and PV+storage, 2017-LATEST_YEAR, renamed."""
    d = pd.read_csv(path, low_memory=False)
    d = d[(d["Project_Size"] == "Residential_Scale")
          & d["Project_Type"].isin(_TECH_MAP)
          & (d["Year"] != "All Years")].copy()
    d["year"] = d["Year"].astype(float).astype(int)
    d = d[d["year"].between(FIRST_YEAR, LATEST_YEAR)]
    d["tech_class"] = d["Project_Type"].map(_TECH_MAP)
    d["level"] = d["Responsible_Organization_Type"]
    d["timeline"] = d["Timeline_Type"].map(_TIMELINE_MAP)
    assert d.loc[d["Timeline_Type"] != "Total Projects", "timeline"].notna().all(), "unknown Timeline_Type"
    for c in ["GeoID", "EIA_ID"]:
        d[c] = d[c].astype("Int64")
    d = d.rename(columns={**_ID_MAP, **_STAT_MAP})
    return d[["level", *_ID_MAP.values(), "year", "tech_class", "Timeline_Type", "timeline",
              "Project_Count", *_STAT_MAP.values()]]


def _wide(d: pd.DataFrame, level: str, keys: list[str], timelines: list[str]) -> pd.DataFrame:
    """One row per keys x year x tech: installs (Total Projects) and the median of each timeline."""
    x = d[d["level"] == level]
    idx = keys + ["year", "tech_class"]
    installs = (x[x["Timeline_Type"] == "Total Projects"].set_index(idx)["Project_Count"]
                .rename("installs").astype(float))
    t = x[x["timeline"].isin(timelines)]
    assert not t.duplicated(idx + ["timeline"]).any(), f"duplicate {level} rows"
    med = t.pivot(index=idx, columns="timeline", values="median").reindex(columns=timelines)
    out = pd.concat([installs, med], axis=1).reset_index()
    return out.sort_values(idx).reset_index(drop=True)


def compute_state_timelines(d: pd.DataFrame) -> pd.DataFrame:
    return _wide(d, "State", ["state"], SHOWN + ["project_time_days"])


def compute_utility_timelines(d: pd.DataFrame) -> pd.DataFrame:
    return _wide(d, "Utility", ["state", "utility", "eia_id"], IX_COLS)


def compute_ahj_timelines(d: pd.DataFrame) -> pd.DataFrame:
    return _wide(d, "AHJ", ["state", "ahj", "geo_id"], ["permit_time_days", "inspection_time_days"])


def compute_pair_ix_timelines(d: pd.DataFrame) -> pd.DataFrame:
    pairs = _wide(d, "AHJ_Utility", ["state", "ahj", "geo_id", "utility", "eia_id"], IX_COLS)
    return pairs.dropna(subset=IX_COLS, how="all").reset_index(drop=True)


def compute_state_distributions(d: pd.DataFrame) -> pd.DataFrame:
    """State-level distribution of each timeline, long format."""
    x = d[(d["level"] == "State") & d["timeline"].notna()]
    out = x[["state", "year", "tech_class", "timeline", *_STAT_MAP.values()]].copy()
    out["timeline"] = out["timeline"].str.removesuffix("_days")
    s = out[["p10", "q1", "median", "q3", "p90"]]
    assert s.notna().all().all(), "missing distribution statistic"
    assert (s.diff(axis=1).iloc[:, 1:] >= 0).all().all(), "percentiles out of order"
    return out.sort_values(["state", "year", "tech_class", "timeline"]).reset_index(drop=True)


def latest_by_state(state_df: pd.DataFrame, dist_df: pd.DataFrame, latest_year: int = LATEST_YEAR,
                    min_installs: int = MIN_INSTALLS, hover_year: int = HOVER_YEAR) -> pd.DataFrame:
    """
    Per state and tech class, the latest year up to `latest_year` with at least
    `min_installs` installs and all four SHOWN medians; a state with no such
    year is left blank. Adds the distribution of the SHOWN timelines in that
    year, and every state's `hover_year` values (whether or not that year
    passes the rule) for comparison.
    """
    fields = ["installs"] + SHOWN
    dist = dist_df.assign(timeline=dist_df["timeline"] + "_days").pivot(
        index=["state", "year", "tech_class"], columns="timeline", values=DIST_STATS)
    dist.columns = [f"{t}_{s}" for s, t in dist.columns]
    dist_cols = [f"{t}_{s}" for t in SHOWN for s in DIST_STATS]
    dist = dist.reset_index()
    out = pd.DataFrame({"state": sorted(state_df["state"].unique())})
    for tech in ["pv_only", "pv_storage"]:
        t = state_df[state_df["tech_class"] == tech]
        ok = t[(t["year"] <= latest_year) & (t["installs"] >= min_installs) & t[SHOWN].notna().all(axis=1)]
        chosen = ok.sort_values("year").drop_duplicates("state", keep="last")[["state", "year"] + fields]
        chosen = chosen.merge(dist[dist["tech_class"] == tech][["state", "year"] + dist_cols],
                              on=["state", "year"], how="left", validate="one_to_one")
        hover = t[t["year"] == hover_year][["state"] + fields]
        out = (out
               .merge(chosen.rename(columns={c: f"{tech}_{c}" for c in ["year"] + fields + dist_cols}),
                      on="state", how="left")
               .merge(hover.rename(columns={f: f"{tech}_{f}_{hover_year}" for f in fields}), on="state", how="left"))
        out[f"{tech}_year"] = out[f"{tech}_year"].astype("Int64")
    return out


def run_pipeline(path: str) -> tuple[pd.DataFrame, ...]:
    """Full pipeline: CSV -> utility_df, state_df, ahj_df, latest_df, pair_df, dist_df."""
    d = load_solartrace(path)
    state_df = compute_state_timelines(d)
    dist_df = compute_state_distributions(d)
    latest_df = latest_by_state(state_df, dist_df)
    return (compute_utility_timelines(d), state_df, compute_ahj_timelines(d), latest_df,
            compute_pair_ix_timelines(d), dist_df)
