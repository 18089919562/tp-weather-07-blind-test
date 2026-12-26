# TP-Weather 0.7 — Path C-Lite v2 Real Arrival-Time Cutoff Blind Test (Winter 2026/27)

Unattended, zero-cost, pure-CPU real-time prospective blind-test runner for **TP-Weather 0.7**
(`tp07_round1` + `tp07_ext_t2m`) against Fair Calibrated single models (`AIFS`, `IFS`, `GFS`, `EqW(Big3)`),
official post-processing products (`DWD MOSMIX_L`, `NOAA/ECCC NAEFS BC`), high-resolution official NWP
(`ECMWF IFS 0.1°`, `AIFS-ENS`, `NOAA AI-GFS`, `DWD ICON`, `CMA GRAPES`), and strictly segregated Class-4
third-party references across the Tibetan Plateau (`M4_120` station universe).

## Branches
- **`main`**: Reproducible pure-CPU code, SHA-256-locked frozen models (`tp07_round1_frozen`, `tp07_ext_t2m`, `tp06_frozen`), compact zero-holdout causal history seed (`bundle/seed/`), and `.github/workflows/path_clite_v2_blind_test.yml`.
- **`blind-test-ledger`**: Append-only immutable per-cutoff snapshots (`snapshots/<YYYYMMDD>_<CC>Z_<channel>_<mode>.parquet`), cryptographic SHA-256 hash-chain ledger (`ledger_chain.jsonl`), live forecast/observation stores (`live_forecasts_v2.parquet`, `live_obs_v2.parquet`), and rolling verification reports (`verification/`).

## Arrival-Time Cutoff Semantics
- **Fast Channel** uses `T_cut = init_utc + 5h45m` (`05:45Z` / `17:45Z`), scheduled at `45 5,17 * * *`.
- **Full Channel** uses `T_cut = init_utc + 10h00m` (`10:00Z` / `22:00Z`), scheduled at `0 10,22 * * *`.
- **Pre-Cutoff Wave Harvesters**: Wave-aligned harvest crons collect upstream feeds within `<= 60 min` of publication (`live_wallclock_verified`) and hard-stop `30 s` before `T_cut`.
- **Prospective Strict Mode**: Admits ONLY `missing_reason == "ok"`, `availability_tier == "live_wallclock_verified"`, `max(upstream_last_modified_utc, wall_clock_first_seen_utc) <= T_cut`, and `forecast_valid_time_utc > T_cut`.
- **≥8-Week Winter Window**: Target prospective span `2026-12-25` through `2027-02-19+` (56+ calendar days); daily commits to `blind-test-ledger` prevent GitHub's 60-day schedule auto-disable and serve as independent third-party timestamps.
