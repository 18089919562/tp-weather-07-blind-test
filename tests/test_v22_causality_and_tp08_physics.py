"""Adversarial tests for TP-0.8 inference, history admission and physical constraints.

The real-data replay preserves harvest clocks. The constructed cycles exercise
prospective cutoffs independently of when the bundled ledger was collected.
All inference, including the shadow-engine checks, stays in memory.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from path_clite_v2.cutoff import apply_cutoff_gate
from path_clite_v2.extrema import aggregate_24h_forecast_extrema
from path_clite_v2.feature_bridge import load_seed_bundle
from path_clite_v2.ledger import build_snapshot_id
from path_clite_v2.live_verification import _validate_and_filter_obs
from path_clite_v2.schemas import resolve_paths
from path_clite_v2.shadow_engine_v2 import ShadowEngineV2
from path_clite_v2.tp08_adapters import TP08T2mShadowAdapter
from path_clite_v2.tp08_feature_bridge import (
    build_tp08_causal_t2m_history,
    build_tp08_extrema_panel,
    build_tp08_t2m_query_frame,
    build_tp08_wind_panel,
)
from tp08_t2m.constants import D8_DETRENDED_DYNAMIC_3, HOLDOUT_9_IDS
from tp08_t2m.history import compute_ewma_history

ROOT = Path(__file__).resolve().parents[1]
INIT = pd.Timestamp("2026-12-25T00:00:00Z").as_unit("ns")
HOUR = pd.Timedelta(hours=1)
DAY = 24 * HOUR
NS = pd.Timedelta(1, unit="ns")
FAST = pd.Timedelta(hours=5, minutes=45)
CUT = INIT + FAST
STRICT = "prospective_strict"
RETRO = "retroactive_catchup_audit"
VERIFIED = "live_wallclock_verified"
STATION = "WMO_52323"
LOCKED = (*HOLDOUT_9_IDS, "RES_TEST", "T22_TEST", "TARGET_TEST")
GFS = "noaa_gfs"
IFS = "ecmwf_ifs_hres"
AIFS = "ecmwf_aifs_single"
CORE = "tp08_t2m_core_00z_24_72"
EXT = "tp08_t2m_ext_12_168"
APP = "tp08_t2m_app_6_18_g1"
TX = "tp08_tmax_official"
TN = "tp08_tmin_official"
WIND = "tp08_wind10m"
T2M_LEADS = {CORE: (24, 48, 72), EXT: (12, 24, 48, 72, 120, 168), APP: (6,)}
KEY = ["station_id", "forecast_lead_hours"]
GROUPS = ("t2m", "wind", "extrema", "aux")
LABELS = ["obs_t2m_c", "obs_wind_ms", "obs_tmax_24h_c", "obs_tmin_24h_c"]


@pytest.fixture(scope="module")
def seed():
    return load_seed_bundle(ROOT / "bundle" / "seed", verify_sha256=True)


@pytest.fixture(scope="module")
def empty_seed(seed):
    # Isolate single donors while retaining real model and station geometry.
    return replace(seed, history_seed_df=seed.history_seed_df.iloc[:0].copy())


@pytest.fixture(scope="module")
def engine(empty_seed):
    return ShadowEngineV2(
        paths=resolve_paths(bundle_dir=ROOT / "bundle"),
        seed_bundle=empty_seed, enable_legacy_comparators=False, num_threads=1,
    )


@pytest.fixture(scope="module")
def suite(engine):
    adapters = engine.tp08_adapters
    assert set(adapters.verify_all()) == {*T2M_LEADS, TX, TN, WIND}
    return adapters


@pytest.fixture(scope="module")
def t2m(suite):
    return {a.model_tag: a for a in suite.t2m_adapters}


def _issue(init=INIT, *, cutoff=None, mode=STRICT, report=None):
    cut = init + FAST if cutoff is None else cutoff
    return dict(cycle_utc=init, cutoff_utc=cut, cutoff_channel="fast", cutoff_mode=mode,
                issued_utc=cut + NS, snapshot_id=build_snapshot_id(init, "fast", mode),
                degradation_report=report)


def _clock(group, upstream, seen):
    return {f"{group}_upstream_lm_utc": upstream, f"{group}_first_seen_utc": seen,
            f"{group}_effective_avail_utc": max(upstream, seen),
            f"{group}_availability_tier": VERIFIED}


def _raw(leads=(6, 12, 18, 24), *, init=INIT, stations=(STATION,), models=(GFS,)):
    """Complete, independently timed measurements with distinct values per step."""
    first = init + 2 * HOUR
    clocks = {}
    for group in GROUPS:
        clocks.update(_clock(group, first - pd.Timedelta(minutes=2), first))
    rows = []
    for sid in stations:
        for i, model in enumerate(models):
            for lead in leads:
                temp = float(lead / 6 + i)
                rows.append(dict(
                    station_id=sid, model_name=model, forecast_init_time_utc=init,
                    forecast_valid_time_utc=init + lead * HOUR, forecast_lead_hours=lead,
                    missing_reason="ok", is_spread=False, is_official_agency=True,
                    upstream_last_modified_utc=first - pd.Timedelta(minutes=2),
                    wall_clock_first_seen_utc=first, effective_avail_utc=first,
                    availability_tier=VERIFIED, **clocks,
                    forecast_t2m_c=temp, fc_tmax_c=temp + 4, fc_tmin_c=temp - 6,
                    fc_extrema_window_hours=3 if model == IFS else 6,
                    fc_wind_ms=5.0 + i, fc_wind_raw_ms=5.0 + i, fc_u10_ms=3., fc_v10_ms=4.,
                    fc_rh_pct=42., fc_cloud_pct=25., fc_sp_hpa=705.,
                ))
    return pd.DataFrame(rows)


def _query(raw, seed, *, init=INIT, side=None, hist=None):
    query, _ = build_tp08_t2m_query_frame(
        raw, side, seed, init_utc=init, cutoff_utc=init + FAST, history_df=hist,
    )
    assert not query.empty
    return query


def _audit(batch):
    """Require one finite, ordered audit record per actual output slot."""
    rows = batch.rows_df
    assert len(rows) == len(batch.quantiles_audit) > 0
    assert rows.model_tag.eq(batch.model_tag).all()
    assert not rows.duplicated(KEY).any()
    audit = pd.DataFrame(batch.quantiles_audit)
    assert audit[KEY].equals(rows[KEY].astype(audit[KEY].dtypes))
    assert np.isfinite(rows.pred_value).all()
    assert np.isfinite(audit[["y_hat", "y_cold", "gate", "n_eff", "q10", "q50", "q90"]]).all().all()
    np.testing.assert_array_equal(rows.pred_value, audit.y_hat)
    assert (audit.q10 <= audit.q50).all() and (audit.q50 <= audit.q90).all()
    if batch.model_tag == WIND:
        assert audit.p_ge6.between(0., 1.).all() and audit.p_ge6_cold.between(0., 1.).all()
    return audit


def _coverage(batch, stations, leads):
    expected = {(sid, h) for sid in stations for h in leads}
    audit = _audit(batch)
    assert set(map(tuple, audit[KEY].to_numpy())) == expected
    return audit


def _same_predictions(before, after):
    """No inner join, rounding, relative tolerance or NaN-skipping reduction."""
    assert before.keys() == after.keys()
    for tag in before:
        a, b = before[tag], after[tag]
        left, right = (_audit(x).set_index(KEY).sort_index() for x in (a, b))
        pd.testing.assert_index_equal(left.index, right.index)
        assert np.max(np.abs(left.y_hat.to_numpy() - right.y_hat.to_numpy())) == 0.0, tag
        pd.testing.assert_frame_equal(left, right, check_exact=True)
        pd.testing.assert_frame_equal(a.rows_df.set_index(KEY).sort_index(),
                                      b.rows_df.set_index(KEY).sort_index(), check_exact=True)


@pytest.fixture(scope="module")
def live_cycle():
    init = pd.Timestamp("2026-12-21T00:00:00Z")
    live = pd.read_parquet(ROOT / "artifacts/path_clite_v2/live_forecasts_v2.parquet",
                           filters=[("forecast_init_time_utc", "==", init)])
    gate = apply_cutoff_gate(live, init, "fast", RETRO)
    # First restrict to the archive's upstream Fast gate. The bridge also
    # requires wall-clock evidence, so replay as of the actual catch-up harvest.
    raw = gate.admitted_df
    raw = raw.loc[raw.model_name.isin([GFS, AIFS, IFS, "noaa_gefs_avg", "noaa_aigfs"])
                  & ~raw.is_spread & raw.forecast_t2m_c.notna()].copy()
    leads = set().union(*T2M_LEADS.values())
    slots = raw[raw.forecast_lead_hours.isin(leads)].groupby("station_id").forecast_lead_hours.nunique()
    stations = set(slots[slots == len(leads)].index)
    assert len(stations) >= 28
    raw = raw[raw.station_id.isin(stations) & raw.forecast_lead_hours.isin(leads)]
    as_of = raw[[f"{g}_effective_avail_utc" for g in GROUPS]].max().max()
    assert pd.notna(as_of)
    return raw, init, as_of, stations


def test_f01_d5_d7_missing_explicit_nan_degradation(live_cycle, empty_seed, t2m):
    raw, init, as_of, stations = live_cycle
    assert not any(c.startswith(("d5_", "d7_")) for c in raw)
    query, report = build_tp08_t2m_query_frame(
        raw, None, empty_seed, init_utc=init, cutoff_utc=as_of, cutoff_mode=RETRO,
    )
    missing = {
        "d5_ims_snow_binary", "d5_ims_snow_cover_frac_5km", "d5_ims_snow_change_rate_3d",
        "d5_ims_snow_duration_days", "d5_modis_surface_albedo", "d5_modis_albedo_freshness_w",
        "d7_gfs_pblh_m", "d7_gfs_inv_strength_c", "d7_gfs_n2_stability_s2",
        "d7_gfs_lapse_rate_c_km", "d7_gfs_thermal_adv_k_day", "d7_gfs_surface_pressure_hpa",
        "d7_gfs_skt_minus_t2m_c", "d7_gfs_inv_strength_sfc_c", "d7_gfs_u500_ms",
        "d7_gfs_v500_ms", "d7_gfs_wspd500_ms", "d7_gfs_omega500_pas", "gfs_sp_tendency_hpa",
    }
    assert not query.empty and query[sorted(missing)].isna().all().all()
    assert report["degradation_policy"] == "explicit_nan"
    assert missing <= set(report["missing_columns"])
    assert all(report["missing_rate"][c] == 1.0 for c in missing)
    for tag, leads in T2M_LEADS.items():
        batch = t2m[tag].predict_from_frames(
            query, pd.DataFrame(), **_issue(init, cutoff=as_of, mode=RETRO, report=report),
        )
        assert batch.diagnostics["degradation_report"] == report
        _coverage(batch, stations, leads)


def _pressure_side(raw):
    return raw[[*KEY, "forecast_init_time_utc"]].assign(
        d7_gfs_surface_pressure_hpa=700., d7_gfs_avail_time_utc=INIT - HOUR,
    )


def _t2m_batches(t2m, q, hist=None):
    if hist is None:
        hist = pd.DataFrame()
    return {tag: t2m[tag].predict_from_frames(q, hist, **_issue()) for tag in T2M_LEADS}


def _assert_arrival(rows, upstream, seen):
    assert len(rows) > 0
    assert rows.upstream_last_modified_utc.eq(upstream).all()
    assert rows.wall_clock_first_seen_utc.eq(seen).all()
    assert rows.effective_avail_utc.eq(max(upstream, seen)).all()
    assert rows.max_input_effective_avail_utc.eq(max(upstream, seen)).all()


def test_f02_late_pressure_mutations_leave_fast_predictions_and_arrivals_unchanged(empty_seed, t2m):
    raw = _raw().assign(fc_rh_pct=np.nan, fc_cloud_pct=np.nan)
    side = _pressure_side(raw)
    on_time = raw.assign(**_clock("aux", CUT - NS, CUT))
    control = _query(on_time, empty_seed, side=side)
    assert control.gfs_sp_tendency_hpa.eq(5.).all()
    _assert_arrival(control, CUT - NS, CUT)
    results = []
    for pressure in (99999., -99999.):
        late = raw.assign(fc_sp_hpa=pressure, **_clock("aux", CUT - NS, CUT + NS))
        q = _query(late, empty_seed, side=side)
        assert q.d7_gfs_surface_pressure_hpa.eq(700.).all()
        assert q[["fc_sp_hpa", "gfs_sp_tendency_hpa"]].isna().all().all()
        batches = _t2m_batches(t2m, q)
        for batch in batches.values():
            _assert_arrival(batch.rows_df, raw.t2m_upstream_lm_utc.iat[0], raw.t2m_first_seen_utc.iat[0])
        results.append(batches)
    _same_predictions(*results)


def test_f03_early_temperature_late_wind_excluded_from_both_heads(empty_seed, suite, t2m):
    raw = _raw((24,)).assign(fc_rh_pct=np.nan, fc_cloud_pct=np.nan, fc_sp_hpa=np.nan)
    late = raw.assign(**_clock("wind", CUT, CUT + NS),
                      fc_wind_ms=987., fc_wind_raw_ms=987., fc_u10_ms=987., fc_v10_ms=987.)
    admitted = apply_cutoff_gate(late, INIT, "fast", STRICT).admitted_df
    assert admitted.forecast_t2m_c.item() == 4.
    assert admitted[["fc_wind_ms", "fc_wind_raw_ms", "fc_u10_ms", "fc_v10_ms"]].isna().all().all()
    assert _query(raw, empty_seed).fc_wind_ms.item() == 5.
    panel, _ = build_tp08_wind_panel(late, empty_seed, cutoff_utc=CUT)
    assert panel.empty
    assert suite.wind_adapter.predict_from_panel(panel, **_issue()).rows_df.empty

    # A timely second scalar keeps Wind10m scoreable even after GFS is redacted.
    timely = _raw((24,), models=(IFS,)).assign(**_clock("wind", INIT + HOUR, INIT + HOUR + NS))
    omitted = raw.assign(fc_wind_ms=np.nan, fc_wind_raw_ms=np.nan, fc_u10_ms=np.nan, fc_v10_ms=np.nan)
    results = []
    for gfs in (omitted, late):
        mixed = pd.concat([gfs, timely], ignore_index=True)
        q = _query(mixed, empty_seed)
        assert q.fc_GFS.item() == 4. and q.fc_wind_ms.isna().all()
        w, _ = build_tp08_wind_panel(mixed, empty_seed, cutoff_utc=CUT)
        assert w.models_used_csv.item() == "IFS" and w.w_IFS.item() == 5.
        assert w[["w_GFS", "u10_GFS", "v10_GFS"]].isna().all().all()
        temp = t2m[CORE].predict_from_frames(q, pd.DataFrame(), **_issue())
        wind = suite.wind_adapter.predict_from_panel(w, **_issue())
        _assert_arrival(temp.rows_df, raw.t2m_upstream_lm_utc.item(), raw.t2m_first_seen_utc.item())
        _assert_arrival(wind.rows_df, INIT + HOUR, INIT + HOUR + NS)
        results.append({CORE: temp, WIND: wind})
    _same_predictions(*results)


@pytest.mark.parametrize("clock", ["aux_effective_avail_utc", "aux_upstream_lm_utc", "aux_first_seen_utc"])
def test_f04_aux_requires_independent_arrival_evidence(empty_seed, clock):
    raw = _raw((24,))
    side = _pressure_side(raw)
    assert _query(raw, empty_seed, side=side).gfs_sp_tendency_hpa.item() == 5.
    # The schema abbreviates auxiliary upstream_last_modified_utc to upstream_lm_utc.
    raw[clock] = pd.NaT
    q = _query(raw, empty_seed, side=side)
    assert q.fc_GFS.item() == 4. and q.d7_gfs_surface_pressure_hpa.item() == 700.
    assert q[["fc_sp_hpa", "gfs_sp_tendency_hpa", "fc_rh_pct", "fc_cloud_pct"]].isna().all().all()


def _effective_count(donors):
    # Exercise the EWMA gate itself, including on donors rejected by the bridge.
    # Hour stratification is irrelevant to the boundary and would hide a 21Z donor.
    query = pd.DataFrame([dict(station_id=STATION, forecast_init_time=INIT,
                               forecast_valid_time=INIT + DAY, forecast_lead_hours=24,
                               observation_value=np.nan, fc_GFS=4.)])
    panel = pd.concat([donors, query], ignore_index=True)
    panel["cutoff_utc"] = CUT
    stats = compute_ewma_history(panel, ["fc_GFS"], lag_days=0, obs_latency_hours=3.)
    return stats["n_eff"][-1, 0]


def _seed_donor(valid):
    return pd.DataFrame([dict(station_id=STATION, forecast_init_time=valid - DAY,
                              forecast_valid_time=valid, forecast_lead_hours=24,
                              fc_GFS=4., observation_value=1.)])


def test_f05_seed_three_hour_latency_exact_boundary_admitted(empty_seed):
    donor = _seed_donor(INIT - 3 * HOUR)
    hist = build_tp08_causal_t2m_history(replace(empty_seed, history_seed_df=donor),
                                         init_utc=INIT, cutoff_utc=CUT)
    assert hist.obs_available_time.item().value == INIT.value
    assert hist.donor_source.item() == "seed_archive_frozen"
    assert _effective_count(donor) == _effective_count(hist) == 1.


def test_f06_seed_one_ns_beyond_three_hour_boundary_rejected(empty_seed):
    donor = _seed_donor(INIT - 3 * HOUR + NS)
    assert (donor.forecast_valid_time.item() + 3 * HOUR).value == INIT.value + 1
    assert _effective_count(donor) == 0.
    hist = build_tp08_causal_t2m_history(replace(empty_seed, history_seed_df=donor),
                                         init_utc=INIT, cutoff_utc=CUT)
    assert hist.empty and _effective_count(hist) == 0.


def _observations(raw):
    obs = raw[["station_id", "forecast_valid_time_utc"]].drop_duplicates().rename(
        columns={"forecast_valid_time_utc": "valid_time_utc"})
    return obs.assign(obs_first_seen_utc=obs.valid_time_utc + pd.Timedelta(minutes=10),
                      obs_t2m_c=2., obs_wind_ms=7., obs_tmax_24h_c=9., obs_tmin_24h_c=-3.,
                      obs_extrema_window_hours=24, obs_extrema_qc_flag="pass")


def _history(seed, past, obs, init=INIT):
    return build_tp08_causal_t2m_history(
        seed, init_utc=init, cutoff_utc=init + FAST, live_forecasts_df=past,
        live_obs_df=obs, cutoff_mode=STRICT,
    )


def test_f07_live_first_seen_one_ns_after_init_rejected(empty_seed):
    past = _raw((24,), init=INIT - 2 * DAY)
    obs = _observations(past).assign(obs_first_seen_utc=INIT)
    control = _history(empty_seed, past, obs)
    assert control.obs_available_time.item() == INIT and _effective_count(control) > 0.
    late = obs.assign(obs_first_seen_utc=INIT + NS)
    hist = _history(empty_seed, past, late)
    assert hist.empty and _effective_count(hist) == 0.
    assert _effective_count(control.assign(obs_available_time=INIT + NS)) == 0.


def test_f08_live_missing_first_seen_never_becomes_a_prospective_donor(empty_seed):
    past = _raw((24,), init=INIT - 2 * DAY)
    obs = _observations(past)
    assert _effective_count(_history(empty_seed, past, obs)) > 0.
    hist = _history(empty_seed, past, obs.assign(obs_first_seen_utc=pd.NaT))
    assert hist.empty and _effective_count(hist) == 0.


def test_f09_live_observation_latency_applied_exactly_once(empty_seed):
    past = _raw((21,), init=INIT - DAY)
    obs = _observations(past)
    assert obs.valid_time_utc.item() == INIT - 3 * HOUR
    assert obs.obs_first_seen_utc.item() == INIT - pd.Timedelta(hours=2, minutes=50)
    hist = _history(empty_seed, past, obs)
    assert hist.donor_source.item() == "live_paired"
    assert hist.obs_available_time.item().value == INIT.value
    assert _effective_count(hist) == 1.


@pytest.fixture(scope="module")
def station_seed(empty_seed):
    # Hold terrain and NWP geometry fixed while changing station identity, even
    # for synthetic TARGET names which have no entries in the real seed.
    def replicate(df, key):
        template = df[df[key] == STATION]
        assert not template.empty
        return pd.concat([template.assign(**{key: sid}) for sid in (STATION, *LOCKED)],
                         ignore_index=True)

    assert len(HOLDOUT_9_IDS) == 9
    return replace(empty_seed, stations_df=replicate(empty_seed.stations_df, "station_id"),
                   d6_static_df=replicate(empty_seed.d6_static_df, "station_id"),
                   pm_elev_df=replicate(empty_seed.pm_elev_df, "entity_id"))


def _panels(seed, raw, past, obs):
    hist = _history(seed, past, obs)
    q = _query(raw, seed, hist=hist)
    args = dict(init_utc=INIT, cutoff_utc=CUT, live_forecasts_df=past, live_obs_df=obs)
    ext, _ = build_tp08_extrema_panel(raw, seed, **args)
    wind, _ = build_tp08_wind_panel(raw, seed, **args)
    return q, hist, ext, wind


def _predict_six(suite, panels):
    q, hist, ext, wind = panels
    batches = _t2m_batches({a.model_tag: a for a in suite.t2m_adapters}, q, hist)
    tx, tn, _ = suite.extrema_pair.predict_pair(ext, **_issue())
    w = suite.wind_adapter.predict_from_panel(wind, **_issue())
    batches.update({b.model_tag: b for b in (tx, tn, w)})
    for tag, leads in {CORE: (24,), EXT: (12, 24), APP: (6,), TX: (24,), TN: (24,),
                       WIND: (12, 24)}.items():
        _coverage(batches[tag], set(q.station_id), leads)
    return batches


def _check_locked(batches):
    for tag, batch in batches.items():
        a = _audit(batch)
        assert set(a.station_id) == {STATION, *LOCKED}
        locked = a[a.station_id.isin(LOCKED)]
        assert locked.n_eff.eq(0.).all() and locked.gate.eq(0.).all(), tag
        np.testing.assert_array_equal(locked.y_hat, locked.y_cold)
        if tag == WIND:
            np.testing.assert_array_equal(locked.p_ge6, locked.p_ge6_cold)
        warm = a[a.station_id == STATION]
        assert warm.n_eff.gt(0.).all() and warm.gate.gt(0.).all(), tag


def test_f10_future_or_late_observation_mutations_invariant_across_six_suites(empty_seed, suite):
    raw = _raw()
    # The first day supplies real history. The second matches every query hour
    # but is first seen too late. The third ends at init, inside the 3h embargo.
    past = pd.concat([_raw(init=INIT - d * DAY) for d in (3, 2)] +
                     [_raw(init=INIT - DAY)], ignore_index=True)
    obs = _observations(past)
    late = past.forecast_init_time_utc.eq(INIT - 2 * DAY)
    embargoed = obs.valid_time_utc.gt(INIT - 3 * HOUR)
    obs.loc[late, "obs_first_seen_utc"] = INIT + NS
    obs.loc[embargoed, "obs_first_seen_utc"] = INIT
    assert late.sum() == 4 and embargoed.sum() == 1
    allowed = obs.loc[~(late | embargoed)]
    baseline = _predict_six(suite, _panels(empty_seed, raw, past, allowed))
    for batch in baseline.values():
        assert _audit(batch).n_eff.gt(0.).all()
    for value in (9999., -9999.):
        mutated = obs.copy()
        mutated.loc[late | embargoed, LABELS] = value
        panels = _panels(empty_seed, raw, past, mutated)
        for panel in panels[1:]:
            donors = panel.loc[~panel.is_query]
            assert not donors.empty
            assert donors.forecast_valid_time.isin(allowed.valid_time_utc).all()
        _same_predictions(baseline, _predict_six(suite, panels))


def test_f11_all_locked_observation_mutations_invariant_across_six_suites(station_seed, suite):
    stations = (STATION, *LOCKED)
    raw = _raw(stations=stations)
    past = _raw(stations=stations, init=INIT - 2 * DAY)
    obs = _observations(past)
    results = []
    for value in (9999., -9999.):
        mutated = obs.copy()
        mutated.loc[mutated.station_id.isin(LOCKED), LABELS] = value
        panels = _panels(station_seed, raw, past, mutated)
        assert set(panels[0].station_id) == set(stations)
        for panel in panels[1:]:
            assert set(panel.loc[~panel.is_query, "station_id"]) == {STATION}
        batches = _predict_six(suite, panels)
        _check_locked(batches)
        results.append(batches)
    _same_predictions(*results)


def test_f12_d8_rejects_future_neighbor_and_cached_residuals(empty_seed, t2m):
    raw = _raw()
    # Use five distinct donor days at the query elevation so all three D8
    # features, including the minimum-sample band statistic, have support.
    neighbor = "NEIGHBOR"
    st = empty_seed.stations_df.loc[empty_seed.stations_df.station_id == STATION]
    geo = pd.concat([st, st.assign(station_id=neighbor, latitude=st.latitude + .1)], ignore_index=True)
    seed = replace(empty_seed, stations_df=geo)
    donors = pd.DataFrame(dict(
        station_id=neighbor, station_elev_m=st.station_elev_m.item(),
        forecast_valid_time=[INIT - d * DAY for d in range(1, 6)],
        forecast_lead_hours=24, observation_value=1., fc_GFS=4., dz_GFS=0.,
    ))
    donors["forecast_init_time"] = donors.forecast_valid_time - DAY
    cols = list(D8_DETRENDED_DYNAMIC_3)
    hist = build_tp08_causal_t2m_history(replace(seed, history_seed_df=donors), init_utc=INIT)
    control = _query(raw, seed, hist=hist)
    assert np.isfinite(control[cols]).all().all()
    np.testing.assert_allclose(control[cols], 3., rtol=0., atol=1e-14)
    baseline = _t2m_batches(t2m, _query(raw, seed))
    for poison in (9999., -9999.):
        future = hist.assign(observation_value=poison, obs_available_time=INIT + NS)
        future[cols] = poison
        side = raw[[*KEY, "forecast_init_time_utc"]].copy()
        side[cols] = poison
        q = _query(raw, seed, side=side, hist=future)
        assert q[cols].isna().all().all()
        _same_predictions(baseline, _t2m_batches(t2m, q))
        cached = donors.copy()
        cached[cols] = poison
        clean = build_tp08_causal_t2m_history(replace(seed, history_seed_df=cached), init_utc=INIT)
        assert len(clean) == 5 and clean[cols].isna().all().all()


def test_f13_late_forecast_rejected_even_when_observation_is_early(empty_seed):
    past = _raw((24,), init=INIT - 2 * DAY)
    obs = _observations(past)
    assert obs.obs_first_seen_utc.item() < INIT - 3 * HOUR
    control = _history(empty_seed, past.assign(**_clock("t2m", INIT - NS, INIT)), obs)
    assert control.fc_available_time.item() == INIT and _effective_count(control) > 0.
    late = past.assign(**_clock("t2m", INIT - NS, INIT + NS))
    hist = _history(empty_seed, late, obs)
    assert hist.empty and _effective_count(hist) == 0.
    assert _effective_count(control.assign(fc_available_time=INIT + NS)) == 0.


@pytest.mark.parametrize("column", ["forecast_lead_hours", "lead_hours", "lead_h", "lead"])
def test_f14_lead_columns_forbidden_on_observations(empty_seed, column):
    past = _raw(init=INIT - 2 * DAY)
    bad = _observations(past).assign(**{column: 24})
    with pytest.raises(ValueError, match=rf"forbidden lead .*'{column}'"):
        _history(empty_seed, past, bad)
    for build in (build_tp08_extrema_panel, build_tp08_wind_panel):
        with pytest.raises(ValueError, match=rf"forbidden lead .*'{column}'"):
            build(_raw(), empty_seed, cutoff_utc=CUT, live_forecasts_df=past, live_obs_df=bad)
    with pytest.raises(ValueError, match=rf"forbidden lead .*'{column}'"):
        _validate_and_filter_obs(bad, INIT)


def test_f15_reconciliation_hidden_until_its_own_arrival_in_bridge_and_verification(empty_seed):
    past = _raw((24,), init=INIT - 2 * DAY)
    obs = _observations(past).assign(obs_reconciled_ghcnh_c=-42., obs_reconciled_utc=INIT + NS,
                                     obs_reconciled_source="GHCNh")
    before = _history(empty_seed, past, obs)
    visible = _validate_and_filter_obs(obs, INIT)
    assert before.observation_value.item() == visible.obs_t2m_c.item() == 2.
    assert before.obs_available_time.item() == INIT - DAY + 3 * HOUR
    assert visible[["obs_reconciled_ghcnh_c", "obs_reconciled_utc",
                    "obs_reconciled_source"]].isna().all().all()
    after = _history(empty_seed, past, obs, init=INIT + NS)
    visible = _validate_and_filter_obs(obs, INIT + NS)
    assert after.observation_value.item() == visible.obs_reconciled_ghcnh_c.item() == -42.
    assert after.obs_available_time.item() == visible.obs_reconciled_utc.item() == INIT + NS
    assert visible.obs_reconciled_source.item() == "GHCNh"


def test_m01_frozen_t2m_live_all_stations_finite_and_ordered(live_cycle, seed, t2m):
    raw, init, as_of, stations = live_cycle
    assert len(stations) >= 28
    history = build_tp08_causal_t2m_history(seed, init_utc=init, cutoff_utc=as_of, cutoff_mode=RETRO)
    history = history[history.station_id.isin(stations)].sort_values("forecast_valid_time")
    history = history.groupby(["station_id", history.forecast_valid_time.dt.hour]).tail(2)
    assert not history.empty
    q, report = build_tp08_t2m_query_frame(
        raw, None, seed, init_utc=init, cutoff_utc=as_of, cutoff_mode=RETRO, history_df=history,
    )
    for tag, leads in T2M_LEADS.items():
        batch = t2m[tag].predict_from_frames(
            q, history, **_issue(init, cutoff=as_of, mode=RETRO, report=report),
        )
        assert batch.model_tag == tag
        assert batch.rows_df.model_artifact_sha256.eq(t2m[tag].bundle_sha256).all()
        _coverage(batch, stations, leads)


def test_m02_core_rejects_12z_even_with_supported_leads(empty_seed, t2m):
    init = INIT + 12 * HOUR
    q = _query(_raw((24, 48, 72), init=init), empty_seed, init=init)
    batch = t2m[CORE].predict_from_frames(q, pd.DataFrame(), **_issue(init))
    assert batch.rows_df.empty and not batch.quantiles_audit
    assert batch.skipped_reasons == {"unsupported_init_hour": 3}


def test_m03_appendix_rejects_24h(empty_seed, t2m):
    q = _query(_raw((24,)), empty_seed)
    batch = t2m[APP].predict_from_frames(q, pd.DataFrame(), **_issue())
    assert batch.rows_df.empty and not batch.quantiles_audit
    assert batch.skipped_reasons == {"unsupported_lead_hours": 1}


def test_m04_appendix_18h_requires_explicit_opt_in(empty_seed, engine):
    q = _query(_raw((6, 18)), empty_seed)
    default = TP08T2mShadowAdapter(engine.artifact_store, model_tag=APP, num_threads=1)
    opted_in = TP08T2mShadowAdapter(engine.artifact_store, model_tag=APP, allow_18h=True, num_threads=1)
    restricted = default.predict_from_frames(q, pd.DataFrame(), **_issue())
    assert restricted.skipped_reasons == {"unsupported_lead_hours": 1}
    _coverage(restricted, [STATION], [6])
    enabled = opted_in.predict_from_frames(q, pd.DataFrame(), **_issue())
    _coverage(enabled, [STATION], [6, 18])
    assert not enabled.skipped_reasons


def test_m05_adapters_enforce_locked_identity_even_with_usable_history(empty_seed, suite):
    past = _raw(init=INIT - 2 * DAY)
    warm_panels = _panels(empty_seed, _raw(), past, _observations(past))
    # Bypass the bridge's donor exclusion: present every adapter with the
    # very same usable history and a misleading, unlocked split for each ID.
    panels = [
        pd.concat([frame.assign(station_id=sid, split="test") for sid in (STATION, *LOCKED)],
                  ignore_index=True)
        for frame in warm_panels
    ]
    _check_locked(_predict_six(suite, panels))


def _inject(monkeypatch, model, change):
    """Alter only the specified component after running the real frozen head."""
    predict = model.predict_components

    def perturbed(*args, **kwargs):
        result = predict(*args, **kwargs)
        change(result)
        return result

    monkeypatch.setattr(model, "predict_components", perturbed)


@pytest.mark.parametrize("tail,offset", [("q10", 1.), ("q90", -1.)])
def test_m06_quantile_inversion_is_an_adapter_error(empty_seed, t2m, monkeypatch, tail, offset):
    q = _query(_raw((24,)), empty_seed)

    def invert(result):
        result[tail] = result["q50"] + offset

    _inject(monkeypatch, t2m[CORE].model, invert)
    with pytest.raises(ValueError, match="Inverted prediction quantiles"):
        t2m[CORE].predict_from_frames(q, pd.DataFrame(), **_issue())


def _daily_history_panel(seed, cold=None):
    past = _raw(init=INIT - 2 * DAY)
    obs = _observations(past)
    if cold:
        obs[f"obs_{cold}_24h_c"] = np.nan
    panel, _ = build_tp08_extrema_panel(_raw(), seed, cutoff_utc=CUT, live_forecasts_df=past,
                                         live_obs_df=obs)
    assert panel.is_query.tolist() == [False, True]
    return panel


def _force_warm_prediction(monkeypatch, model, value):
    def invert(result):
        assert result["n_eff"][-1] > 0.
        result["y_hat"] = result["y_hat"].copy()
        result["y_hat"][-1] = value

    _inject(monkeypatch, model, invert)


def test_m07_joint_projection_removes_forced_inversion(empty_seed, suite, monkeypatch):
    panel = _daily_history_panel(empty_seed)
    pair = suite.extrema_pair
    _force_warm_prediction(monkeypatch, pair.tmax_model, -2.)
    _force_warm_prediction(monkeypatch, pair.tmin_model, 8.)
    tx, tn, physics = pair.predict_pair(panel, **_issue())
    assert physics["pre_joint_inversions"] == physics["total_paired_outputs"] == 1
    assert physics["post_joint_inversions"] == 0
    assert physics["max_joint_adjustment_c"] == 5.
    assert _audit(tx).y_hat.item() == _audit(tn).y_hat.item() == 3.
    assert (tx.rows_df.pred_value >= tn.rows_df.pred_value).all()


@pytest.mark.parametrize("cold", ["tmax", "tmin"])
def test_m08_one_sided_cold_projection_preserves_original_bits(empty_seed, suite, monkeypatch, cold):
    panel = _daily_history_panel(empty_seed, cold=cold)
    pair = suite.extrema_pair
    cold_model, warm_model = ((pair.tmax_model, pair.tmin_model) if cold == "tmax"
                              else (pair.tmin_model, pair.tmax_model))
    before = cold_model.predict_components(panel)
    assert before["n_eff"][-1] == 0.
    fixed = before["y_cold"][-1]
    forced = fixed + (12. if cold == "tmax" else -12.)
    _force_warm_prediction(monkeypatch, warm_model, forced)
    tx, tn, physics = pair.predict_pair(panel, **_issue())
    assert physics["pre_joint_inversions"] == physics["one_sided_cold_pairs"] == 1
    assert physics["post_joint_inversions"] == 0
    assert physics["max_joint_adjustment_c"] == abs(forced - fixed)
    assert (tx.rows_df.pred_value >= tn.rows_df.pred_value).all()
    locked, active = (_audit(tx), _audit(tn)) if cold == "tmax" else (_audit(tn), _audit(tx))
    assert locked.n_eff.item() == 0. and active.n_eff.item() > 0.
    for value in (locked.y_cold.item(), locked.y_hat.item()):
        assert np.float64(value).tobytes() == np.float64(fixed).tobytes()
    assert active.y_hat.item() == fixed and active.y_hat.item() != forced


def _check_native_rejection(seed, complete, broken, code, stride):
    # Isolate native aggregation, then leave all temperature samples in the
    # bridge input. AIFS keeps the slot visible even after losing its peer.
    def native(frame):
        return aggregate_24h_forecast_extrema(frame.drop(columns="forecast_t2m_c"), target_leads=(24,))

    def mixed_panel(frame):
        mixed = pd.concat([frame, _raw(models=(AIFS,))], ignore_index=True)
        panel, _ = build_tp08_extrema_panel(mixed, seed, cutoff_utc=CUT)
        assert panel.forecast_lead_hours.item() == 24
        assert panel.fc_tmax_AIFS.item() == 4. and panel.fc_tmin_AIFS.item() == 1.
        return panel

    method = f"native_{stride}h_agg_24h"
    assert native(complete).extrema_method.item() == method
    control = mixed_panel(complete)
    assert control[f"extrema_method_{code}"].item() == method
    assert control[f"fc_tmax_{code}"].item() == complete.fc_tmax_c.max()
    assert control[f"fc_tmin_{code}"].item() == complete.fc_tmin_c.min()

    assert native(broken).empty
    panel = mixed_panel(broken)
    assert panel.models_used_csv.item() == "AIFS" and panel.n_models_used.item() == 1
    for field in ("fc_tmax", "fc_tmin", "extrema_method"):
        assert pd.isna(panel[f"{field}_{code}"].item())


@pytest.mark.parametrize("model,code,stride", [(IFS, "IFS", 3), (GFS, "GFS", 6)])
def test_m09_missing_extrema_substep_blocks_native_24h(empty_seed, model, code, stride):
    complete = _raw(range(stride, 25, stride), models=(model,))
    broken = complete.loc[complete.forecast_lead_hours != 3 * stride]
    assert len(broken) == 24 // stride - 1
    _check_native_rejection(empty_seed, complete, broken, code, stride)


@pytest.mark.parametrize("model,code,stride,wrong", [(GFS, "GFS", 6, 3), (IFS, "IFS", 3, 12)])
def test_m10_wrong_native_extrema_window_duration_rejected(empty_seed, model, code, stride, wrong):
    complete = _raw(range(stride, 25, stride), models=(model,))
    broken = complete.copy()
    broken.loc[broken.forecast_lead_hours == 12, "fc_extrema_window_hours"] = wrong
    assert broken.fc_extrema_window_hours.eq(wrong).sum() == 1
    _check_native_rejection(empty_seed, complete, broken, code, stride)


def test_m11_12z_24_48_72_rejected_as_non_utc_day_end(empty_seed, suite):
    init = INIT + 12 * HOUR
    raw = _raw(range(6, 85, 6), init=init)
    rejected, report = build_tp08_extrema_panel(
        raw, empty_seed, cutoff_utc=init + FAST, target_leads=(24, 48, 72),
    )
    assert rejected.empty and report["skipped_reasons"] == {"non_utc_day_end_lead": 3}
    pair = suite.extrema_pair
    tx, tn, physics = pair.predict_pair(rejected, **_issue(init, report=report))
    assert physics["total_paired_outputs"] == 0
    for batch in (tx, tn):
        assert batch.rows_df.empty and not batch.quantiles_audit
        assert batch.skipped_reasons == report["skipped_reasons"]

    # Keep init, lead and valid time consistent so only the UTC day rule fails.
    valid, _ = build_tp08_extrema_panel(raw, empty_seed, cutoff_utc=init + FAST)
    for lead in (24, 48, 72):
        end = init + lead * HOUR
        forced = valid.loc[valid.forecast_lead_hours == lead + 12].assign(
            forecast_lead_hours=lead, lead_h_end=lead, forecast_valid_time=end,
            forecast_valid_time_utc=end, obs_valid_end_utc=end, target_date_utc=end - DAY,
        )
        assert len(forced) == 1 and end.hour == 12
        with pytest.raises(ValueError, match="UTC calendar day-end"):
            pair.predict_pair(forced, **_issue(init))


def test_m12_12z_36_60_84_utc_day_windows_verified(empty_seed, suite):
    init = INIT + 12 * HOUR
    windows = {36: (18, 24, 30, 36), 60: (42, 48, 54, 60), 84: (66, 72, 78, 84)}
    raw = _raw(range(6, 85, 6), init=init)
    # Put the peaks and troughs inside each day and larger decoys before it.
    raw.loc[raw.forecast_lead_hours.isin([12, 24, 48, 72]), "fc_tmax_c"] = [49., 35., 30., 25.]
    raw.loc[raw.forecast_lead_hours.isin([12, 30, 54, 78]), "fc_tmin_c"] = [-49., -35., -30., -25.]
    panel, report = build_tp08_extrema_panel(
        raw, empty_seed, cutoff_utc=init + FAST, target_leads=tuple(windows),
    )
    assert not report.get("skipped_reasons")
    assert sorted(panel.forecast_lead_hours) == list(windows)
    samples = raw.set_index("forecast_lead_hours")
    for row in panel.itertuples():
        steps = windows[row.forecast_lead_hours]
        end = init + steps[-1] * HOUR
        assert row.obs_valid_end_utc == row.forecast_valid_time == end
        assert row.obs_valid_end_utc.hour == 0
        assert row.target_date_utc == end - DAY
        expected = samples.loc[list(steps)]
        path = [row.fc_t2m_06z_GFS, row.fc_t2m_12z_GFS, row.fc_t2m_18z_GFS, row.fc_t2m_24z_GFS]
        np.testing.assert_array_equal(path, expected.forecast_t2m_c)
        assert row.extrema_method_GFS == "native_6h_agg_24h"
        assert row.fc_tmax_GFS == expected.fc_tmax_c.max()
        assert row.fc_tmin_GFS == expected.fc_tmin_c.min()

    tx, tn, physics = suite.extrema_pair.predict_pair(panel, **_issue(init, report=report))
    assert physics["total_paired_outputs"] == 3 and physics["post_joint_inversions"] == 0
    for batch in (tx, tn):
        _coverage(batch, [STATION], windows)
        rows = batch.rows_df
        assert rows.forecast_valid_time_utc.eq(init + pd.to_timedelta(rows.forecast_lead_hours, unit="h")).all()
    high, low = (b.rows_df.set_index(KEY).pred_value.sort_index() for b in (tx, tn))
    assert (high >= low).all()


def test_m13_negative_wind_clamped_preserving_raw_unclamped(empty_seed, suite, monkeypatch):
    import inspect
    from tp08_extvars import wind_model as wm

    assert "raw_override_for_test" not in inspect.signature(suite.wind_adapter.predict_from_panel).parameters

    # 1. Authentic negative pre-clamp on locked cold-start station (WMO_52737, ColdHead)
    cold_stn = HOLDOUT_9_IDS[0]
    raw_cold = _raw((12, 24, 48), stations=(cold_stn,)).assign(
        fc_wind_ms=0.0, fc_wind_raw_ms=0.0, fc_u10_ms=0.0, fc_v10_ms=0.0,
    )
    panel_cold, _ = build_tp08_wind_panel(raw_cold, empty_seed, cutoff_utc=CUT)

    orig_prior = suite.wind_adapter.model.prior.apply_prior_arrays

    def _calm_prior(df_in, raw_in, dz_in):
        base, adj, scale, offset = orig_prior(df_in, raw_in, dz_in)
        return np.full_like(base, 0.10), adj, scale, offset

    def _force_neg_cold(boosters, X):
        if boosters is suite.wind_adapter.model.cold_boosters_:
            return np.array([-8.0, 0.0, 2.0], dtype=np.float64)[: len(X)]
        return np.zeros(len(X), dtype=np.float64)

    with monkeypatch.context() as mp:
        mp.setattr(suite.wind_adapter.model.prior, "apply_prior_arrays", _calm_prior)
        mp.setattr(wm, "_mean_score", _force_neg_cold)
        batch_cold = suite.wind_adapter.predict_from_panel(panel_cold, **_issue())
    _coverage(batch_cold, [cold_stn], (12, 24, 48))
    rows_c = batch_cold.rows_df.sort_values("forecast_lead_hours").reset_index(drop=True)
    assert rows_c.loc[0, "pred_raw_unclamped"] < 0.0
    assert rows_c.loc[0, "pred_value"] == 0.0 and not np.signbit(rows_c.loc[0, "pred_value"])
    assert bool(rows_c.loc[0, "wind_clamped"]) is True
    assert bool(rows_c.loc[1, "wind_clamped"]) is False and rows_c.loc[1, "pred_value"] > 0.0
    assert bool(rows_c.loc[2, "wind_clamped"]) is False and rows_c.loc[2, "pred_value"] > 0.0
    assert batch_cold.diagnostics["wind_clamped_count"] == 1
    assert batch_cold.diagnostics["n_cold"] == 3 and batch_cold.diagnostics["n_locked"] == 3

    # 2. Authentic negative pre-clamp on warm existing station (HistHead, real untouched prior!)
    past_parts = []
    obs_rows = []
    for d in range(2, 7):
        d_init = INIT - d * DAY
        past_parts.append(_raw((12, 24, 48), init=d_init, stations=(STATION,)))
        for lead in (12, 24, 48):
            obs_rows.append({
                "station_id": STATION, "valid_time_utc": d_init + lead * HOUR,
                "obs_first_seen_utc": d_init + lead * HOUR + 3 * HOUR, "obs_wind_ms": 0.0,
            })
    raw_warm = _raw((12, 24, 48), stations=(STATION,)).assign(
        fc_wind_ms=0.0, fc_wind_raw_ms=0.0, fc_u10_ms=0.0, fc_v10_ms=0.0,
    )
    panel_warm, _ = build_tp08_wind_panel(
        raw_warm, empty_seed, cutoff_utc=CUT,
        live_forecasts_df=pd.concat(past_parts, ignore_index=True),
        live_obs_df=pd.DataFrame(obs_rows),
    )

    def _force_neg_hist(boosters, X):
        out = np.zeros(len(X), dtype=np.float64)
        if boosters is suite.wind_adapter.model.hist_boosters_:
            out[-3:] = np.array([-20.0, 0.5, 2.0], dtype=np.float64)
        return out

    with monkeypatch.context() as mp:
        mp.setattr(wm, "_mean_score", _force_neg_hist)
        batch_warm = suite.wind_adapter.predict_from_panel(panel_warm, **_issue())
    rows_w = batch_warm.rows_df.sort_values("forecast_lead_hours").reset_index(drop=True)
    assert batch_warm.diagnostics["n_warm"] == 3
    assert rows_w.loc[0, "pred_raw_unclamped"] < 0.0
    assert rows_w.loc[0, "pred_value"] == 0.0 and not np.signbit(rows_w.loc[0, "pred_value"])
    assert bool(rows_w.loc[0, "wind_clamped"]) is True
    assert batch_warm.diagnostics["wind_clamped_count"] == 1

    # 3. Mismatch between y_hat and max(0.0, y_raw_unclamped) MUST fail closed
    orig_predict = suite.wind_adapter.model.predict_components

    def _corrupt_clamp(panel, **kw):
        res = orig_predict(panel, **kw)
        res["y_raw_unclamped"] = res["y_hat"] - 5.0
        return res

    with monkeypatch.context() as mp:
        mp.setattr(suite.wind_adapter.model, "predict_components", _corrupt_clamp)
        with pytest.raises(ValueError, match="non-negative clamp"):
            suite.wind_adapter.predict_from_panel(panel_cold, **_issue())


def test_m14_naefs_gespr_spread_never_emitted_as_wind_point(empty_seed, engine):
    spread = _raw((12, 24), models=("naefs_bc_gespr",)).assign(
        is_spread=True, fc_wind_ms=91., fc_wind_raw_ms=91., **_clock("wind", CUT - NS, CUT),
    )
    point = _raw((24,))
    mixed = pd.concat([point, spread], ignore_index=True)
    # Exercise the spread flag independently of the model-name filter too.
    for frame in (spread, spread.assign(model_name=IFS)):
        panel, _ = build_tp08_wind_panel(frame, empty_seed, cutoff_utc=CUT)
        assert panel.empty
    expected, _ = build_tp08_wind_panel(point, empty_seed, cutoff_utc=CUT)
    actual, _ = build_tp08_wind_panel(mixed, empty_seed, cutoff_utc=CUT)
    assert expected.models_used_csv.item() == "GFS" and expected.w_GFS.item() == 5.
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    # Give the legacy history builder a causal pair in both engine runs.
    past = _raw((24,), init=INIT - 2 * DAY)

    def wind_rows(frame):
        shadow, gate, _ = engine.generate_shadow_frame(
            pd.concat([past, frame], ignore_index=True), _observations(past),
            cycle_utc=INIT, cutoff_channel="fast", cutoff_mode=STRICT,
            issued_utc=CUT + NS, target_leads=(12, 24),
        )
        assert len(gate.admitted_df) == len(frame)
        return shadow.loc[shadow.target_var == "wind10m_ms"].reset_index(drop=True)

    # The spread is alone at 12h and competes with a valid point at 24h.
    baseline = wind_rows(point)
    assert set(baseline.model_tag) == {"raw_noaa_gfs", WIND}
    assert baseline.forecast_lead_hours.eq(24).all()
    pd.testing.assert_frame_equal(wind_rows(mixed), baseline, check_exact=True)


def test_m15_all_nan_predictions_fail_coverage_guard(empty_seed, t2m, monkeypatch):
    query = _query(_raw((24, 48, 72)), empty_seed)

    def erase_predictions(result):
        assert len(result["y_hat"]) == 3 and np.isfinite(result["y_hat"]).all()
        result["y_hat"] = np.full(3, np.nan)

    _inject(monkeypatch, t2m[CORE].model, erase_predictions)
    with pytest.raises(ValueError, match="degenerate all-NaN predictions on 3 query rows"):
        t2m[CORE].predict_from_frames(query, pd.DataFrame(), **_issue())


def test_m16_single_substep_1ns_late_excluded_or_drops_dependency(empty_seed, suite):
    raw = _raw(models=(GFS, AIFS))
    step = raw.model_name.eq(GFS) & raw.forecast_lead_hours.eq(12)
    assert step.sum() == 1
    raw.loc[step, ["fc_tmax_c", "fc_tmin_c"]] = [45., -45.]
    for col, value in _clock("extrema", CUT - NS, CUT).items():
        raw.loc[step, col] = value
    on_time = apply_cutoff_gate(raw, INIT, "fast", STRICT).admitted_df
    control, _ = build_tp08_extrema_panel(on_time, empty_seed, cutoff_utc=CUT)
    assert control.models_used_csv.item() == "AIFS,GFS"
    assert control.fc_tmax_GFS.item() == 45. and control.fc_tmin_GFS.item() == -45.
    _assert_arrival(control, CUT - NS, CUT)

    late = raw.copy()
    for col, value in _clock("extrema", CUT - NS, CUT + NS).items():
        late.loc[step, col] = value
    admitted = apply_cutoff_gate(late, INIT, "fast", STRICT).admitted_df
    block = admitted.loc[admitted.model_name.eq(GFS) & admitted.forecast_lead_hours.eq(12)]
    assert block.forecast_t2m_c.item() == 2.
    assert block[["fc_tmax_c", "fc_tmin_c"]].isna().all().all()

    # Compare both defenses independently against physically absent extrema.
    omitted = raw.copy()
    omitted.loc[step, ["fc_tmax_c", "fc_tmin_c"]] = np.nan
    results = []
    for frame in (omitted, late, admitted):
        panel, _ = build_tp08_extrema_panel(frame, empty_seed, cutoff_utc=CUT)
        assert panel.models_used_csv.item() == "AIFS" and panel.n_models_used.item() == 1
        assert panel[["fc_tmax_GFS", "fc_tmin_GFS"]].isna().all().all()
        assert panel.fc_t2m_12z_GFS.item() == 2.
        tx, tn, _ = suite.extrema_pair.predict_pair(panel, **_issue())
        for batch in (tx, tn):
            assert batch.rows_df.models_used_csv.item() == "AIFS"
            _assert_arrival(batch.rows_df, raw.t2m_upstream_lm_utc.iat[0], raw.t2m_first_seen_utc.iat[0])
        results.append({TX: tx, TN: tn})
    _same_predictions(results[0], results[1])
    _same_predictions(results[0], results[2])


@pytest.mark.parametrize("first", GROUPS)
def test_m17_four_group_arrival_combination_exact_max(empty_seed, suite, first):
    # Rotate which group is seen last. Reverse the upstream order so copying
    # the whole arrival of the latest group cannot satisfy both maxima.
    start = GROUPS.index(first)
    order = GROUPS[start:] + GROUPS[:start]
    clocks = {group: (CUT - (10 - i) * NS, CUT - (i + 1) * NS)
              for i, group in enumerate(order)}
    if first == "t2m":
        # A small clock skew makes upstream determine effective wind arrival.
        clocks["wind"] = (CUT - 2 * NS, CUT - 6 * NS)
    raw = _raw()
    for group, (upstream, seen) in clocks.items():
        raw = raw.assign(**_clock(group, upstream, seen))
    # The daily pair only samples wind and humidity/cloud at 12Z and 00Z.
    # Neither point adapter requests 18h in this configuration.
    for group in ("wind", "aux"):
        for col, value in _clock(group, CUT - NS, CUT).items():
            raw.loc[raw.forecast_lead_hours == 18, col] = value

    panels = _panels(empty_seed, raw, None, None)
    batches = _predict_six(suite, panels)
    for tag, batch in batches.items():
        if tag in (TX, TN):
            used = GROUPS
        elif tag == WIND:
            used = ("wind", "aux")
        else:
            used = ("t2m", "wind", "aux")
        upstream = max(clocks[group][0] for group in used)
        seen = max(clocks[group][1] for group in used)
        _assert_arrival(batch.rows_df, upstream, seen)


@pytest.mark.parametrize(
    "case,lm_delta_s,lm_delta_ns,eff_extra_ns,row_tier,admitted",
    [
        ("stale_boundary_ok", -3600, 0, 0, VERIFIED, True),
        ("stale_plus_1ns_rejected", -3600, -1, 0, VERIFIED, False),
        ("future_lm_boundary_ok", 120, 0, 0, VERIFIED, True),
        ("future_lm_minus_1ns_rejected", 120, 1, 0, VERIFIED, False),
        ("spoofed_eff_neq_max_rejected", -60, 0, 1, VERIFIED, False),
        ("row_tier_unavailable_rejected", -60, 0, 0, "live_unavailable", False),
    ],
)
def test_f16_spoofed_verified_tier_outside_wallclock_window_rejected_queries_and_donors(
    empty_seed, engine, case, lm_delta_s, lm_delta_ns, eff_extra_ns, row_tier, admitted,
):
    from path_clite_v2.tp08_feature_bridge import compute_gated_gfs_sp_tendency

    # 1. Direct query checks across t2m, extrema, wind, and compute_gated_gfs_sp_tendency
    seen = CUT - pd.Timedelta(minutes=5)
    lm = seen + pd.Timedelta(seconds=lm_delta_s) + pd.Timedelta(lm_delta_ns, unit="ns")
    eff = max(lm, seen) + pd.Timedelta(eff_extra_ns, unit="ns")

    raw_q = _raw((6, 12, 18, 24)).assign(
        availability_tier=row_tier,
        upstream_last_modified_utc=lm,
        wall_clock_first_seen_utc=seen,
        effective_avail_utc=eff,
    )
    for g in GROUPS:
        raw_q[f"{g}_upstream_lm_utc"] = lm
        raw_q[f"{g}_first_seen_utc"] = seen
        raw_q[f"{g}_effective_avail_utc"] = eff
        raw_q[f"{g}_availability_tier"] = VERIFIED

    q_t2m, _ = build_tp08_t2m_query_frame(raw_q, None, empty_seed, cutoff_utc=CUT)
    q_ext, _ = build_tp08_extrema_panel(raw_q, empty_seed, cutoff_utc=CUT)
    q_wnd, _ = build_tp08_wind_panel(raw_q, empty_seed, cutoff_utc=CUT)
    assert (not q_t2m.empty) is admitted
    assert (not q_ext.empty) is admitted
    assert (not q_wnd.empty) is admitted

    sp_tend = compute_gated_gfs_sp_tendency(
        650.0, 648.0, (eff, lm, seen, VERIFIED if row_tier == VERIFIED else row_tier),
        cutoff_utc=CUT, d7_available_utc=INIT - HOUR, causal_limit=INIT, cutoff_mode=STRICT,
    )
    assert bool(np.isfinite(sp_tend)) is admitted

    # 2. Historical donor spoofing through full ShadowEngineV2 across all 6 TP-0.8 suites
    if not admitted:
        donor_init = INIT - 2 * DAY
        d_seen = donor_init + pd.Timedelta(hours=5)
        d_lm = d_seen + pd.Timedelta(seconds=lm_delta_s) + pd.Timedelta(lm_delta_ns, unit="ns")
        d_eff = max(d_lm, d_seen) + pd.Timedelta(eff_extra_ns, unit="ns")
        donor = _raw((6, 12, 18, 24), init=donor_init).assign(
            availability_tier=row_tier,
            upstream_last_modified_utc=d_lm,
            wall_clock_first_seen_utc=d_seen,
            effective_avail_utc=d_eff,
        )
        for g in GROUPS:
            donor[f"{g}_upstream_lm_utc"] = d_lm
            donor[f"{g}_first_seen_utc"] = d_seen
            donor[f"{g}_effective_avail_utc"] = d_eff
            donor[f"{g}_availability_tier"] = VERIFIED
        obs_rows = [
            {
                "station_id": STATION, "valid_time_utc": donor_init + h * HOUR,
                "obs_first_seen_utc": donor_init + h * HOUR + 3 * HOUR,
                "obs_t2m_c": 12.0, "obs_wind_ms": 9.0,
                "obs_tmax_24h_c": 20.0 if h == 24 else np.nan,
                "obs_tmin_24h_c": -10.0 if h == 24 else np.nan,
                "obs_extrema_window_hours": 24 if h == 24 else None,
                "obs_extrema_qc_flag": "pass" if h == 24 else None,
            }
            for h in (6, 12, 18, 24)
        ]
        obs_df = pd.DataFrame(obs_rows)
        live_ok = _raw((6, 12, 18, 24))
        base_df, _, _ = engine.generate_shadow_frame(
            live_ok, obs_df, cycle_utc=INIT, cutoff_channel="fast", cutoff_mode=STRICT,
            issued_utc=CUT + pd.Timedelta(seconds=5), target_leads=(6, 12, 24),
            extrema_leads=(24,), tp08_extrema_leads=(24,),
        )
        spoof_df, _, _ = engine.generate_shadow_frame(
            pd.concat([live_ok, donor], ignore_index=True), obs_df,
            cycle_utc=INIT, cutoff_channel="fast", cutoff_mode=STRICT,
            issued_utc=CUT + pd.Timedelta(seconds=5), target_leads=(6, 12, 24),
            extrema_leads=(24,), tp08_extrema_leads=(24,),
        )
        tp08_tags = {CORE, EXT, APP, TX, TN, WIND}
        b_tp = base_df.loc[base_df.model_tag.isin(tp08_tags)].sort_values(
            ["model_tag", "target_var", "forecast_lead_hours"]
        ).reset_index(drop=True)
        s_tp = spoof_df.loc[spoof_df.model_tag.isin(tp08_tags)].sort_values(
            ["model_tag", "target_var", "forecast_lead_hours"]
        ).reset_index(drop=True)
        assert set(b_tp.model_tag) == tp08_tags
        np.testing.assert_array_equal(b_tp.pred_value.to_numpy(), s_tp.pred_value.to_numpy())


def test_m18_wind_extrema_direct_clocks_isolation_ogimet_batch_and_lag():
    from tp08_extvars import tmax_tmin_model as tm
    from tp08_extvars import wind_model as wm

    def _wind_row(sid, init, lead, obs, **extra):
        valid = init + lead * HOUR
        row = {
            "station_id": sid, "forecast_init_time": init, "forecast_valid_time": valid,
            "forecast_lead_hours": lead, "obs_wind_ms": obs,
            "w_IFS": 5.0, "w_AIFS": 5.0, "w_GFS": 5.0, "w_AI_GFS": 5.0,
        }
        row.update(extra)
        return row

    def _wind_neff(rows, *, lag_days=0):
        df = pd.DataFrame(rows)
        adj = np.full((len(df), len(wm.WIND_MODEL_ORDER)), 5.0, dtype=np.float64)
        base = np.full(len(df), 5.0, dtype=np.float64)
        policy = "causal_lag0" if lag_days == 0 else "causal_lag14"
        cfg = wm.TP08WindConfig(history_policy=policy, obs_latency_h=3)
        _, n_eff, _ = wm.compute_wind_ewma_features_tp08(df, adj, base, base, config=cfg)
        return n_eff

    q_init = INIT
    d1_init = INIT - 2 * DAY
    d2_init = INIT - 3 * DAY

    # P1-07: obs_wind_avail_utc = init + 1ns MUST block donor even when obs_available_time = valid
    neff_p107 = _wind_neff([
        _wind_row(STATION, d1_init, 24, 3.0, obs_wind_avail_utc=q_init + NS, obs_available_time=d1_init + DAY),
        _wind_row(STATION, q_init, 24, np.nan, obs_wind_avail_utc=q_init + DAY, obs_available_time=q_init + DAY),
    ])
    assert neff_p107[-1] == 0.0

    # B-03: explicit NaT obs_available_time / forecast_available_time and future fc_available_time fail closed
    for bad_kw in (
        {"obs_available_time": pd.NaT},
        {"forecast_available_time": pd.NaT},
        {"fc_available_time": q_init + NS},
    ):
        neff_b03 = _wind_neff([
            _wind_row(STATION, d1_init, 24, 3.0, **bad_kw),
            _wind_row(STATION, q_init, 24, np.nan),
        ])
        assert neff_b03[-1] == 0.0, f"B-03 failed for {bad_kw}"

    # B-04: Station B lag change produces 0.0 diff on Station A; late older donor never suppresses newer donor
    stn_b = "WMO_52866"
    neff_a1 = _wind_neff([
        _wind_row(STATION, d1_init, 24, 3.0, obs_wind_avail_utc=d1_init + DAY + 3 * HOUR),
        _wind_row(stn_b, d1_init, 24, 3.0, obs_wind_avail_utc=d1_init + DAY + 3 * HOUR),
        _wind_row(STATION, q_init, 24, np.nan, obs_wind_avail_utc=q_init + DAY),
    ])[-1]
    neff_a2 = _wind_neff([
        _wind_row(STATION, d1_init, 24, 3.0, obs_wind_avail_utc=d1_init + DAY + 3 * HOUR),
        _wind_row(stn_b, d1_init, 24, 3.0, obs_wind_avail_utc=d1_init + DAY + 4 * HOUR),
        _wind_row(STATION, q_init, 24, np.nan, obs_wind_avail_utc=q_init + DAY),
    ])[-1]
    assert neff_a1 == neff_a2 and neff_a1 > 0.9

    neff_order = _wind_neff([
        _wind_row(STATION, d2_init, 24, 9.0, obs_wind_avail_utc=q_init + NS),  # older valid, late arrival
        _wind_row(STATION, d1_init, 24, 2.0, obs_wind_avail_utc=q_init - HOUR),  # newer valid, on-time arrival
        _wind_row(STATION, q_init, 24, np.nan, obs_wind_avail_utc=q_init + DAY),
    ])[-1]
    assert neff_order > 0.9

    # B-10: Two distinct physical days sharing identical Ogimet batch obs_tmax_avail_utc == init -> n_eff == 2.0
    def _ext_row(init, valid_end, avail, obs, **extra):
        row = {
            "station_id": STATION, "forecast_init_time": init, "obs_valid_end_utc": valid_end,
            "obs_tmax_avail_utc": avail, "lead_h_end": 24, "obs_tmax_official": obs,
        }
        row.update(extra)
        return row

    def _dummy_ext_data(n_rows):
        return type("_D", (), {
            "physical": np.full((n_rows, len(tm.MODELS)), 10.0, dtype=np.float64),
            "prior": np.full(n_rows, 10.0, dtype=np.float64),
            "x": pd.DataFrame({"prior_base": np.full(n_rows, 10.0, dtype=np.float32)}),
        })()

    ext_df = pd.DataFrame([
        _ext_row(q_init - 3 * DAY, q_init - 2 * DAY, q_init, 10.0),
        _ext_row(q_init - 2 * DAY, q_init - 1 * DAY, q_init, 11.0),
        _ext_row(q_init, q_init + DAY, q_init + DAY, np.nan),
    ])
    cfg_ext = tm.TP08ExtremaConfig(variable="tmax", history_policy="causal_lag0")
    ext_hist = tm._history(ext_df, _dummy_ext_data(len(ext_df)), np.full(len(ext_df), 10.0), cfg_ext)
    assert ext_hist.n_eff[-1] == pytest.approx(2.0, abs=1e-6)

    # B-12: lag_days=14 with cutoff_utc = init - 1d rejects donor at init - 14d (limit = init - 15d)
    d14 = q_init - 14 * DAY
    neff_w_b12 = _wind_neff([
        _wind_row(STATION, d14 - DAY, 24, 3.0, obs_wind_avail_utc=d14, cutoff_utc=d14),
        _wind_row(STATION, q_init, 24, np.nan, obs_wind_avail_utc=q_init + DAY, cutoff_utc=q_init - DAY),
    ], lag_days=14)
    assert neff_w_b12[-1] == 0.0

    ext_b12 = pd.DataFrame([
        _ext_row(d14 - DAY, d14, d14, 10.0, cutoff_utc=d14),
        _ext_row(q_init, q_init + DAY, q_init + DAY, np.nan, cutoff_utc=q_init - DAY),
    ])
    cfg_ext14 = tm.TP08ExtremaConfig(variable="tmax", history_policy="causal_lag14")
    ext_hist14 = tm._history(ext_b12, _dummy_ext_data(2), np.full(2, 10.0), cfg_ext14)
    assert ext_hist14.n_eff[-1] == 0.0


def test_m19_12z_raw_comparator_extrema_match_tp08_36_60_84h(empty_seed, engine):
    from path_clite_v2 import live_verification as lv
    from path_clite_v2.schemas import DEFAULT_LEADS_V2

    init_12z = pd.Timestamp("2026-12-25T12:00:00Z").as_unit("ns")
    cut_12z = init_12z + FAST
    steps_6h = tuple(range(6, 90, 6))
    raw_12z = _raw(steps_6h, init=init_12z, models=(GFS, IFS, AIFS))
    raw_12z = raw_12z.assign(
        fc_extrema_window_hours=np.where(raw_12z.model_name.isin([GFS, IFS]), 6, pd.NA),
    )

    # Full 12Z paired extrema leads (24,36,48,60,72,84) match TP-0.8 at 36/60/84h
    shadow_df, _, _ = engine.generate_shadow_frame(
        raw_12z, None, cycle_utc=init_12z, cutoff_channel="fast", cutoff_mode=STRICT,
        issued_utc=cut_12z + pd.Timedelta(seconds=5),
        target_leads=DEFAULT_LEADS_V2,
        extrema_leads=(24, 36, 48, 60, 72, 84),
        tp08_extrema_leads=(24, 36, 48, 60, 72, 84),
    )
    t2m_leads = set(shadow_df.loc[shadow_df.target_var == "t2m_c", "forecast_lead_hours"])
    assert t2m_leads <= set(DEFAULT_LEADS_V2) and not ({36, 60, 84} & t2m_leads)
    for tag in ("raw_noaa_gfs", "raw_ecmwf_ifs_hres", TX, TN):
        tvar = "tmin_24h_c" if tag == TN else "tmax_24h_c"
        emitted = set(
            shadow_df.loc[(shadow_df.model_tag == tag) & (shadow_df.target_var == tvar), "forecast_lead_hours"]
        )
        assert {36, 60, 84} <= emitted, f"{tag} missing 12Z extrema leads: {emitted}"

    # Verify PAIRED_GENERATION_COMPARISONS produces non-empty 12Z extrema_12z_36_84h rows
    ext_tx = shadow_df.loc[(shadow_df.target_var == "tmax_24h_c") & (shadow_df.forecast_lead_hours.isin([36, 60, 84]))].copy()
    ext_tx["obs_tmax_24h_c"] = 10.0
    pack = lv._StratumArrayPack(ext_tx, "obs_tmax_24h_c", cohort_sets={"all_verified": set()})
    idx = np.flatnonzero(
        pack.tag_code == list(pack.uniq_tags).index(TX)
    )
    ref_idx = np.flatnonzero(pack.tag_code == list(pack.uniq_tags).index("raw_noaa_gfs"))
    pair_rows = lv._score_stratum_arrays(
        pack, np.concatenate([idx, ref_idx]),
        obs_col="obs_tmax_24h_c", cutoff_mode=STRICT, cutoff_channel="fast",
        target_var="tmax_24h_c", init_hour_label="12Z", cohort_name="all_verified",
        lead_bucket="extrema_12z_36_84h", benchmark_section=lv.BENCHMARK_SECTION_OFFICIAL,
        baseline_tag="raw_noaa_gfs", draws=10, seed=42,
    )
    assert any(r["model_tag"] == TX and r["baseline_tag"] == "raw_noaa_gfs" and r["n_rows"] == 3 for r in pair_rows)

    # Backward parity: default extrema_leads=(24, 48, 72, 120, 168) emits ONLY {24, 48, 72} raw extrema
    default_df, _, _ = engine.generate_shadow_frame(
        raw_12z, None, cycle_utc=init_12z, cutoff_channel="fast", cutoff_mode=STRICT,
        issued_utc=cut_12z + pd.Timedelta(seconds=5),
        target_leads=DEFAULT_LEADS_V2,
        extrema_leads=(24, 48, 72, 120, 168),
        tp08_extrema_leads=(24, 36, 48, 60, 72, 84),
    )
    raw_gfs_tx_leads = set(
        default_df.loc[(default_df.model_tag == "raw_noaa_gfs") & (default_df.target_var == "tmax_24h_c"), "forecast_lead_hours"]
    )
    assert raw_gfs_tx_leads == {24, 48, 72}


def test_m20_fail_closed_missing_locked_legacy_files_and_missing_registry(tmp_path):
    import shutil
    from path_clite_v2.adapters import LegacyComparatorBundle
    from path_clite_v2.artifact_store import FrozenArtifactStore
    from path_clite_v2.schemas import ModelIntegrityError

    # 1. Missing locked D100 / V04 files fail closed in LegacyComparatorBundle
    b_copy = tmp_path / "bundle_leg"
    shutil.copytree(ROOT / "bundle", b_copy)
    store = FrozenArtifactStore.from_bundle_dir(b_copy)
    (b_copy / "models" / "tp06_frozen" / "D100_4049.txt.gz").unlink()
    with pytest.raises(ModelIntegrityError):
        LegacyComparatorBundle(b_copy / "models" / "tp06_frozen", artifact_store=store, artifact_prefix="tp06_frozen")

    b_copy2 = tmp_path / "bundle_v04"
    shutil.copytree(ROOT / "bundle", b_copy2)
    store2 = FrozenArtifactStore.from_bundle_dir(b_copy2)
    (b_copy2 / "models" / "tp06_frozen" / "legacy_weights.npz").unlink()
    with pytest.raises(ModelIntegrityError):
        LegacyComparatorBundle(b_copy2 / "models" / "tp06_frozen", artifact_store=store2, artifact_prefix="tp06_frozen")

    partial_dir = tmp_path / "partial_tp06"
    partial_dir.mkdir()
    shutil.copy2(ROOT / "bundle" / "models" / "tp06_frozen" / "D100_4041.txt.gz", partial_dir / "D100_4041.txt.gz")
    with pytest.raises(ModelIntegrityError):
        LegacyComparatorBundle(partial_dir)

    # 2. Missing model_registry.json / artifact_lock.json fails closed when enable_tp08=True
    for drop_name in ("model_registry.json", "artifact_lock.json"):
        b_miss = tmp_path / f"miss_{drop_name}"
        shutil.copytree(ROOT / "bundle", b_miss)
        (b_miss / "registry" / drop_name).unlink()
        p_miss = resolve_paths(artifacts_dir=tmp_path / f"art_{drop_name}", bundle_dir=b_miss, seed_dir=b_miss / "seed")
        with pytest.raises(ModelIntegrityError):
            ShadowEngineV2(paths=p_miss, enable_tp08=True, enable_legacy_comparators=False, num_threads=1)
        legacy_only = ShadowEngineV2(paths=p_miss, enable_tp08=False, enable_legacy_comparators=False, num_threads=1)
        assert legacy_only.tp08_adapters is None


def test_m21_p2_empty_history_partial_supplement_t22_autolock_nonfinite_pair_and_aux_sp(empty_seed, suite, monkeypatch):
    from path_clite_v2.schemas import normalize_live_forecasts_v2_df

    # 1. M3-CHL2-P2-01: Empty history_seed_df through ShadowEngineV2 with enable_legacy_comparators=True
    eng_leg = ShadowEngineV2(
        paths=resolve_paths(bundle_dir=ROOT / "bundle"),
        seed_bundle=empty_seed, enable_legacy_comparators=True, num_threads=1,
    )
    sh, _, _ = eng_leg.generate_shadow_frame(
        _raw((24,)), None, cycle_utc=INIT, cutoff_channel="fast", cutoff_mode=STRICT,
        issued_utc=CUT + pd.Timedelta(seconds=5), target_leads=(24,), extrema_leads=(), tp08_extrema_leads=(),
    )
    assert not sh.empty and "adapt_lapse" in set(sh.model_tag)

    # 2. B-13: partial live_wide supplement retains all 3 leads with NaN supplements on uncovered leads
    raw3 = _raw((6, 12, 24))
    live_wide_partial = pd.DataFrame([{
        "station_id": STATION, "forecast_init_time": INIT, "forecast_lead_hours": 6,
        "d7_gfs_pblh_m": 450.0, "d7_gfs_avail_time_utc": INIT - HOUR,
    }])
    q_part, _ = build_tp08_t2m_query_frame(raw3, live_wide_partial, empty_seed, cutoff_utc=CUT)
    assert sorted(q_part["forecast_lead_hours"].tolist()) == [6, 12, 24]
    by_lead = q_part.set_index("forecast_lead_hours")["d7_gfs_pblh_m"]
    assert by_lead.loc[6] == pytest.approx(450.0)
    assert pd.isna(by_lead.loc[12]) and pd.isna(by_lead.loc[24])

    # 3. P2-04: direct compute_ewma_history auto-locks T22_* and TARGET*
    for sid in ("T22_01", "TARGET_99"):
        h_df = pd.DataFrame([
            {"station_id": sid, "forecast_init_time": INIT - 2 * DAY, "forecast_valid_time": INIT - DAY,
             "forecast_lead_hours": 24, "obs": 5.0, "GFS": 6.0},
            {"station_id": sid, "forecast_init_time": INIT, "forecast_valid_time": INIT + DAY,
             "forecast_lead_hours": 24, "obs": np.nan, "GFS": 6.0},
        ])
        ew = compute_ewma_history(h_df, ["GFS"], obs_col="obs", half_life_days=21.0, lag_days=0)
        assert ew["n_eff"][-1, 0] == 0.0

    # 4. B-14: 1 non-finite Tmax in 2-row extrema query records non_finite_pair in skipped_reasons and audit
    raw2 = _raw((6, 12, 18, 24, 30, 36, 42, 48))
    panel2, rep2 = build_tp08_extrema_panel(raw2, empty_seed, cutoff_utc=CUT)
    assert len(panel2) == 2
    orig_tx = suite.extrema_pair.tmax_model.predict_components

    def _nan_one_tx(p, **kw):
        res = orig_tx(p, **kw)
        res["y_hat"] = res["y_hat"].copy()
        res["y_hat"][0] = np.nan
        return res

    with monkeypatch.context() as mp:
        mp.setattr(suite.extrema_pair.tmax_model, "predict_components", _nan_one_tx)
        tx_b, tn_b, aud = suite.extrema_pair.predict_pair(panel2, **_issue(report=rep2))
    assert tx_b.skipped_reasons.get("non_finite_pair") == 1
    assert tn_b.skipped_reasons.get("non_finite_pair") == 1
    assert aud["non_finite_pair_dropped"] == 1 and aud["total_paired_outputs"] == 1

    # 5. P1-10(b): legacy-shaped row with t2m + fc_sp_hpa and NO aux_* columns cannot inherit row clock for aux
    sp_row = pd.DataFrame([{
        "station_id": STATION, "model_name": GFS,
        "forecast_init_time_utc": INIT, "forecast_valid_time_utc": INIT + 24 * HOUR,
        "forecast_lead_hours": 24, "upstream_last_modified_utc": CUT - HOUR,
        "wall_clock_first_seen_utc": CUT - pd.Timedelta(minutes=30),
        "missing_reason": "ok", "forecast_t2m_c": 2.0, "fc_sp_hpa": 650.0,
    }])
    norm = normalize_live_forecasts_v2_df(sp_row)
    assert pd.isna(norm.at[0, "aux_effective_avail_utc"])
    assert norm.at[0, "aux_availability_tier"] == "live_late_catchup"
    gated = apply_cutoff_gate(norm, INIT, "fast", STRICT)
    assert len(gated.admitted_df) == 1
    assert pd.isna(gated.admitted_df.at[0, "fc_sp_hpa"])


def test_b09_tp08_adapters_reject_domain_widening():
    from path_clite_v2.artifact_store import FrozenArtifactStore, ModelIntegrityError
    from path_clite_v2.registry import ShadowModelRegistry
    from path_clite_v2.tp08_adapters import (
        TP08ExtremaOfficialPairAdapter,
        TP08Wind10mShadowAdapter,
        load_tp08_adapters,
    )
    import json

    store = FrozenArtifactStore.from_bundle_dir(ROOT / "bundle")
    with pytest.raises(ModelIntegrityError, match="canonical frozen domain"):
        TP08T2mShadowAdapter(store, model_tag=CORE, init_hours=(0, 12), num_threads=1)
    with pytest.raises(ModelIntegrityError, match="canonical frozen domain"):
        TP08T2mShadowAdapter(store, model_tag=CORE, leads_hours=(6, 24), num_threads=1)
    with pytest.raises(ModelIntegrityError, match="canonical frozen domain"):
        TP08T2mShadowAdapter(store, model_tag=APP, leads_hours=(24,), num_threads=1)
    with pytest.raises(ModelIntegrityError, match="allow_18h=True"):
        TP08T2mShadowAdapter(store, model_tag=APP, leads_hours=(6, 18), allow_18h=False, num_threads=1)
    with pytest.raises(ModelIntegrityError, match="canonical frozen domain"):
        TP08ExtremaOfficialPairAdapter(store, leads_hours=(120,), num_threads=1)
    with pytest.raises(ModelIntegrityError, match="canonical frozen domain"):
        TP08Wind10mShadowAdapter(store, leads_hours=(6,), num_threads=1)

    # Mismatched tmax/tmin init_hours in registry rejected by load_tp08_adapters
    payload = json.loads((ROOT / "bundle" / "registry" / "model_registry.json").read_bytes())
    for item in payload["models"]:
        if item["model_tag"] == TX:
            item["init_hours"] = [0]
    reg = ShadowModelRegistry.from_payload(payload, artifact_store=store)
    with pytest.raises(ModelIntegrityError, match="identical init_hours and leads_hours"):
        load_tp08_adapters(reg, store, num_threads=1)


