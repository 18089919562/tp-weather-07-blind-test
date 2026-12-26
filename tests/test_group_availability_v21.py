"""Integration checks for v2.1 field provenance, cutoff redaction and sealing."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from path_clite_v2 import cli, deploy_repo
from path_clite_v2.cutoff import apply_cutoff_gate
from path_clite_v2.extrema import aggregate_24h_forecast_extrema
from path_clite_v2.schemas import (
    FORECAST_FIELD_GROUPS,
    LIVE_FORECASTS_V2_PK,
    LIVE_FORECASTS_V2_SCHEMA,
    dataframe_to_strict_arrow_table,
    normalize_live_forecasts_v2_df,
    upsert_live_forecasts_v2,
    validate_parquet_contract,
)
from path_clite_v2.shadow_engine_v2 import ShadowEngineV2

INIT = pd.Timestamp("2026-12-25T00:00:00Z").as_unit("ns")
CUT = INIT + pd.Timedelta(hours=5, minutes=45)
EARLY = CUT - pd.Timedelta(minutes=1)
LATE = CUT + pd.Timedelta(minutes=1)
STRICT = "prospective_strict"
RETRO = "retroactive_catchup_audit"


def _wave(seen=EARLY, model="noaa_gfs", lead=24, **values):
    return {
        "station_id": "WMO_55591",
        "model_name": model,
        "forecast_init_time_utc": INIT,
        "forecast_valid_time_utc": INIT + pd.Timedelta(hours=lead),
        "forecast_lead_hours": lead,
        "upstream_last_modified_utc": seen - pd.Timedelta(seconds=30),
        "wall_clock_first_seen_utc": seen,
        "collector_fetch_done_utc": seen,
        "missing_reason": "ok",
        "is_official_agency": True,
        **values,
    }


@pytest.mark.parametrize("group", FORECAST_FIELD_GROUPS)
def test_group_backfill_at_one_ns_late_redacted_and_restored(tmp_path: Path, group: str):
    cols = FORECAST_FIELD_GROUPS[group]
    other = {"fc_wind_ms": 3.0} if group == "t2m" else {"forecast_t2m_c": 1.0}
    new = {c: 6.0 if c != "extrema_method" else "native_6h" for c in cols}
    dest = tmp_path / "live.parquet"
    before, _ = upsert_live_forecasts_v2(pd.DataFrame([_wave(**other)]), dest)
    assert pd.isna(before[f"{group}_first_seen_utc"].iat[0])
    assert pd.isna(before[f"{group}_availability_tier"].iat[0])
    seen = CUT + pd.Timedelta(nanoseconds=1)
    upsert_live_forecasts_v2(pd.DataFrame([_wave(seen, **new)]), dest)
    validate_parquet_contract(dest, LIVE_FORECASTS_V2_SCHEMA, primary_key=LIVE_FORECASTS_V2_PK)
    merged = pd.read_parquet(dest)
    assert merged.wall_clock_first_seen_utc.iat[0] == EARLY
    assert merged[f"{group}_first_seen_utc"].iat[0] == seen
    assert merged[f"{group}_effective_avail_utc"].iat[0] == seen
    gate = apply_cutoff_gate(merged, INIT, "fast", STRICT)
    for frame in (gate.admitted_df, gate.audit_df):
        assert len(frame) == 1
        assert frame[list(cols)].isna().all().all()
        assert frame[list(other)].notna().all().all()
    # LM is 30 seconds before receipt. A retrospective audit is allowed to see it.
    for channel, mode in (("fast", RETRO), ("full", STRICT)):
        frame = apply_cutoff_gate(merged, INIT, channel, mode).admitted_df
        assert len(frame) == 1 and frame[list(cols)].notna().all().all()
    merged[f"{group}_upstream_lm_utc"] = seen
    assert apply_cutoff_gate(merged, INIT, "fast", RETRO).admitted_df[list(cols)].isna().all().all()


def test_multiple_donors_cannot_mix_wind_components_or_provenance(tmp_path: Path):
    records = [
        _wave(forecast_t2m_c=2.0),
        _wave(CUT, fc_v10_ms=2.0, upstream_last_modified_utc=LATE),
        _wave(LATE, fc_u10_ms=1.0, fc_wind_ms=3.0, upstream_last_modified_utc=EARLY,
              model_grid_elevation_m=3600.0),
    ]
    merged, _ = upsert_live_forecasts_v2(pd.DataFrame(records), tmp_path / "forecasts.parquet")
    assert merged.wind_first_seen_utc.iat[0] == CUT
    assert merged.wind_upstream_lm_utc.iat[0] == merged.wind_effective_avail_utc.iat[0] == LATE
    assert merged.wind_availability_tier.iat[0] == "live_wallclock_verified"
    assert merged.fc_v10_ms.iat[0] == 2.0
    assert merged[["fc_u10_ms", "fc_wind_ms", "fc_wind_raw_ms"]].isna().all().all()
    assert merged.model_grid_elevation_m.iat[0] == 3600.0


def test_fail_closed_when_last_measure_masked(tmp_path: Path):
    row = _wave(fc_u10_ms=1.0, wind_first_seen_utc=CUT, wind_upstream_lm_utc=LATE)
    merged, _ = upsert_live_forecasts_v2(pd.DataFrame([row]), tmp_path / "forecasts.parquet")
    for mode in (STRICT, RETRO):
        gate = apply_cutoff_gate(merged, INIT, "fast", mode)
        assert gate.admitted_df.empty
        assert gate.audit_df.missing_reason.tolist() == ["cutoff_exceeded"]
        assert gate.audit_df[list(FORECAST_FIELD_GROUPS["wind"])].isna().all().all()


@pytest.mark.parametrize("tier", ("live_late_catchup", "live_unavailable"))
def test_group_downgrade_survives_normalization_and_parquet(tmp_path: Path, tier: str):
    dest = tmp_path / "forecasts.parquet"
    upsert_live_forecasts_v2(pd.DataFrame([_wave(forecast_t2m_c=2.0)]), dest)
    donor = _wave(CUT, fc_u10_ms=1.0, fc_v10_ms=2.0, wind_availability_tier=tier)
    upsert_live_forecasts_v2(pd.DataFrame([donor]), dest)
    data = normalize_live_forecasts_v2_df(pd.read_parquet(dest))
    assert data.wind_availability_tier.iat[0] == tier
    assert data.availability_tier.iat[0] == "live_wallclock_verified"
    passed = apply_cutoff_gate(data, INIT, "fast", STRICT).admitted_df
    assert passed.forecast_t2m_c.tolist() == [2.0]
    assert passed.fc_u10_ms.isna().all() and passed.fc_v10_ms.isna().all()
    data["availability_tier"] = tier
    assert normalize_live_forecasts_v2_df(data).availability_tier.iat[0] == tier
    assert apply_cutoff_gate(data, INIT, "fast", STRICT).admitted_df.empty


def test_late_pressure_cannot_displace_fast_aux_or_change_tp07_predictions(tmp_path: Path):
    dest = tmp_path / "live.parquet"
    first = _wave(forecast_t2m_c=2., fc_rh_pct=50., fc_cloud_pct=20., fc_sp_hpa=np.nan)
    before, _ = upsert_live_forecasts_v2(pd.DataFrame([first]), dest)
    donor = _wave(LATE, forecast_t2m_c=9., fc_sp_hpa=650.)
    upsert_live_forecasts_v2(pd.DataFrame([donor]), dest)
    after = pd.read_parquet(dest)
    assert after.fc_sp_hpa.isna().all() and after.aux_first_seen_utc.iat[0] == EARLY
    assert after.aux_effective_avail_utc.iat[0] == EARLY
    engine = ShadowEngineV2(num_threads=2)

    def predict(data):
        shadow, _, _ = engine.generate_shadow_frame(
            data, None, cycle_utc=INIT, cutoff_channel="fast", cutoff_mode=STRICT,
            issued_utc=CUT + pd.Timedelta("1s"), target_leads=[24], extrema_leads=[],
        )
        tags = ["tp07_round1", "tp07_ext_t2m"]
        temps = shadow.loc[shadow.target_var.eq("t2m_c")].set_index("model_tag").loc[tags]
        assert temps.max_input_effective_avail_utc.eq(EARLY).all()
        assert np.isfinite(temps.pred_value).all()
        return temps.pred_value

    assert (predict(after) - predict(before)).abs().tolist() == [0., 0.]


def test_windowless_extrema_cannot_borrow_a_later_window(tmp_path: Path):
    dest = tmp_path / "live.parquet"
    rows = [_wave(lead=h, fc_tmax_c=5., fc_tmin_c=-2., fc_extrema_window_hours=6 if h < 24 else np.nan)
            for h in (6, 12, 18, 24)]
    upsert_live_forecasts_v2(pd.DataFrame(rows), dest)
    donor = _wave(LATE, fc_tmax_c=10., fc_tmin_c=-8., fc_extrema_window_hours=6)
    merged, _ = upsert_live_forecasts_v2(pd.DataFrame([donor]), dest)
    end = merged.loc[merged.forecast_lead_hours.eq(24)].iloc[0]
    assert pd.isna(end.fc_extrema_window_hours) and end.extrema_first_seen_utc == EARLY
    assert end.fc_tmax_c == 5. and end.fc_tmin_c == -2.
    assert aggregate_24h_forecast_extrema(merged, target_leads=[24]).empty


@pytest.mark.parametrize("invalid", [6.01, 5.99, True, np.bool_(False)])
def test_extrema_window_exact_integer_through_normalization_aggregation_and_arrow(invalid):
    raw = pd.DataFrame([_wave(lead=h, fc_tmax_c=5., fc_tmin_c=-2., fc_extrema_window_hours=invalid)
                        for h in (6, 12, 18, 24)])
    data = normalize_live_forecasts_v2_df(raw)
    assert data.fc_extrema_window_hours.isna().all()
    for frame in (raw, data):
        assert aggregate_24h_forecast_extrema(frame, target_leads=[24]).empty
    with pytest.raises(ValueError, match="fc_extrema_window_hours"):
        dataframe_to_strict_arrow_table(data.assign(fc_extrema_window_hours=invalid), LIVE_FORECASTS_V2_SCHEMA)
    valid = data.assign(fc_extrema_window_hours=6.0)
    assert aggregate_24h_forecast_extrema(valid, target_leads=[24]).extrema_method.tolist() == ["native_6h_agg_24h"]


@pytest.mark.parametrize("model,stride", [("ecmwf_ifs_hres", 3), ("noaa_gfs", 6), ("dwd_mosmix_l", 12), ("noaa_gfs", 24)])
def test_extrema_only_stations_require_full_windows(model: str, stride: int):
    values = {"fc_tmax_c": 8, "fc_tmin_c": 1} if stride < 24 else {"fc_tmax_24h_c": 8, "fc_tmin_24h_c": 1}
    records = [_wave(model=model, lead=h, fc_extrema_window_hours=stride, **values) for h in range(stride, 25, stride)]
    data = normalize_live_forecasts_v2_df(pd.DataFrame(records))
    result = aggregate_24h_forecast_extrema(data, target_leads=[24])
    assert len(result) == 1 and result.fc_tmax_24h_c.iat[0] == 8
    data.loc[0, "fc_extrema_window_hours"] = stride // 2
    assert aggregate_24h_forecast_extrema(data, target_leads=[24]).empty


def test_shadow_arrivals_follow_actual_temperature_wind_aux_and_extrema_inputs():
    def stamp(group, seen):
        return {f"{group}_first_seen_utc": seen, f"{group}_upstream_lm_utc": seen - pd.Timedelta(seconds=1)}

    rows = []
    for model in ("noaa_gfs", "ecmwf_aifs_single", "ecmwf_ifs_hres"):
        for lead in (6, 12, 18, 24):
            row = _wave(model=model, lead=lead, forecast_t2m_c=2.0, fc_wind_ms=4.0)
            # This mixed v2.1 frame declares group timestamps on every row.
            row.update(stamp("t2m", EARLY))
            row.update(stamp("wind", EARLY))
            if model == "noaa_gfs":
                row.update(fc_rh_pct=55.0, fc_cloud_pct=40.0, fc_tmax_c=8, fc_tmin_c=-2, fc_extrema_window_hours=6)
                row.update(stamp("extrema", CUT if lead == 12 else EARLY))
                row.update(stamp("wind", CUT - pd.Timedelta(seconds=10)))
                row.update(stamp("aux", CUT - pd.Timedelta(seconds=5)))
            if model == "ecmwf_aifs_single" and lead == 6:
                row.update(stamp("t2m", CUT - pd.Timedelta(seconds=15)))
            rows.append(row)
    data = normalize_live_forecasts_v2_df(pd.DataFrame(rows))
    engine = ShadowEngineV2()
    result, _, _ = engine.generate_shadow_frame(
        data, None, cycle_utc=INIT, cutoff_channel="fast", cutoff_mode=STRICT,
        issued_utc=CUT + pd.Timedelta(minutes=2), target_leads=[24], extrema_leads=[24],
    )
    table = result.set_index(["model_tag", "target_var"])
    for model, var, expected in (
        ("raw_noaa_gfs", "t2m_c", EARLY),
        ("raw_noaa_gfs", "wind10m_ms", CUT - pd.Timedelta(seconds=10)),
        ("eqw_big3_wind", "wind10m_ms", CUT - pd.Timedelta(seconds=10)),
        ("raw_noaa_gfs", "tmax_24h_c", CUT),
        ("raw_noaa_gfs", "tmin_24h_c", CUT),
        ("raw_ecmwf_aifs_single", "tmax_24h_c", CUT - pd.Timedelta(seconds=15)),
        ("tp07_round1", "t2m_c", CUT - pd.Timedelta(seconds=5)),
        ("tp07_ext_t2m", "t2m_c", CUT - pd.Timedelta(seconds=5)),
        ("fair_cal_eqw_big3", "t2m_c", CUT - pd.Timedelta(seconds=5)),
        ("adapt_lapse", "t2m_c", EARLY),
        ("fixed_cal", "t2m_c", EARLY),
    ):
        r = table.loc[(model, var)]
        assert r.max_input_effective_avail_utc == r.effective_avail_utc == expected
        assert r.effective_avail_utc == max(r.upstream_last_modified_utc, r.wall_clock_first_seen_utc)
        assert r.availability_tier == "live_wallclock_verified"


def test_dispatch_polls_only_recent_matching_runs():
    stale = {"id": 1, "created_at": (CUT - pd.Timedelta(seconds=61)).isoformat()}
    boundary = {"id": 2, "created_at": (CUT - pd.Timedelta(seconds=60)).isoformat()}
    foreign = dict(boundary, id=3, workflow_id=99)
    assert deploy_repo._find_dispatch_run([stale, foreign, boundary], CUT, 5, None) == boundary
    assert deploy_repo._find_dispatch_run([stale, {"id": 4}], CUT, 5, None) is None
    assert deploy_repo._find_dispatch_run([boundary], CUT, 5, 1) is None


def test_cli_nonempty_missing_and_empty_chain(tmp_path: Path):
    ledger = tmp_path / "ledger_chain.jsonl"
    for _ in range(2):
        args = ["verify-ledger", "--ledger-path", str(ledger)]
        assert cli.main(args) == 0
        assert cli.main([*args, "--require-nonempty"]) != 0
        ledger.touch()


@pytest.mark.parametrize("key", ["wind_first_seen_utc", "wind_upstream_lm_utc"])
@pytest.mark.parametrize("other_present", [True, False])
def test_explicit_nat_is_not_legacy_absence(key, other_present):
    from path_clite_v2.schemas import recompute_effective_avail_and_tier

    other = "wind_first_seen_utc" if key.endswith("lm_utc") else "wind_upstream_lm_utc"
    row = _wave(forecast_t2m_c=2.0, fc_wind_ms=9.75, **{key: pd.NaT})
    if other_present:
        row[other] = EARLY
    for normalize in (recompute_effective_avail_and_tier, normalize_live_forecasts_v2_df):
        data = normalize(pd.DataFrame([row]))
        assert pd.isna(data[key].iat[0]) and pd.notna(data[other].iat[0])
        assert pd.isna(data.wind_effective_avail_utc.iat[0])
        assert data.wind_availability_tier.iat[0] == "live_late_catchup"
        for mode in (STRICT, RETRO):
            gated = apply_cutoff_gate(data, INIT, "fast", mode).admitted_df
            assert gated.forecast_t2m_c.tolist() == [2.0]
            if mode == RETRO and key == "wind_first_seen_utc":
                assert gated.fc_wind_ms.tolist() == [9.75]
            else:
                assert gated.fc_wind_ms.isna().all()
    # Presence is a property of the input schema, even for mixed row dictionaries.
    mixed = normalize_live_forecasts_v2_df(pd.DataFrame([_wave(fc_wind_ms=9.75), {**row, key: EARLY}]))
    assert pd.isna(mixed[key].iat[0]) and mixed[key].iat[1] == EARLY


@pytest.mark.parametrize("missing", [False, True])
def test_upsert_wind_arrival_follows_donor_even_when_unknown(tmp_path, missing):
    dest = tmp_path / "live.parquet"
    old, _ = upsert_live_forecasts_v2(pd.DataFrame([_wave(forecast_t2m_c=2.0)]), dest)
    assert old.wind_first_seen_utc.isna().all()
    donor = _wave(LATE, fc_wind_ms=9.75, wind_first_seen_utc=pd.NaT if missing else LATE, wind_upstream_lm_utc=CUT)
    upsert_live_forecasts_v2(pd.DataFrame([donor]), dest)
    data = pd.read_parquet(dest)
    assert data.fc_wind_ms.tolist() == [9.75] and data.wall_clock_first_seen_utc.iat[0] == EARLY
    if missing:
        assert pd.isna(data.wind_first_seen_utc.iat[0]) and pd.isna(data.wind_effective_avail_utc.iat[0])
    else:
        assert data.wind_first_seen_utc.iat[0] == data.wind_effective_avail_utc.iat[0] == LATE
    assert apply_cutoff_gate(data, INIT, "fast", STRICT).admitted_df.fc_wind_ms.isna().all()
    assert apply_cutoff_gate(data, INIT, "full", STRICT).admitted_df.fc_wind_ms.isna().all() == missing


@pytest.mark.parametrize("model,stride", [("ecmwf_ifs_hres", 3), ("noaa_gfs", 6), ("dwd_mosmix_l", 12), ("noaa_gfs", 24)])
@pytest.mark.parametrize("window", [np.nan, np.inf, 6.01])
def test_missing_or_invalid_native_window_cannot_certify_24h(model, stride, window):
    fields = {"fc_tmax_c": 9, "fc_tmin_c": -2} if stride < 24 else {"fc_tmax_24h_c": 9, "fc_tmin_24h_c": -2}
    rows = [_wave(model=model, lead=h, forecast_t2m_c=np.nan, fc_extrema_window_hours=window, **fields)
            for h in range(stride, 25, stride)]
    data = normalize_live_forecasts_v2_df(pd.DataFrame(rows))
    assert aggregate_24h_forecast_extrema(data, target_leads=[24]).empty
    if stride == 6:
        data["forecast_t2m_c"] = [3., 1., 5., 4.]
        result = aggregate_24h_forecast_extrema(data, target_leads=[24])
        assert result.extrema_method.tolist() == ["discrete_6h_t2m_maxmin"]
        assert result.fc_tmax_24h_c.tolist() == [5.] and result.fc_tmin_24h_c.tolist() == [1.]
        data.loc[1:, "fc_extrema_window_hours"] = 6
        assert aggregate_24h_forecast_extrema(data, target_leads=[24]).extrema_method.tolist() == ["discrete_6h_t2m_maxmin"]

