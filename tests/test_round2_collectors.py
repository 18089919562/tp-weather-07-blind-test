"""Adversarial payload timing tests using offline HTTP and decoder fixtures."""

import json

import numpy as np
import pandas as pd
import pytest

from path_clite_v2 import collectors_v2 as v2, extrema
from path_clite_v2.cutoff import apply_cutoff_gate
from path_clite_v2.schemas import FORECAST_FIELD_GROUPS, normalize_live_forecasts_v2_df
from path_clite_v2.shadow_engine_v2 import ShadowEngineV2
from tp07_eval.official_pp import collectors as pp
from tp07_eval.official_pp.http_utils import HttpResponseRecord

INIT = pd.Timestamp("2026-12-25T00:00Z").as_unit("ns")
CUT = INIT + pd.Timedelta("5h45m")
EARLY = CUT - pd.Timedelta("1min")
LATE = CUT + pd.Timedelta("1min")
STRICT = "prospective_strict"
STATIONS = pd.DataFrame([{
    "station_id": "WMO_55591", "wmo_id": "55591", "latitude": 29.67,
    "longitude": 91.13, "station_elev_m": 3650.0,
}])
STAMPS = {f"{g}_{suffix}" for g in FORECAST_FIELD_GROUPS for suffix in ("first_seen_utc", "upstream_lm_utc")}


def _response(url, seen, body=b"GRIB" + bytes(96), *, missing_lm=False, status=206, lm=None):
    headers = {} if missing_lm else {"Last-Modified": (seen if lm is None else lm).isoformat()}
    return HttpResponseRecord(status, body, headers, url, seen, "ok")


def test_unified_projection_keeps_optional_group_evidence():
    legacy = pp.normalize_unified_forecast_df([{"forecast_t2m_c": 1.0}])
    assert tuple(legacy.columns) == pp.UNIFIED_FORECAST_COLUMNS
    optional = {
        f"{g}_{suffix}": (EARLY.isoformat() if suffix.endswith("_utc") else 17)
        for g in FORECAST_FIELD_GROUPS
        for suffix in ("upstream_lm_utc", "first_seen_utc", "effective_avail_utc", "availability_tier")
    }
    for records in ([optional, {}], pd.DataFrame([optional, {}])):
        out = pp.normalize_unified_forecast_df(records)
        assert set(out.columns) == set(pp.UNIFIED_FORECAST_COLUMNS) | set(optional)
        for key in optional:
            if key.endswith("_utc"):
                assert str(out[key].dtype) == "datetime64[ns, UTC]"
                assert out[key].iat[0] == EARLY and pd.isna(out[key].iat[1])
            else:
                assert float(out[key].iat[0]) == 17 and isinstance(out[key].iat[0], str)
                assert out[key].iat[1] is None
        assert list(pp.normalize_unified_forecast_df(out.iloc[:0])) == list(out)
    partial = pp.normalize_unified_forecast_df([{"wind_first_seen_utc": pd.NaT}])
    assert list(partial) == [*pp.UNIFIED_FORECAST_COLUMNS, "wind_first_seen_utc"]


def _mock_noaa(monkeypatch, module, *, missing_lm=(), failed=(), index_time=EARLY, times=None, lms=None):
    levels = {
        "TMP": "2 m above ground", "UGRD": "10 m above ground", "VGRD": "10 m above ground",
        "DPT": "2 m above ground", "RH": "2 m above ground", "TCDC": "entire atmosphere",
        "PRES": "surface", "TMAX": "2 m above ground", "TMIN": "2 m above ground",
    }
    forecast = {"TMAX": "18-24 hour max fcst", "TMIN": "18-24 hour min fcst"}
    values = [275.15, 3.0, 4.0, 273.15, 65.0, 45.0, 65000.0, 279.15, 270.15]
    index = "".join(
        f"{i+1}:{i*100}:d=2026122500:{var}:{level}:{forecast.get(var, '24 hour fcst')}:\n"
        for i, (var, level) in enumerate(levels.items())
    ).encode()

    def request(session, method, url, **kwargs):
        if url.endswith(".idx"):
            return _response(url, index_time, index, status=200)
        i = int(kwargs["headers"]["Range"].split("=")[1].split("-")[0]) // 100
        var = list(levels)[i]
        seen = (times or {}).get(var, EARLY if var == "TMP" else LATE)
        body = b"GRIB" + bytes([i]) + bytes(95)
        return _response(url, seen, body, missing_lm=var in missing_lm, lm=(lms or {}).get(var))

    def decode(body, *args):
        if list(levels)[body[4]] in failed:
            raise ValueError("undecodable")
        return np.array([values[body[4]]]), {"units": "%"}

    monkeypatch.setattr(module, "request_with_retry", request)
    monkeypatch.setattr(module, "decode_regular_ll_grib2_message", decode)
    monkeypatch.setattr(module, "split_grib2_messages", lambda b: [b])
    monkeypatch.setattr(module, "validate_single_grib2_message", lambda b: b)


def _raw(*models):
    return pp.fetch_raw_nwp_comparators(STATIONS, INIT, [24], models=models, max_workers=1, session=object())


def test_noaa_payloads_straddling_fast_are_redacted_before_any_shadow_prediction(monkeypatch):
    _mock_noaa(monkeypatch, pp)
    raw = _raw("noaa_gfs", "noaa_gefs_avg")
    assert STAMPS <= set(raw)
    assert raw.t2m_first_seen_utc.eq(EARLY).all() and raw.wall_clock_first_seen_utc.eq(EARLY).all()
    assert raw.t2m_upstream_lm_utc.eq(EARLY).all() and raw.upstream_last_modified_utc.eq(EARLY).all()
    assert raw.extrema_first_seen_utc.isna().all()
    for group in ("wind", "aux"):
        assert raw[f"{group}_first_seen_utc"].eq(LATE).all()
        assert raw[f"{group}_upstream_lm_utc"].eq(LATE).all()
    data = normalize_live_forecasts_v2_df(raw)
    cols = ["fc_wind_ms", "fc_wind_raw_ms", "fc_u10_ms", "fc_v10_ms",
            "fc_dpt_c", "fc_rh_pct", "fc_cloud_pct", "fc_sp_hpa"]
    fast = apply_cutoff_gate(data, INIT, "fast", STRICT).admitted_df
    assert fast.forecast_t2m_c.tolist() == pytest.approx([2.0, 2.0])
    assert fast[cols].isna().all().all()
    full = apply_cutoff_gate(data, INIT, "full", STRICT).admitted_df.set_index("model_name")
    assert full.loc["noaa_gfs", cols].tolist() == pytest.approx([5, 5, 3, 4, 0, 65, 45, 650])
    assert full.loc["noaa_gefs_avg", "fc_wind_ms"] == 5

    engine = ShadowEngineV2(num_threads=2)
    tags = {"tp07_round1", "tp07_ext_t2m", "fair_cal_gfs", "raw_noaa_gfs"}

    def predictions(frame):
        shadow, _, _ = engine.generate_shadow_frame(
            frame, None, cycle_utc=INIT, cutoff_channel="fast", cutoff_mode=STRICT,
            issued_utc=CUT + pd.Timedelta(seconds=1), target_leads=[24], extrema_leads=[],
        )
        assert not (shadow.model_tag.eq("raw_noaa_gfs") & shadow.target_var.eq("wind10m_ms")).any()
        temps = shadow.loc[shadow.model_tag.isin(tags) & shadow.target_var.eq("t2m_c")]
        assert set(temps.model_tag) == tags and len(temps) == 4
        assert temps.max_input_effective_avail_utc.eq(EARLY).all()
        return temps.set_index("model_tag").pred_value.sort_index()

    gfs = data.loc[data.model_name.eq("noaa_gfs")].copy()
    baseline = predictions(gfs)
    gfs[cols] += 9999
    assert (predictions(gfs) - baseline).abs().max() == 0.0


@pytest.mark.parametrize("module", [pp, v2])
def test_noaa_incomplete_wind_and_missing_lm_cannot_borrow_index_or_sibling(monkeypatch, module):
    _mock_noaa(monkeypatch, module, missing_lm={"TMP", "PRES"}, failed={"VGRD"}, index_time=INIT)
    df = _raw("noaa_gfs") if module is pp else v2.fetch_noaa_aigfs(STATIONS, INIT, [24], session=object())
    row = df.iloc[0]
    assert row.wall_clock_first_seen_utc == row.t2m_first_seen_utc == EARLY
    assert pd.isna(row.t2m_upstream_lm_utc) and pd.isna(row.upstream_last_modified_utc)
    assert pd.isna(row.wind_first_seen_utc) and pd.isna(row.wind_upstream_lm_utc)
    assert row.aux_first_seen_utc == LATE and pd.isna(row.aux_upstream_lm_utc)
    assert apply_cutoff_gate(df, INIT, "full", STRICT).admitted_df.empty


@pytest.mark.parametrize("missing", [None, "gespr", "ge50pt"])
def test_naefs_geavg_waits_for_each_contributing_stat(monkeypatch, missing):
    seen = {"geavg": EARLY, "ge10pt": CUT, "ge50pt": CUT, "gespr": LATE, "ge90pt": LATE + pd.Timedelta("1min")}

    def request(session, method, url, **kwargs):
        stat = next(stat for stat in seen if f"naefs_{stat}." in url)
        return _response(url, seen[stat], missing_lm=stat == missing)

    def decode(body, *, stat, **kwargs):
        vals = {"2t": np.array([2.5])}
        if stat in ("geavg", "gespr"):
            vals["10si"] = np.array([3.5])
        if stat == "geavg":
            vals.update(tmax=np.array([5.0]), sp_hpa=np.array([630.0]))
        return vals

    monkeypatch.setattr(pp, "request_with_retry", request)
    monkeypatch.setattr(pp, "decode_naefs_grib2_bytes", decode)
    rows = pp.fetch_naefs_bc(STATIONS, INIT, [24], stats=list(seen), session=object())
    assert STAMPS <= set(rows)
    rows = normalize_live_forecasts_v2_df(rows).set_index("model_name")
    avg = rows.loc["naefs_bc_geavg"]
    spr = rows.loc["naefs_bc_gespr"]
    # Point quantiles ge10pt/ge50pt/ge90pt merge into geavg; optional diagnostic gespr stays strictly isolated (B-03-R5-4).
    assert avg.wall_clock_first_seen_utc == avg.t2m_first_seen_utc == seen["ge90pt"]
    assert avg.wind_first_seen_utc == EARLY and pd.isna(avg.fc_wind_err_est_ms) and pd.isna(avg.fc_t2m_spread_c)
    assert spr.wind_first_seen_utc == LATE and spr.fc_wind_err_est_ms == 3.5 and spr.fc_t2m_spread_c == 2.5
    assert avg.extrema_first_seen_utc == avg.aux_first_seen_utc == EARLY
    assert avg.extrema_upstream_lm_utc == avg.aux_upstream_lm_utc == EARLY
    assert avg[["forecast_t2m_c", "fc_t2m_p10_c", "fc_t2m_p50_c", "fc_t2m_p90_c"]].notna().all()
    if missing == "ge50pt":
        assert pd.isna(avg.t2m_upstream_lm_utc) and pd.isna(avg.upstream_last_modified_utc)
    else:
        assert avg.t2m_upstream_lm_utc == avg.upstream_last_modified_utc == seen["ge90pt"]
    assert avg.wind_upstream_lm_utc == EARLY
    if missing == "gespr":
        assert pd.isna(spr.wind_upstream_lm_utc) and pd.isna(spr.t2m_upstream_lm_utc)
    else:
        assert spr.wind_upstream_lm_utc == LATE and spr.t2m_upstream_lm_utc == LATE
    for stat in set(seen) - {"geavg"}:
        assert rows.loc[f"naefs_bc_{stat}", "t2m_first_seen_utc"] == seen[stat]
    assert "naefs_bc_geavg" not in set(apply_cutoff_gate(rows.reset_index(), INIT, "fast", STRICT).admitted_df.model_name)


def _mock_ecmwf(monkeypatch, missing=(), failed=()):
    params = ["2t", "10u", "10v", "2d", "sp", "mx2t3", "mn2t3", "mx2t6", "mn2t6"]
    entries = [
        {"param": name, "_offset": i * 100000, "_length": 100, "levtype": "sfc", "type": "pf", "number": 1}
        for i, name in enumerate(params)
    ]
    index = "\n".join(map(json.dumps, entries)).encode()

    def request(session, method, url, **kwargs):
        if url.endswith(".index"):
            return _response(url, INIT, index, status=200)
        i = int(kwargs["headers"]["Range"].split("=")[1].split("-")[0]) // 100000
        param = params[i]
        seen = EARLY if param in {"2t", "10u", "2d", "mx2t3", "mx2t6"} else LATE
        if param == "2t" and url.endswith("-pf.grib2"):
            seen = CUT
        body = b"bad" if param in failed else b"GRIB" + bytes(96)
        return _response(url, seen, body, missing_lm=param in missing)

    monkeypatch.setattr(pp, "_ECMWF_STICKY_MIRROR_IDX", 0)
    monkeypatch.setattr(pp, "request_with_retry", request)
    monkeypatch.setattr(pp, "decode_regular_ll_grib2_message", lambda *args: (np.array([275.0]), {}))
    return entries


@pytest.mark.parametrize("fail", [False, True])
def test_ecmwf_chunk_receipts_and_latest_completion_even_on_failure(monkeypatch, fail):
    entries = _mock_ecmwf(monkeypatch, missing={"10u"}, failed={"10u"} if fail else set())[:3]
    pairs, lm, seen, reason, _ = pp._fetch_ecmwf_entries_parallel(
        object(), rel_base="fixture", primary_mirror_idx=0, selected_entries=entries,
        slats=np.array([29.67]), slons=np.array([91.13]), max_workers=2,
    )
    assert seen == LATE and pd.isna(lm)
    assert all("_chunk_seen_utc" not in entry for entry in entries)
    if fail:
        assert reason == "decode_error" and not pairs
    else:
        assert reason == "ok" and [e["_chunk_seen_utc"] for e, _ in pairs] == [EARLY, EARLY, LATE]
        assert pd.isna(pairs[1][0]["_chunk_lm_utc"])


@pytest.mark.parametrize("missing", [False, True])
def test_ecmwf_raw_ifs_and_aifs_ensemble_only_use_decoded_chunks(monkeypatch, missing):
    _mock_ecmwf(monkeypatch, missing={"10u", "2d", "mx2t3"} if missing else set())
    raw = _raw("ecmwf_ifs_hres", "ecmwf_aifs_single")
    ifs = pp.fetch_ecmwf_ifs_0p1(STATIONS, INIT, [24], include_ens_wind=True, fetch_orography=False, session=object())
    aifs = pp.fetch_ecmwf_aifs_ens(STATIONS, INIT, [24], fetch_orography=False, session=object())
    for frame in (raw, ifs, aifs):
        assert len(frame) == 2 and STAMPS <= set(frame)
        assert frame.fc_wind_ms.notna().all()
        for row in frame.itertuples():
            expected = CUT if row.model_name == "ecmwf_aifs_ens_mean" else EARLY
            assert row.t2m_first_seen_utc == row.wall_clock_first_seen_utc == expected
            assert row.t2m_upstream_lm_utc == row.upstream_last_modified_utc == expected
            assert row.wind_first_seen_utc == LATE
            assert pd.isna(row.wind_upstream_lm_utc) if missing else row.wind_upstream_lm_utc == LATE
        data = normalize_live_forecasts_v2_df(frame)
        fast = apply_cutoff_gate(data, INIT, "fast", STRICT).admitted_df
        assert len(fast) == 2 and fast.fc_wind_ms.isna().all()
        full = apply_cutoff_gate(data, INIT, "full", STRICT).admitted_df
        assert full.fc_wind_ms.isna().eq(missing).all()
    assert raw.aux_first_seen_utc.eq(LATE).all()
    assert raw.aux_upstream_lm_utc.isna().eq(missing).all()
    hres = ifs.set_index("model_name").loc["ecmwf_ifs_0p1_hres"]
    assert hres.extrema_first_seen_utc == LATE and pd.isna(hres.extrema_upstream_lm_utc) == missing


@pytest.mark.parametrize("provider,step,stride", [("gfs", 24, 6), ("ifs", 24, 3), ("ifs", 168, 6)])
@pytest.mark.parametrize("missing", [False, True])
def test_native_block_waits_for_last_decoded_extremum(monkeypatch, provider, step, stride, missing):
    if provider == "gfs":
        _mock_noaa(monkeypatch, extrema, index_time=INIT, times={"TMAX": EARLY}, missing_lm={"TMAX"} if missing else ())
        data = extrema.fetch_gfs_extrema_blocks(STATIONS, INIT, [step], session=object())
    else:
        _mock_ecmwf(monkeypatch, missing={f"mx2t{stride}"} if missing else ())
        data = extrema.fetch_ifs_extrema_steps(STATIONS, INIT, [step], session=object())
    assert len(data) == 1 and STAMPS <= set(data)
    row = data.iloc[0]
    assert row.fc_extrema_window_hours == stride
    assert row.t2m_first_seen_utc == row.t2m_upstream_lm_utc == EARLY
    assert row.wall_clock_first_seen_utc == row.upstream_last_modified_utc == EARLY
    assert row.extrema_first_seen_utc == LATE
    assert pd.isna(row.aux_first_seen_utc) and pd.isna(row.wind_first_seen_utc)
    if missing:
        assert pd.isna(row.extrema_upstream_lm_utc)
    else:
        assert row.extrema_upstream_lm_utc == LATE
    data = normalize_live_forecasts_v2_df(data)
    for channel in ("fast", "full"):
        admitted = apply_cutoff_gate(data, INIT, channel, STRICT).admitted_df
        assert len(admitted) == 1 and admitted.forecast_t2m_c.notna().all()
        assert admitted[["fc_tmax_c", "fc_tmin_c"]].isna().eq(channel == "fast" or missing).all().all()


def test_gfs_extrema_without_tmp_never_reuses_index_time(monkeypatch):
    _mock_noaa(monkeypatch, extrema, failed={"TMP"})
    row = extrema.fetch_gfs_extrema_blocks(STATIONS, INIT, [24], session=object()).iloc[0]
    assert pd.isna(row.t2m_first_seen_utc) and pd.isna(row.t2m_upstream_lm_utc)
    assert row.wall_clock_first_seen_utc == row.extrema_first_seen_utc == LATE


@pytest.mark.parametrize("model", ["aigfs", "icon"])
@pytest.mark.parametrize("missing", [False, True])
def test_multi_file_wind_and_humidity_do_not_inherit_tmp(monkeypatch, model, missing):
    if model == "aigfs":
        _mock_noaa(monkeypatch, v2, index_time=INIT, times={"UGRD": EARLY, "DPT": CUT},
                   missing_lm={"UGRD"} if missing else ())
        data = v2.fetch_noaa_aigfs(STATIONS, INIT, [24], session=object())
    else:
        def request(session, method, url, **kwargs):
            key = url.split("/p/")[1].split("/")[0]
            seen = INIT if method == "HEAD" else EARLY if key in ("T_2M", "U_10M") else LATE
            return _response(url, seen, missing_lm=missing and key == "U_10M")

        monkeypatch.setattr(v2, "_ICON_V1_GRID_CACHE", {})
        monkeypatch.setattr(v2, "request_with_retry", request)
        monkeypatch.setattr(v2, "split_grib2_messages", lambda b: [b])
        monkeypatch.setattr(v2, "_decode_unstructured_grib2_safe", lambda b: (np.array([275.0]), {}))
        data = v2.fetch_dwd_icon_global(STATIONS, INIT, [24], session=object())
    row = data.iloc[0]
    assert row.wall_clock_first_seen_utc == row.t2m_first_seen_utc == EARLY
    assert row.upstream_last_modified_utc == row.t2m_upstream_lm_utc == EARLY
    assert row.wind_first_seen_utc == row.aux_first_seen_utc == row.aux_upstream_lm_utc == LATE
    assert pd.isna(row.wind_upstream_lm_utc) if missing else row.wind_upstream_lm_utc == LATE
    assert pd.notna(row.fc_wind_ms)
    fast = apply_cutoff_gate(data, INIT, "fast", STRICT).admitted_df
    assert len(fast) == 1 and fast[["fc_wind_ms", "fc_rh_pct", "fc_sp_hpa"]].isna().all().all()
    full = apply_cutoff_gate(data, INIT, "full", STRICT).admitted_df
    assert pd.isna(full.fc_wind_ms.iat[0]) == missing
    assert pd.notna(full["fc_sp_hpa" if model == "aigfs" else "fc_rh_pct"].iat[0])


@pytest.mark.parametrize("missing", ["none", "temperature_2m", "wind_u_component_10m"])
def test_openmeteo_s3_post_read_times_and_per_file_headers(monkeypatch, missing):
    meta = json.dumps({
        "reference_time": INIT.isoformat(), "valid_times": [(INIT + pd.Timedelta("1D")).isoformat()],
        "created_at": EARLY.isoformat(),
    }).encode()
    clock = iter([EARLY, CUT, LATE, LATE])
    monkeypatch.setattr(v2, "utc_now", lambda: next(clock))
    monkeypatch.setattr(v2, "_station_coords_sha256", lambda *_: "test")
    monkeypatch.setattr(v2, "_ICON_OM_GRID_CACHE", {"test": np.array([0])})
    monkeypatch.setattr(v2, "_read_openmeteo_s3_points", lambda *a, **k: np.array([[4.0]]))

    def request(session, method, url, **kwargs):
        if method == "GET":
            return _response(url, INIT, meta)
        return _response(url, CUT if "wind_v" in url else EARLY, missing_lm=missing in url)

    monkeypatch.setattr(v2, "request_with_retry", request)
    data = v2._fetch_openmeteo_s3_model(
        STATIONS, INIT, [24], model_name="dwd_icon_global", model_short="ICON",
        s3_prefix="dwd_icon_global_native", is_icon_native=True, max_supported_lead=180, session=object(),
    )
    row = data.iloc[0]
    assert row.missing_reason == "ok" and row.fc_wind_ms == pytest.approx(np.hypot(4, 4))
    assert row.wall_clock_first_seen_utc == row.t2m_first_seen_utc == EARLY
    assert row.wind_first_seen_utc == LATE
    assert pd.isna(row.t2m_upstream_lm_utc) if missing == "temperature_2m" else row.t2m_upstream_lm_utc == EARLY
    assert pd.isna(row.wind_upstream_lm_utc) if missing.startswith("wind") else row.wind_upstream_lm_utc == CUT
    fast = apply_cutoff_gate(data, INIT, "fast", STRICT).admitted_df
    assert fast.fc_wind_ms.isna().all() and fast.empty == (missing == "temperature_2m")


def test_single_response_mosmix_and_open_meteo_group_stamps(monkeypatch):
    mos = {
        "issue_time_utc": INIT - pd.Timedelta("3h"), "timesteps_utc": [INIT + pd.Timedelta("1D")],
        "placemark_lat": 29.67, "placemark_lon": 91.13, "placemark_elev_m": 3650.0,
        **{col: [2.0] for cols in FORECAST_FIELD_GROUPS.values() for col in cols},
    }
    dem = json.dumps({"hourly": {
        "time": ["2026-12-26T00:00"], "temperature_2m": [3.0], "wind_speed_10m": [4.0],
    }}).encode()
    monkeypatch.setattr(pp, "parse_mosmix_kmz_bytes", lambda body: mos)
    monkeypatch.setattr(pp, "request_with_retry", lambda s, m, url, **kw: _response(url, EARLY, dem, status=200))
    rows = pp.fetch_dwd_mosmix(STATIONS, INIT, available_wmos={"55591"}, session=object())
    assert STAMPS <= set(rows)
    row = normalize_live_forecasts_v2_df(rows).iloc[0]
    assert all(row[col] == EARLY for col in STAMPS)
    rows = pp.fetch_open_meteo_dem_ref(STATIONS, INIT, [24], models=["ecmwf_ifs025"], session=object())
    assert STAMPS <= set(rows)
    row = normalize_live_forecasts_v2_df(rows).iloc[0]
    assert row.missing_reason == "ok" and row.wind_first_seen_utc == row.t2m_first_seen_utc == EARLY
    assert pd.isna(row.wind_upstream_lm_utc) and pd.isna(row.t2m_upstream_lm_utc)
    assert row.wind_availability_tier == "live_late_catchup"


STALE_LM = INIT + pd.Timedelta("3h")
FRESH_LM = INIT + pd.Timedelta("5h40m")
VERIFIED = "live_wallclock_verified"
CATCHUP = "live_late_catchup"


def test_payload_tier_exact_boundaries_and_monotone_nested_merges():
    for lag in (pd.Timedelta("-120s"), pd.Timedelta("3600s")):
        assert pp.classify_payload_tier(EARLY - lag, EARLY) == VERIFIED
    for lag in (pd.Timedelta("-120s") - pd.Timedelta("1ns"), pd.Timedelta("3600s") + pd.Timedelta("1ns")):
        assert pp.classify_payload_tier(EARLY - lag, EARLY) == CATCHUP
    assert pp.classify_payload_tier(pd.NaT, EARLY) == pp.classify_payload_tier(EARLY, pd.NaT) == CATCHUP
    mixed = pp.latest_payload_arrival([(STALE_LM, EARLY), (FRESH_LM, EARLY)])
    assert mixed == (FRESH_LM, EARLY, CATCHUP)
    assert pp.latest_payload_arrival([mixed, (FRESH_LM, EARLY)]) == mixed
    assert pp.latest_payload_arrival([mixed, (FRESH_LM, EARLY, "live_unavailable")])[2] == "live_unavailable"
    empty = pp.latest_payload_arrival([])
    assert pd.isna(empty[0]) and pd.isna(empty[1]) and empty[2] is None
    stamps = pp.group_timestamp_columns(pp.payload_group_arrivals({}))
    assert all(stamps[f"{g}_availability_tier"] is None for g in FORECAST_FIELD_GROUPS)


def test_stale_naefs_mean_cannot_be_promoted_by_fresh_median_or_spread(monkeypatch):
    def request(session, method, url, **kwargs):
        return _response(url, EARLY, lm=STALE_LM if "naefs_geavg." in url else FRESH_LM)

    monkeypatch.setattr(pp, "request_with_retry", request)
    monkeypatch.setattr(pp, "decode_naefs_grib2_bytes", lambda *a, **k: {"2t": np.array([2.5]), "10si": np.array([3.])})
    raw = pp.fetch_naefs_bc(STATIONS, INIT, [24], stats=["geavg", "ge50pt", "gespr"], session=object())
    avg = raw.loc[raw.model_name.eq("naefs_bc_geavg")]
    assert len(avg) == 1 and avg.fc_t2m_p50_c.iat[0] == 2.5
    assert avg.t2m_upstream_lm_utc.iat[0] == FRESH_LM and avg.wind_upstream_lm_utc.iat[0] == STALE_LM
    assert avg.availability_tier.iat[0] == avg.t2m_availability_tier.iat[0] == avg.wind_availability_tier.iat[0] == CATCHUP
    for channel in ("fast", "full"):
        assert apply_cutoff_gate(avg, INIT, channel, STRICT).admitted_df.empty


@pytest.mark.parametrize("module", [pp, v2])
@pytest.mark.parametrize("stale", ["TMP", "UGRD"])
def test_stale_noaa_component_cannot_be_promoted_by_fresh_sibling(monkeypatch, module, stale):
    times = dict.fromkeys(["TMP", "UGRD", "VGRD"], EARLY)
    lms = {var: STALE_LM if var == stale else FRESH_LM for var in times}
    _mock_noaa(monkeypatch, module, times=times, lms=lms)
    data = _raw("noaa_gfs") if module is pp else v2.fetch_noaa_aigfs(STATIONS, INIT, [24], session=object())
    for frame in (data, normalize_live_forecasts_v2_df(data)):
        row = frame.iloc[0]
        assert row.fc_wind_ms == 5.0 and row.wind_upstream_lm_utc == FRESH_LM
        assert row.t2m_availability_tier == row.availability_tier == (CATCHUP if stale == "TMP" else VERIFIED)
        assert row.wind_availability_tier == (CATCHUP if stale == "UGRD" else VERIFIED)
    for channel in ("fast", "full"):
        admitted = apply_cutoff_gate(data, INIT, channel, STRICT).admitted_df
        if stale == "TMP":
            assert admitted.empty
        else:
            assert admitted.forecast_t2m_c.tolist() == pytest.approx([2.0])
            assert admitted[list(FORECAST_FIELD_GROUPS["wind"])].isna().all().all()


@pytest.mark.parametrize("with_tmp", [True, False])
def test_stale_gfs_tmax_cannot_be_promoted_by_fresh_tmin(monkeypatch, with_tmp):
    _mock_noaa(monkeypatch, extrema, failed=() if with_tmp else ("TMP",),
               times=dict.fromkeys(["TMP", "TMAX", "TMIN"], EARLY),
               lms={"TMP": FRESH_LM, "TMAX": STALE_LM, "TMIN": FRESH_LM})
    data = extrema.fetch_gfs_extrema_blocks(STATIONS, INIT, [24], session=object())
    row = data.iloc[0]
    assert row.extrema_upstream_lm_utc == FRESH_LM and row.extrema_availability_tier == CATCHUP
    assert row.availability_tier == (VERIFIED if with_tmp else CATCHUP)
    assert row.t2m_availability_tier == (VERIFIED if with_tmp else None)
    for channel in ("fast", "full"):
        gate = apply_cutoff_gate(data, INIT, channel, STRICT)
        assert gate.audit_df[["fc_tmax_c", "fc_tmin_c", "fc_extrema_window_hours"]].isna().all().all()
        assert gate.admitted_df.empty == (not with_tmp)
        if with_tmp:
            assert gate.admitted_df.forecast_t2m_c.tolist() == pytest.approx([2.0])
