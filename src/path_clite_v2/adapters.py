"""Feature F13: SHA-256-Locked Shadow Model Adapters (`TP07ShadowAdapter`, `TP07ExtT2mShadowAdapter`,
`FairCalSingleModelAdapter`, `TP06D100ShadowAdapter`, `AdaptLapseShadowAdapter`, `FixedCalShadowAdapter`,
`V04LegacyShadowAdapter`).

Key guarantees:
1. `TP07ShadowAdapter` (`tp07_round1`): verifies 13-file `FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256`
   (+ 16-file `FROZEN_TP07_DIR_BUNDLE_SHA256` when `frozen_manifest.json` present) BEFORE inference;
   groups queries by `valid_hour` so `tp07_round1` uses matching-`valid_hour` causal history
   (preventing `00Z↔12Z` EWMA contamination while preserving `0.0` `00Z` parity); asserts
   `n_eff == 0.0`, `gate == 0.0`, and `y_hat == y_cold` bit-for-bit on `HOLDOUT_9`/`RES_*`/`T22_*`!
2. `TP07ExtT2mShadowAdapter` (`tp07_ext_t2m`): verifies M2 `FROZEN_TP07_EXT_T2M_BUNDLE_SHA256`,
   runs `TP07ExtT2mModel.predict_components(comb, eval_row_mask=is_query, station_batch_size=30)`
   with native `separate_valid_hours=True` across `00Z+12Z × {6..168}h`!
3. `FairCalSingleModelAdapter`: emits `fair_cal_{aifs,ifs,gfs,eqw_big3}` (exact frozen `AdaptiveLapsePrior`
   + `compute_ewma_tier_t3a_ext(..., separate_valid_hours=True, hl=21, lag=14, alpha_k=3.0)`) AND
   `fair_cal_diurnal_{aifs,ifs,gfs,eqw_big3}` (M2 frozen `DiurnalAdaptiveLapsePrior` for `12Z` parity!).
4. `TP06D100ShadowAdapter`: SHA-256-locked `D100_4041/4049.txt`, STRICTLY existing-only guarded
   (raises `RegimeRoutingViolationError` on `HOLDOUT_9`/`RES_*`/`T22_*`/zero-history rows!).
5. `V04LegacyShadowAdapter`: SHA-256-locked `legacy_weights.npz`, with FIXED non-`00Z` solar hour angle
   `compute_v04_solar_geometry()` (`0.0` bit-for-bit identical at `00Z`, physically exact at `06Z/12Z/18Z`!).
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final, Iterator, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from tp07.common.constants import (
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    GAMMA_MAX,
    GAMMA_MIN,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
)
from tp07.data.history import compute_tp06_equal_weight_history
from tp07.models.adaptive_lapse import AdaptiveLapsePrior
from tp07.models.dual_head import TP07DualHeadModel

from tp07_eval.common.config import BIG3_MODELS
from tp07_eval.ext_t2m.calibration_ext import compute_ewma_tier_t3a_ext
from tp07_eval.ext_t2m.diurnal_lapse import DiurnalAdaptiveLapsePrior
from tp07_eval.ext_t2m.diurnal_model import TP07ExtT2mModel
from tp07_eval.fair_baseline.calibration import (
    EWMA_ALPHA_K,
    EWMA_CONF_K,
    EWMA_ERR_CLIP,
    EWMA_HALF_LIFE_DAYS,
    EWMA_LAG_DAYS,
    apply_adaptive_lapse_tier_t2,
)

from path_clite_v2.artifact_store import (
    FrozenArtifactStore,
    ModelIntegrityError as StoreModelIntegrityError,
    _under as _join,
)
from path_clite_v2.feature_bridge import HORIZON_COLS_36
from path_clite_v2.schemas import (
    FROZEN_DIURNAL_PRIOR_SHA256,
    FROZEN_TP06_D100_SHA256,
    FROZEN_TP07_DIR_BUNDLE_SHA256,
    FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
    FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
    FROZEN_TP07_PRIOR_SHA256,
    FROZEN_V04_LEGACY_SHA256,
    ModelIntegrityError,
    RegimeRoutingViolationError,
    is_hard_cold_start_station,
    to_utc_ns,
)

DEFAULT_ADAPT_LAPSE_PARAMS: Final[dict[str, float]] = {
    "gamma_summer": 0.0050,
    "gamma_winter_inversion": 0.0022,
    "gamma_winter_ventilated_valley": 0.0044,
    "peak_winter_doy": 15.0,
    "dz_clip_m": float(DZ_CLIP_M),
    "gamma_min": float(GAMMA_MIN),
    "gamma_max": float(GAMMA_MAX),
}


def canonical_spec_sha256(spec: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(spec), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@contextmanager
def _legacy_integrity_errors() -> Iterator[None]:
    """Expose the exact legacy exception type at adapter boundaries."""
    try:
        yield
    except StoreModelIntegrityError as exc:
        raise ModelIntegrityError(str(exc)) from exc


@_legacy_integrity_errors()
def verify_file_map_sha256(
    artifact_dir: Path | str,
    expected_map: Mapping[str, str],
    *,
    artifact_store: FrozenArtifactStore | None = None,
    prefix: str = "",
) -> str:
    store = artifact_store or FrozenArtifactStore.from_directory(artifact_dir)
    return store.verify_file_map(prefix, expected_map)


def _check_model_files(store: FrozenArtifactStore, prefix: str, *, frozen_manifest: bool = False) -> None:
    """Reject extra files even when a directory has no lock or includes hidden files."""
    manifest = store.read_verified_json(_join(prefix, "manifest.json"))
    allowed = {"manifest.json", "SHA256SUMS", *manifest["file_sha256"]}
    if frozen_manifest:
        allowed.add("frozen_manifest.json")
    extra = set(store.list_logical_files(prefix)) - {_join(prefix, rel) for rel in allowed}
    if extra:
        raise ModelIntegrityError(f"Unexpected frozen model files: {sorted(extra)}")


def _causal_history(history_df: pd.DataFrame | None, query: pd.DataFrame) -> pd.DataFrame:
    """Keep only possible donors. History routines apply the exact lag per query."""
    if history_df is None or len(history_df) == 0:
        h = history_df.copy() if history_df is not None else pd.DataFrame(
            columns=["station_id", "forecast_init_time", "forecast_valid_time"]
        )
        for col in ("forecast_init_time", "forecast_valid_time"):
            h[col] = (
                to_utc_ns(h[col])
                if col in h.columns
                else pd.Series([], dtype="datetime64[ns, UTC]")
            )
        if "station_id" not in h.columns:
            h["station_id"] = pd.Series([], dtype="object")
        return h
    stations = history_df["station_id"].astype(str)
    latest = query["forecast_init_time"].max()
    valid = to_utc_ns(history_df["forecast_valid_time"])
    keep = ~stations.map(is_hard_cold_start_station).astype(bool) & (valid <= latest)
    if "obs_first_seen_utc" in history_df:
        keep &= to_utc_ns(history_df["obs_first_seen_utc"]) <= latest
    h = history_df.loc[keep].copy()
    h["forecast_init_time"] = to_utc_ns(h["forecast_init_time"])
    h["forecast_valid_time"] = valid.loc[keep]
    return h


def _assert_cold_start_identity(
    query_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    adapter_label: str,
) -> None:
    """Assert `n_eff == 0.0`, `gate == 0.0`, and `y_hat == y_cold` bit-for-bit on `HOLDOUT_9`/`RES_*`/`T22_*`."""
    sids = query_df["station_id"].astype(str)
    cold_mask = np.asarray([is_hard_cold_start_station(s) for s in sids.tolist()], dtype=bool)
    if not np.any(cold_mask):
        return
    neff = pd.to_numeric(comp_df["n_eff"], errors="coerce").to_numpy(dtype=np.float64)[cold_mask]
    gate = pd.to_numeric(comp_df["gate"], errors="coerce").to_numpy(dtype=np.float64)[cold_mask]
    yhat = pd.to_numeric(comp_df["y_hat"], errors="coerce").to_numpy(dtype=np.float64)[cold_mask]
    ycold = pd.to_numeric(comp_df["y_cold"], errors="coerce").to_numpy(dtype=np.float64)[cold_mask]

    if np.any(neff != 0.0) or np.any(gate != 0.0):
        raise AssertionError(
            f"{adapter_label}: cold-start/holdout leakage detected! max(n_eff)={float(np.nanmax(neff))}, "
            f"max(gate)={float(np.nanmax(gate))}"
        )
    fin = np.isfinite(yhat) | np.isfinite(ycold)
    if np.any(fin):
        if not np.array_equal(np.isfinite(yhat), np.isfinite(ycold)):
            raise AssertionError(f"{adapter_label}: cold-start NaN mask mismatch between y_hat and y_cold")
        both = np.isfinite(yhat) & np.isfinite(ycold)
        if np.any(both):
            max_diff = float(np.max(np.abs(yhat[both] - ycold[both])))
            if max_diff != 0.0:
                raise AssertionError(f"{adapter_label}: cold-start |y_hat - y_cold| = {max_diff} != 0.0")


# ---------------------------------------------------------------------------
# 1. TP07ShadowAdapter (`tp07_round1` — Frozen TP-0.7 Round 1)
# ---------------------------------------------------------------------------


class TP07ShadowAdapter:
    """SHA-256-locked adapter for frozen `/home/antigravity/tp_weather_07/artifacts/models/tp07_round1_frozen/`.

    Fixes legacy `KeyError: 'valid'` by accepting full `live_wide` + causal `history_df` (with 44 D6 joined),
    verifies BOTH 13-file `dual_head_bundle_sha256` and 16-file `dir_bundle_sha256` (when `frozen_manifest.json`
    is present), groups queries by `valid_hour` so `tp07_round1` never suffers `00Z↔12Z` mixed-EWMA crosstalk
    while retaining exact `0.0` `00Z` parity, and hard-asserts exact cold-start identity on `HOLDOUT_9`/`RES_*`/`T22_*`.
    """

    def __init__(
        self,
        model_dir: Path | str,
        *,
        model_tag: str = "tp07_round1",
        expected_dual_head_sha256: str = FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        expected_dir_bundle_sha256: str | None = FROZEN_TP07_DIR_BUNDLE_SHA256,
        num_threads: int = 2,
        artifact_store: FrozenArtifactStore | None = None,
        artifact_prefix: str = "",
    ) -> None:
        self.model_dir = Path(model_dir)
        self._store = artifact_store or FrozenArtifactStore.from_directory(self.model_dir)
        self._prefix = artifact_prefix
        self.model_tag = str(model_tag)
        self.expected_dual_head_sha256 = str(expected_dual_head_sha256).lower()
        self.expected_dir_bundle_sha256 = (
            str(expected_dir_bundle_sha256).lower() if expected_dir_bundle_sha256 is not None else None
        )
        self.num_threads = max(1, min(int(num_threads), 2))
        self.dual_head_bundle_sha256: str = ""
        self.dir_bundle_sha256: str = ""
        self.model: TP07DualHeadModel = self._load_and_verify()

    @_legacy_integrity_errors()
    def verify_integrity(self) -> dict[str, str]:
        recomputed_13 = self._store.compute_manifest_file_sha256(self._prefix)
        if recomputed_13 != self.expected_dual_head_sha256:
            raise ModelIntegrityError(
                f"TP-0.7 13-file dual_head_bundle_sha256 mismatch: "
                f"actual={recomputed_13} != expected={self.expected_dual_head_sha256}"
            )

        frozen = self._store.exists(_join(self._prefix, "frozen_manifest.json"))
        _check_model_files(self._store, self._prefix, frozen_manifest=frozen)
        dir_bundle = recomputed_13
        if frozen:
            dir_bundle = self._store.compute_dir_bundle_sha256(self._prefix)
            if self.expected_dir_bundle_sha256 is not None and dir_bundle != self.expected_dir_bundle_sha256:
                raise ModelIntegrityError(
                    f"TP-0.7 16-file dir_bundle_sha256 mismatch: "
                    f"actual={dir_bundle} != expected={self.expected_dir_bundle_sha256}"
                )

        self.dual_head_bundle_sha256 = recomputed_13
        self.dir_bundle_sha256 = dir_bundle
        return {
            "dual_head_bundle_sha256": recomputed_13,
            "dir_bundle_sha256": dir_bundle,
        }

    def _load_and_verify(self) -> TP07DualHeadModel:
        self.verify_integrity()
        try:
            return TP07DualHeadModel.load_from_store(
                self._store, self._prefix, verify_sha256=True, num_threads=self.num_threads
            )
        except Exception as exc:
            raise ModelIntegrityError(f"TP07DualHeadModel.load failed for {self.model_dir}: {exc}") from exc

    def predict(
        self,
        live_wide: pd.DataFrame,
        history_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Predict `tp07_round1` components grouped by `valid_hour` with zero holdout/future leakage."""
        if len(live_wide) == 0:
            return pd.DataFrame(columns=["y_hat", "y_cold", "y_prior_adapt", "n_eff", "gate", "domain_note"])

        q = live_wide.copy().reset_index(drop=True)
        q["forecast_init_time"] = to_utc_ns(q["forecast_init_time"])
        q["forecast_valid_time"] = to_utc_ns(q["forecast_valid_time"])
        q["observation_value"] = np.nan

        h = _causal_history(history_df, q)

        q_vhs = q["forecast_valid_time"].dt.hour.to_numpy(dtype=np.int32)
        h_vhs = h["forecast_valid_time"].dt.hour.to_numpy(dtype=np.int32)

        out = pd.DataFrame(index=q.index)
        for c in ("y_hat", "y_cold", "y_prior_adapt", "n_eff", "gate"):
            out[c] = np.nan
        out["domain_note"] = np.where(q_vhs == 0, "in_domain_00z", "outside_00z_training_domain")

        for vh in sorted(set(q_vhs.tolist())):
            q_idx = np.flatnonzero(q_vhs == vh)
            q_sub = q.iloc[q_idx].copy()
            h_sub = h.loc[h_vhs == vh].copy()
            comp = self.model.predict_components(q_sub, history_df=h_sub if len(h_sub) > 0 else None)
            _assert_cold_start_identity(q_sub, comp, f"{self.model_tag}[vh={vh:02d}Z]")
            for c in ("y_hat", "y_cold", "y_prior_adapt", "n_eff", "gate"):
                out.loc[q_idx, c] = comp[c].to_numpy(dtype=np.float64)

        return out


# ---------------------------------------------------------------------------
# 2. TP07ExtT2mShadowAdapter (`tp07_ext_t2m` — Frozen M2 Diurnal 00Z+12Z Model)
# ---------------------------------------------------------------------------


class TP07ExtT2mShadowAdapter:
    """SHA-256-locked adapter for frozen M2 Diurnal `TP07ExtT2mModel` (`00Z+12Z × 12..168h` native)."""

    def __init__(
        self,
        model_dir: Path | str,
        *,
        model_tag: str = "tp07_ext_t2m",
        expected_bundle_sha256: str = FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
        num_threads: int = 2,
        artifact_store: FrozenArtifactStore | None = None,
        artifact_prefix: str = "",
    ) -> None:
        self.model_dir = Path(model_dir)
        self._store = artifact_store or FrozenArtifactStore.from_directory(self.model_dir)
        self._prefix = artifact_prefix
        self.model_tag = str(model_tag)
        self.expected_bundle_sha256 = str(expected_bundle_sha256).lower()
        self.num_threads = max(1, min(int(num_threads), 2))
        self.bundle_sha256: str = ""
        self.model: TP07ExtT2mModel = self._load_and_verify()

    @_legacy_integrity_errors()
    def verify_integrity(self) -> str:
        recomputed = self._store.compute_manifest_file_sha256(self._prefix)
        if recomputed != self.expected_bundle_sha256:
            raise ModelIntegrityError(
                f"TP07ExtT2m bundle_sha256 mismatch: actual={recomputed} != expected={self.expected_bundle_sha256}"
            )
        _check_model_files(self._store, self._prefix)
        self.bundle_sha256 = recomputed
        return recomputed

    def _load_and_verify(self) -> TP07ExtT2mModel:
        self.verify_integrity()
        try:
            return TP07ExtT2mModel.load_from_store(
                self._store, self._prefix, verify_sha256=True, num_threads=self.num_threads
            )
        except Exception as exc:
            raise ModelIntegrityError(f"TP07ExtT2mModel.load failed for {self.model_dir}: {exc}") from exc

    def predict(
        self,
        live_wide: pd.DataFrame,
        history_df: pd.DataFrame,
    ) -> pd.DataFrame:
        if len(live_wide) == 0:
            return pd.DataFrame(columns=["y_hat", "y_cold", "y_prior_adapt", "n_eff", "gate", "domain_note"])

        q = live_wide.copy().reset_index(drop=True)
        q["forecast_init_time"] = to_utc_ns(q["forecast_init_time"])
        q["forecast_valid_time"] = to_utc_ns(q["forecast_valid_time"])
        q["observation_value"] = np.nan
        q["_m5_is_query"] = True

        h = _causal_history(history_df, q)
        h["_m5_is_query"] = False

        comb = pd.concat([h, q], axis=0, ignore_index=True)
        is_q = comb["_m5_is_query"].to_numpy(dtype=bool)

        # Restrict history strictly to stations appearing in query (massive pure-CPU speedup, zero cross-station dependency!)
        q_stns = set(q["station_id"].astype(str).unique())
        keep_stns = comb["station_id"].astype(str).isin(q_stns).to_numpy(dtype=bool)
        comb_sub = comb.loc[keep_stns].reset_index(drop=True)
        is_q_sub = comb_sub["_m5_is_query"].to_numpy(dtype=bool)

        comp_all = self.model.predict_components(
            comb_sub,
            eval_row_mask=is_q_sub,
            station_batch_size=30,
        )
        comp_q = comp_all.loc[is_q_sub].reset_index(drop=True)
        _assert_cold_start_identity(q, comp_q, self.model_tag)

        out = comp_q[["y_hat", "y_cold", "y_prior_adapt", "n_eff", "gate"]].copy()
        out["domain_note"] = "native_00z_12z_diurnal"
        return out


# ---------------------------------------------------------------------------
# 3. FairCalSingleModelAdapter (`fair_cal_*` + `fair_cal_diurnal_*`)
# ---------------------------------------------------------------------------


def _prior_source(
    store: FrozenArtifactStore | None,
    prefix: str,
    logical_path: str | None,
    path: Path | str | None,
) -> tuple[FrozenArtifactStore, str]:
    if store is not None and logical_path is not None:
        return store, _join(prefix, logical_path)
    if path is None:
        raise ValueError("Provide a prior path or an artifact store and logical path")
    local = Path(path)
    return FrozenArtifactStore.from_directory(local.parent), local.name


class FairCalSingleModelAdapter:
    """Live Fair Calibrated Single-Model Baselines (`separate_valid_hours=True`, `hl=21d, lag=14d, alpha_k=3.0`).

    Emits:
    - Primary (`AdaptiveLapsePrior` frozen `0114ee51...89d`):
      `fair_cal_aifs`, `fair_cal_ifs`, `fair_cal_gfs`, `fair_cal_eqw_big3`
    - Diurnal parity (`DiurnalAdaptiveLapsePrior` frozen `f7a2dd46...0f2`, when available):
      `fair_cal_diurnal_aifs`, `fair_cal_diurnal_ifs`, `fair_cal_diurnal_gfs`, `fair_cal_diurnal_eqw_big3`
    """

    @_legacy_integrity_errors()
    def __init__(
        self,
        *,
        prior_path: Path | str | None = None,
        diurnal_prior_path: Path | str | None = None,
        expected_prior_sha256: str = FROZEN_TP07_PRIOR_SHA256,
        expected_diurnal_prior_sha256: str = FROZEN_DIURNAL_PRIOR_SHA256,
        artifact_store: FrozenArtifactStore | None = None,
        artifact_prefix: str = "",
        prior_logical_path: str | None = None,
        diurnal_prior_logical_path: str | None = None,
    ) -> None:
        store, path = _prior_source(artifact_store, artifact_prefix, prior_logical_path, prior_path)
        self.prior_path = Path(prior_path) if prior_path is not None else store.models_root / path
        self.prior_sha256 = store.verify_file_map("", {path: expected_prior_sha256})
        self.prior = AdaptiveLapsePrior.from_dict(store.read_verified_json(path))
        self.prior.artifact_sha256_ = self.prior_sha256

        self.diurnal_prior: DiurnalAdaptiveLapsePrior | None = None
        self.diurnal_prior_sha256: str | None = None
        if diurnal_prior_path is not None or diurnal_prior_logical_path is not None:
            store, path = _prior_source(
                artifact_store, artifact_prefix, diurnal_prior_logical_path, diurnal_prior_path
            )
            # A local diurnal prior was optional. An explicitly requested locked one must verify.
            if diurnal_prior_logical_path is None and not store.exists(path):
                return
            self.diurnal_prior_sha256 = store.verify_file_map("", {path: expected_diurnal_prior_sha256})
            self.diurnal_prior = DiurnalAdaptiveLapsePrior.from_dict(store.read_verified_json(path))
            self.diurnal_prior.artifact_sha256_ = self.diurnal_prior_sha256

    def predict(
        self,
        live_wide: pd.DataFrame,
        history_df: pd.DataFrame,
        *,
        lag_days: int = EWMA_LAG_DAYS,
    ) -> pd.DataFrame:
        if len(live_wide) == 0:
            return pd.DataFrame()

        q = live_wide.copy().reset_index(drop=True)
        q["forecast_init_time"] = to_utc_ns(q["forecast_init_time"])
        q["forecast_valid_time"] = to_utc_ns(q["forecast_valid_time"])
        q["observation_value"] = np.nan
        q["_fc_is_query"] = True

        h = _causal_history(history_df, q)
        h = h.loc[h["station_id"].isin(q["station_id"])].copy()
        h["_fc_is_query"] = False

        comb = pd.concat([h, q], axis=0, ignore_index=True)
        is_q = comb["_fc_is_query"].to_numpy(dtype=bool)
        idx_map = {code: j for j, code in enumerate(TP06_MODEL_ORDER)}

        # Primary: Frozen TP-0.7 AdaptiveLapsePrior + separate_valid_hours=True 21d EWMA
        _yp, adj_mat, _gm = apply_adaptive_lapse_tier_t2(
            comb, self.prior, model_order=TP06_MODEL_ORDER, use_weather_aux=True
        )
        ewma_res = compute_ewma_tier_t3a_ext(
            comb,
            adj_mat,
            model_order=TP06_MODEL_ORDER,
            target_models=BIG3_MODELS,
            separate_valid_hours=True,
            half_life_days=EWMA_HALF_LIFE_DAYS,
            lag_days=int(lag_days),
            max_window_days=None,
            err_clip=EWMA_ERR_CLIP,
            alpha_k=EWMA_ALPHA_K,
            conf_k=EWMA_CONF_K,
            auto_lock_holdout_and_aws=True,
        )
        t3a = ewma_res["t3a_mat"][is_q]
        neff = ewma_res["ewma_resid"]["n_eff"][is_q]
        ndays = ewma_res["ewma_resid"]["n_days"][is_q]

        out = pd.DataFrame(index=q.index)
        for code in BIG3_MODELS:
            j = idx_map[code]
            lc = code.lower()
            out[f"fair_cal_{lc}"] = t3a[:, j]
            out[f"fair_cal_{lc}_neff"] = neff[:, j]
            out[f"fair_cal_{lc}_ndays"] = ndays[:, j]

        all3 = np.isfinite(out["fair_cal_aifs"]) & np.isfinite(out["fair_cal_ifs"]) & np.isfinite(out["fair_cal_gfs"])
        out["fair_cal_eqw_big3"] = np.where(
            all3,
            (out["fair_cal_aifs"] + out["fair_cal_ifs"] + out["fair_cal_gfs"]) / 3.0,
            np.nan,
        )

        # Hard cold-start assertion on HOLDOUT_9 / RES_* / T22_*
        cold_mask = np.asarray([is_hard_cold_start_station(s) for s in q["station_id"].astype(str)], dtype=bool)
        if np.any(cold_mask):
            for code in BIG3_MODELS:
                lc = code.lower()
                if np.any(out.loc[cold_mask, f"fair_cal_{lc}_neff"].to_numpy(dtype=np.float64) != 0.0):
                    raise AssertionError(f"FairCalSingleModelAdapter leaked history into cold-start for {lc}")

        # Optional M2 DiurnalAdaptiveLapsePrior parity set
        if self.diurnal_prior is not None:
            fc_mat = np.column_stack(
                [pd.to_numeric(comb[f"fc_{c}"], errors="coerce").to_numpy(dtype=np.float64) for c in TP06_MODEL_ORDER]
            )
            dz_mat = np.column_stack(
                [pd.to_numeric(comb[f"dz_{c}"], errors="coerce").to_numpy(dtype=np.float64) for c in TP06_MODEL_ORDER]
            )
            _ypd, adj_d, _gmd = self.diurnal_prior.apply_prior_arrays(
                comb, fc_mat, dz_mat, use_weather_aux=True
            )
            ewma_d = compute_ewma_tier_t3a_ext(
                comb,
                adj_d,
                model_order=TP06_MODEL_ORDER,
                target_models=BIG3_MODELS,
                separate_valid_hours=True,
                half_life_days=EWMA_HALF_LIFE_DAYS,
                lag_days=int(lag_days),
                max_window_days=None,
                err_clip=EWMA_ERR_CLIP,
                alpha_k=EWMA_ALPHA_K,
                conf_k=EWMA_CONF_K,
                auto_lock_holdout_and_aws=True,
            )
            t3a_d = ewma_d["t3a_mat"][is_q]
            for code in BIG3_MODELS:
                j = idx_map[code]
                out[f"fair_cal_diurnal_{code.lower()}"] = t3a_d[:, j]
            all3_d = (
                np.isfinite(out["fair_cal_diurnal_aifs"])
                & np.isfinite(out["fair_cal_diurnal_ifs"])
                & np.isfinite(out["fair_cal_diurnal_gfs"])
            )
            out["fair_cal_diurnal_eqw_big3"] = np.where(
                all3_d,
                (out["fair_cal_diurnal_aifs"] + out["fair_cal_diurnal_ifs"] + out["fair_cal_diurnal_gfs"]) / 3.0,
                np.nan,
            )

        return out


# ---------------------------------------------------------------------------
# 4. Fixed Non-00Z Solar Hour Angle & Legacy Comparators (`v04_legacy`, `tp06_d100`, `adapt_lapse`, `fixed_cal`)
# ---------------------------------------------------------------------------


def compute_v04_solar_geometry(
    valid_times_utc: pd.Series,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact NOAA solar geometry fixing legacy `shadow_engine.py:732,752` non-`00Z` bug!

    At `valid_hour == 00:00 UTC` (`vh = 0.0`):
      - `d = 2*pi*(doy - 1.0 + (0 - 12)/24)/365 = 2*pi*(doy - 1.5)/365` (EXACT `0.0` parity vs legacy!)
      - `ha = deg2rad(15.0 * 0.0 + lon + eq/4.0 - 180.0)` (EXACT `0.0` parity vs legacy!)
    At `valid_hour == 06Z` (Lhasa `91.13°E` ~12:05 LST solar noon): `ha ~ +1.1°` (high noon sun!).
    At `valid_hour == 12Z` (Lhasa `91.13°E` ~18:05 LST dusk): `ha ~ +91.1°` (sunset!).
    """
    valid_utc = to_utc_ns(valid_times_utc)
    doy = valid_utc.dt.day_of_year.to_numpy(dtype=np.float64)
    vh = (
        valid_utc.dt.hour.to_numpy(dtype=np.float64)
        + valid_utc.dt.minute.to_numpy(dtype=np.float64) / 60.0
    )
    d = 2.0 * np.pi * (doy - 1.0 + (vh - 12.0) / 24.0) / 365.0
    eq = 229.18 * (
        0.000075
        + 0.001868 * np.cos(d)
        - 0.032077 * np.sin(d)
        - 0.014615 * np.cos(2.0 * d)
        - 0.040849 * np.sin(2.0 * d)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(d)
        + 0.070257 * np.sin(d)
        - 0.006758 * np.cos(2.0 * d)
        + 0.000907 * np.sin(2.0 * d)
        - 0.002697 * np.cos(3.0 * d)
        + 0.00148 * np.sin(3.0 * d)
    )
    phi = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon = np.asarray(lon_deg, dtype=np.float64)
    ha = np.deg2rad(15.0 * vh + lon + eq / 4.0 - 180.0)
    sin_elev = np.clip(np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha), -1.0, 1.0)
    elev = np.arcsin(sin_elev)
    az = (np.arctan2(np.sin(ha), np.cos(ha) * np.sin(phi) - np.tan(decl) * np.cos(phi)) + np.pi) % (2.0 * np.pi)
    return {
        "d": d,
        "eq": eq,
        "decl": decl,
        "ha_rad": ha,
        "sin_elev": sin_elev,
        "elev_rad": elev,
        "sun_deg": np.rad2deg(elev),
        "az_rad": az,
    }


def _compute_legacy_adapt_lapse(live_wide: pd.DataFrame) -> np.ndarray:
    """Exact legacy zero-history `adapt_lapse` physics prior."""
    cfg = DEFAULT_ADAPT_LAPSE_PARAMS
    fc_mat = np.column_stack(
        [pd.to_numeric(live_wide[f"fc_{c}"], errors="coerce").to_numpy(dtype=np.float64) for c in TP06_MODEL_ORDER]
    )
    dz_mat = np.column_stack(
        [pd.to_numeric(live_wide[f"dz_{c}"], errors="coerce").to_numpy(dtype=np.float64) for c in TP06_MODEL_ORDER]
    )
    avail = np.isfinite(fc_mat)
    dz = np.nan_to_num(dz_mat, nan=0.0).clip(-cfg["dz_clip_m"], cfg["dz_clip_m"])

    ts = to_utc_ns(live_wide["forecast_valid_time"])
    doy = ts.dt.day_of_year.to_numpy(dtype=np.float64)
    w_winter = 0.5 * (1.0 + np.cos(2.0 * np.pi * (doy - cfg["peak_winter_doy"]) / 365.25))

    alt = np.nan_to_num(pd.to_numeric(live_wide["station_elev_m"], errors="coerce").to_numpy(dtype=np.float64), nan=3500.0)
    elev_w = np.clip((alt - 1500.0) / 2500.0, 0.0, 1.0)

    slope = (
        np.nan_to_num(pd.to_numeric(live_wide["d6_slope_1km_deg"], errors="coerce").to_numpy(dtype=np.float64), nan=6.0)
        if "d6_slope_1km_deg" in live_wide.columns
        else np.full(len(live_wide), 6.0)
    )
    vent = np.clip((slope - 8.0) / 18.0, 0.0, 1.0)
    svf = (
        np.nan_to_num(pd.to_numeric(live_wide["d6_svf"], errors="coerce").to_numpy(dtype=np.float64), nan=0.90)
        if "d6_svf" in live_wide.columns
        else np.full(len(live_wide), 0.90)
    )
    svf_enc = np.clip((0.96 - svf) / 0.25, 0.0, 1.0)
    if "d6_cap_potential_5km" in live_wide.columns:
        cap_raw = pd.to_numeric(live_wide["d6_cap_potential_5km"], errors="coerce").to_numpy(dtype=np.float64)
        cap_enc = np.where(np.isfinite(cap_raw), np.clip(cap_raw, 0.0, 1.0), svf_enc)
    else:
        cap_enc = svf_enc

    enclosure = np.clip(0.55 * elev_w * (1.0 - 0.65 * vent) + 0.45 * cap_enc * (1.0 - 0.50 * vent), 0.15, 1.0)
    g_val_win = cfg["gamma_winter_ventilated_valley"] - enclosure * (
        cfg["gamma_winter_ventilated_valley"] - cfg["gamma_winter_inversion"]
    )
    is_val = np.nan_to_num(dz, nan=0.0) > 0.0
    g_win = np.where(is_val, g_val_win[:, None], cfg["gamma_winter_inversion"])
    gamma_mat = np.clip(cfg["gamma_summer"] - w_winter[:, None] * (cfg["gamma_summer"] - g_win), cfg["gamma_min"], cfg["gamma_max"])

    adjusted = fc_mat + gamma_mat * dz
    pw = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
    w = pw[None, :] * avail
    ws = w.sum(axis=1, keepdims=True)
    has_any = ws[:, 0] > 0.0
    wn = np.where(ws > 0.0, w / np.where(ws > 0.0, ws, 1.0), 0.0)
    return np.where(has_any, np.nansum(adjusted * wn, axis=1), np.nan)


class LegacyComparatorBundle:
    """Runs legacy `adapt_lapse`, `fixed_cal` (`separate_valid_hours=True`), `tp06_d100` (existing-only guarded), and fixed-solar `v04_legacy`."""

    @_legacy_integrity_errors()
    def __init__(
        self,
        tp06_outputs_dir: Path | str,
        *,
        num_threads: int = 2,
        artifact_store: FrozenArtifactStore | None = None,
        artifact_prefix: str = "",
    ) -> None:
        self.tp06_outputs_dir = Path(tp06_outputs_dir)
        self._store = artifact_store or FrozenArtifactStore.from_directory(self.tp06_outputs_dir)
        self._prefix = artifact_prefix
        self.num_threads = max(1, min(int(num_threads), 2))

        self.adapt_lapse_sha256 = canonical_spec_sha256(
            {"adapter": "adapt_lapse", "params": DEFAULT_ADAPT_LAPSE_PARAMS}
        )
        self.fixed_cal_sha256 = canonical_spec_sha256(
            {"adapter": "fixed_cal_v2_sep_vh", "gamma": float(FIXED_LAPSE_GAMMA), "window_days": 120, "lag_days": 14}
        )

        locked = self._store.lock_path is not None

        # Verify & load TP06 D100 boosters (fail-closed on locked store or partial standalone ensemble)
        self.d100_sha256: str | None = None
        self._d100_boosters: list[lgb.Booster] = []
        d100_present = [fn for fn in FROZEN_TP06_D100_SHA256 if self._store.exists(_join(self._prefix, fn))]
        if locked or d100_present:
            self.d100_sha256 = self._store.verify_file_map(self._prefix, FROZEN_TP06_D100_SHA256)
            for fn in sorted(FROZEN_TP06_D100_SHA256):
                self._d100_boosters.append(
                    self._store.load_booster(_join(self._prefix, fn), num_threads=self.num_threads)
                )

        # Verify & load V04 legacy weights (fail-closed on locked store or present artifact)
        self.v04_sha256: str | None = None
        self._v04_states: list[dict[str, np.ndarray]] = []
        v04_present = [fn for fn in FROZEN_V04_LEGACY_SHA256 if self._store.exists(_join(self._prefix, fn))]
        if locked or v04_present:
            self.v04_sha256 = self._store.verify_file_map(self._prefix, FROZEN_V04_LEGACY_SHA256)
            weights = self._store.load_npz(_join(self._prefix, "legacy_weights.npz"))
            for j in range(2):
                pref = f"s{j}__B111__"
                st = {k[len(pref) :]: v.astype(np.float32) for k, v in weights.items() if k.startswith(pref)}
                self._v04_states.append(st)

    def predict_d100_strict(
        self,
        existing_df: pd.DataFrame,
        d100_features: pd.DataFrame,
        dynamic_cal: np.ndarray,
    ) -> np.ndarray:
        """Strictly existing-only TP06 D100 inference; raises `RegimeRoutingViolationError` on any cold-start/holdout row!"""
        if len(existing_df) == 0 or not self._d100_boosters:
            return np.full(len(existing_df), np.nan, dtype=np.float64)
        bad_h = [s for s in existing_df["station_id"].astype(str).unique() if is_hard_cold_start_station(s)]
        if bad_h:
            raise RegimeRoutingViolationError(f"tp06_d100 strictly forbidden on holdout/cold-start stations: {bad_h[:5]}")
        if "station_regime" in existing_df.columns:
            bad_reg = existing_df["station_regime"].astype(str) != "existing"
            if bool(bad_reg.any()):
                raise RegimeRoutingViolationError("tp06_d100 strictly forbidden on non-existing station_regime")
        if "n_hist_unique_days" in existing_df.columns:
            z = pd.to_numeric(existing_df["n_hist_unique_days"], errors="coerce").fillna(0) <= 0
            if bool(z.any()):
                raise RegimeRoutingViolationError("tp06_d100 strictly forbidden on zero-history rows")

        n_avail = pd.to_numeric(d100_features["n_products"], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
        preds = [b.predict(d100_features, num_threads=self.num_threads) for b in self._d100_boosters]
        y = dynamic_cal + np.mean(preds, axis=0)
        return np.where(n_avail >= 3.0, y, np.nan)

    def predict_all(
        self,
        live_wide: pd.DataFrame,
        history_df: pd.DataFrame,
    ) -> dict[str, Any]:
        """Compute `adapt_lapse`, `fixed_cal`, `tp06_d100` (existing-only), `v04_legacy` (fixed solar), and regimes."""
        n_q = len(live_wide)
        if n_q == 0:
            return {"adapt_lapse": np.array([]), "fixed_cal": np.array([]), "tp06_d100": np.array([]), "v04_legacy": np.array([]), "n_hist_unique_days": np.array([], dtype=np.int32), "station_regime": np.array([], dtype=object)}

        q = live_wide.copy().reset_index(drop=True)
        q["forecast_init_time"] = to_utc_ns(q["forecast_init_time"])
        q["forecast_valid_time"] = to_utc_ns(q["forecast_valid_time"])
        q["observation_value"] = np.nan
        q["_leg_is_q"] = True

        h = _causal_history(history_df, q)
        h = h.loc[h["station_id"].isin(q["station_id"])].copy()
        h["_leg_is_q"] = False

        fc_cols = [f"fc_{c}" for c in TP06_MODEL_ORDER]
        dz_cols = [f"dz_{c}" for c in TP06_MODEL_ORDER]
        keep = [
            "station_id",
            "forecast_init_time",
            "forecast_valid_time",
            "forecast_lead_hours",
            "observation_value",
            "_leg_is_q",
            *fc_cols,
            *dz_cols,
        ]
        if "obs_first_seen_utc" in h:
            keep.append("obs_first_seen_utc")
        comb = pd.concat([h.reindex(columns=keep), q.reindex(columns=keep)], axis=0, ignore_index=True)
        is_q = comb["_leg_is_q"].to_numpy(dtype=bool)
        locked_comb = np.asarray([is_hard_cold_start_station(s) for s in comb["station_id"].astype(str)], dtype=bool)
        comb.loc[locked_comb, "observation_value"] = np.nan

        # 120d daily-dedup causal history grouped by valid_hour (separate_valid_hours=True!)
        hist_120 = compute_tp06_equal_weight_history(
            comb,
            fc_cols,
            station_col="station_id",
            valid_col="forecast_valid_time",
            init_col="forecast_init_time",
            lead_col="forecast_lead_hours",
            obs_col="observation_value",
            locked_mask=locked_comb,
            window_days=120,
            lag_days=14,
            err_clip=17.0,
            alpha_k=3.0,
            conf_k=8.0,
            dedup_policy="mean",
            separate_valid_hours=True,
            zero_fill_empty=True,
            auto_lock_holdout_and_aws=True,
        )
        hist_30 = compute_tp06_equal_weight_history(
            comb,
            fc_cols,
            station_col="station_id",
            valid_col="forecast_valid_time",
            init_col="forecast_init_time",
            lead_col="forecast_lead_hours",
            obs_col="observation_value",
            locked_mask=locked_comb,
            window_days=30,
            lag_days=14,
            err_clip=17.0,
            alpha_k=3.0,
            conf_k=8.0,
            dedup_policy="mean",
            separate_valid_hours=True,
            zero_fill_empty=False,
            auto_lock_holdout_and_aws=True,
        )

        raw_t = q[fc_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        avail_t = np.isfinite(raw_t)
        dz_t = q[dz_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        dz_clip = np.nan_to_num(dz_t, nan=0.0).clip(-DZ_CLIP_M, DZ_CLIP_M)

        n_t = hist_120["n_days"][is_q]
        bias_t = hist_120["bias"][is_q]
        stdev_t = hist_120["stdev"][is_q]
        alpha_t = hist_120["alpha"][is_q]
        conf_t = hist_120["conf"][is_q]
        e30_t = hist_30["bias"][is_q]
        a30_t = hist_30["stdev"][is_q]

        locked_q = locked_comb[is_q]
        n_hist_days = np.rint(np.max(np.where(avail_t, n_t, 0.0), axis=1)).astype(np.int32)
        n_hist_days[locked_q] = 0
        station_regime = np.where((~locked_q) & (n_hist_days >= 1), "existing", "new_cold_start")

        # 1. adapt_lapse
        pred_adapt = _compute_legacy_adapt_lapse(q)

        # 2. fixed_cal & dynamic_cal
        phys = -FIXED_LAPSE_GAMMA * dz_clip
        corr = alpha_t * bias_t + (1.0 - alpha_t) * phys
        adjusted = raw_t - corr
        pw = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
        fw = pw[None, :] * avail_t
        fsum = fw.sum(axis=1, keepdims=True)
        has_tp06 = fsum[:, 0] > 0.0
        fw = np.where(fsum > 0.0, fw / np.where(fsum > 0.0, fsum, 1.0), 0.0)

        def _wavg(arr: np.ndarray, w: np.ndarray = fw) -> np.ndarray:
            return np.where(has_tp06, np.nansum(arr * w, axis=1), np.nan)

        fixed_cal = _wavg(adjusted, fw)
        noise = conf_t * stdev_t + (1.0 - conf_t) * 3.0
        rmae = np.where(np.isfinite(a30_t), np.maximum(a30_t, 0.4), noise)
        skill = (1.2 + 0.7 * noise + 0.3 * np.clip(rmae, 0.4, 10.0)) ** (-1.65)
        anomaly = np.where(np.isfinite(e30_t), np.clip(e30_t - bias_t, -4.0, 4.0), 0.0)
        dw = skill * fw
        dsum = dw.sum(axis=1, keepdims=True)
        dw = np.where(dsum > 0.0, dw / np.where(dsum > 0.0, dsum, 1.0), 0.0)
        dynamic_cal = _wavg(adjusted - 0.18 * anomaly * conf_t, dw)

        # 3. tp06_d100 (STRICTLY existing regime only!)
        pred_d100 = np.full(n_q, np.nan, dtype=np.float64)
        exist_idx = np.flatnonzero(station_regime == "existing")
        if len(exist_idx) > 0 and self._d100_boosters:
            doy = q["forecast_valid_time"].dt.day_of_year.to_numpy(dtype=np.float64)
            ang = 2.0 * np.pi * (doy - 1.0) / 365.25
            spread_vals = np.full(n_q, np.nan, dtype=np.float64)
            if np.any(has_tp06):
                spread_vals[has_tp06] = np.nanstd(adjusted[has_tp06], axis=1)
            d100_all = pd.DataFrame(
                {
                    "lead": pd.to_numeric(q["forecast_lead_hours"]).to_numpy(dtype=np.float64),
                    "lat": pd.to_numeric(q["latitude"], errors="coerce").to_numpy(dtype=np.float64),
                    "lon": pd.to_numeric(q["longitude"], errors="coerce").to_numpy(dtype=np.float64),
                    "alt": pd.to_numeric(q["station_elev_m"], errors="coerce").to_numpy(dtype=np.float64),
                    "svf": pd.to_numeric(q.get("d6_svf", np.nan), errors="coerce").to_numpy(dtype=np.float64),
                    "tpi": pd.to_numeric(q.get("d6_tpi_5km", np.nan), errors="coerce").to_numpy(dtype=np.float64),
                    "relief": pd.to_numeric(q.get("d6_relief_5km", np.nan), errors="coerce").to_numpy(dtype=np.float64),
                    "depth": pd.to_numeric(q.get("d6_valley_depth_5km_m", np.nan), errors="coerce").to_numpy(dtype=np.float64),
                    "slope": pd.to_numeric(q.get("d6_slope_1km_deg", np.nan), errors="coerce").to_numpy(dtype=np.float64),
                    "sin": np.sin(ang),
                    "cos": np.cos(ang),
                    "wind": pd.to_numeric(q.get("fc_wind_ms", np.nan), errors="coerce").to_numpy(dtype=np.float64),
                    "cloud": pd.to_numeric(q.get("fc_cloud_pct", np.nan), errors="coerce").to_numpy(dtype=np.float64),
                    "rh": pd.to_numeric(q.get("fc_rh_pct", np.nan), errors="coerce").to_numpy(dtype=np.float64),
                    "reference": fixed_cal,
                    "prior_offset": _wavg(corr, fw),
                    "mean_dz": _wavg(dz_clip, fw),
                    "support": _wavg(alpha_t, fw),
                    "spread": spread_vals,
                    "gfs": adjusted[:, 2] - fixed_cal,
                    "ifs": adjusted[:, 0] - fixed_cal,
                    "dynamic_shift": dynamic_cal - fixed_cal,
                    "weighted_noise": _wavg(noise, dw),
                    "weighted_spread": _wavg(np.abs(adjusted - dynamic_cal[:, None]), dw),
                    "trust": _wavg(conf_t, dw),
                    "d8_mae": _wavg(rmae, dw),
                    "d8_drift": _wavg(anomaly, dw),
                    "max_weight": np.where(has_tp06, dw.max(axis=1), np.nan),
                    "gfs_weight": dw[:, 2],
                    "ifs_weight": dw[:, 0],
                    "n_products": avail_t.sum(axis=1).astype(np.float64),
                }
            )
            exist_df = q.iloc[exist_idx].copy()
            exist_df["station_regime"] = station_regime[exist_idx]
            exist_df["n_hist_unique_days"] = n_hist_days[exist_idx]
            pred_d100[exist_idx] = self.predict_d100_strict(
                exist_df,
                d100_all.iloc[exist_idx],
                dynamic_cal[exist_idx],
            )

        # 4. v04_legacy (with FIXED non-00Z solar hour angle!)
        pred_v04 = self._predict_v04(q, raw_t, avail_t, bias_t, stdev_t, n_t, locked_q)

        return {
            "adapt_lapse": pred_adapt,
            "fixed_cal": fixed_cal,
            "tp06_d100": pred_d100,
            "v04_legacy": pred_v04,
            "n_hist_unique_days": n_hist_days,
            "station_regime": station_regime,
        }

    def _predict_v04(
        self,
        q: pd.DataFrame,
        raw_t: np.ndarray,
        avail_t: np.ndarray,
        bias_120: np.ndarray,
        stdev_120: np.ndarray,
        n_120: np.ndarray,
        locked_q: np.ndarray,
    ) -> np.ndarray:
        n_q = len(q)
        out = np.full(n_q, np.nan, dtype=np.float64)
        if not self._v04_states or n_q == 0:
            return out
        elig = avail_t.sum(axis=1) >= 3
        if not np.any(elig):
            return out

        sub = q.iloc[np.flatnonzero(elig)]
        lat = pd.to_numeric(sub["latitude"], errors="coerce").fillna(32.0).to_numpy(dtype=np.float64)
        lon = pd.to_numeric(sub["longitude"], errors="coerce").fillna(95.0).to_numpy(dtype=np.float64)
        sol = compute_v04_solar_geometry(sub["forecast_valid_time"], lat, lon)
        az = sol["az_rad"]
        sun_deg = sol["sun_deg"]
        ray = np.rint(np.rad2deg(az) / 10.0).astype(int) % 36

        n_s = len(sub)
        if all(c in sub.columns for c in HORIZON_COLS_36):
            h_mat = sub[list(HORIZON_COLS_36)].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            horizon = h_mat[np.arange(n_s), ray]
            horizon_e = h_mat[:, 9]
        else:
            horizon = np.zeros(n_s, dtype=np.float64)
            horizon_e = np.zeros(n_s, dtype=np.float64)

        blocked = (sun_deg <= np.maximum(0.0, horizon)).astype(np.float64)
        east = pd.to_numeric(sub.get("eastness_point", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        north = pd.to_numeric(sub.get("northness_point", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        east_solar = east * np.sin(az) + north * np.cos(az)

        w_raw = pd.to_numeric(sub.get("fc_wind_ms", np.nan), errors="coerce")
        c_raw = pd.to_numeric(sub.get("fc_cloud_pct", np.nan), errors="coerce")
        r_raw = pd.to_numeric(sub.get("fc_rh_pct", np.nan), errors="coerce")
        miss = (w_raw.isna() | c_raw.isna() | r_raw.isna()).to_numpy(dtype=np.float64)

        wind = w_raw.fillna(3.0).clip(0.0, 25.0).to_numpy(dtype=np.float64)
        clear = 1.0 - c_raw.fillna(50.0).clip(0.0, 100.0).to_numpy(dtype=np.float64) / 100.0
        dry = 1.0 - r_raw.fillna(65.0).clip(0.0, 100.0).to_numpy(dtype=np.float64) / 100.0
        stable = clear * np.exp(-wind / 3.0)

        tpi1 = pd.to_numeric(sub.get("d6_tpi_1km", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        tpi5 = pd.to_numeric(sub.get("d6_tpi_5km", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        tpi20 = pd.to_numeric(sub.get("d6_tpi_25km", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        relief5 = pd.to_numeric(sub.get("d6_relief_5km", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        depth5 = pd.to_numeric(sub.get("d6_valley_depth_5km_m", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        svf = pd.to_numeric(sub.get("d6_svf", 0.90), errors="coerce").fillna(0.90).to_numpy(dtype=np.float64)

        depth = np.clip(depth5 / 700.0, 0.0, 2.0)
        valley = np.clip(-tpi5 / 350.0, 0.0, 2.0)
        hill = np.clip(tpi5 / 350.0, 0.0, 2.0)

        geom = np.clip(
            np.column_stack(
                [tpi1 / 150.0, tpi5 / 350.0, tpi20 / 600.0, relief5 / 1500.0, depth, (1.0 - svf) * 6.0, east, north, horizon_e / 25.0]
            ),
            -2.0,
            2.0,
        ).astype(np.float32)
        shadow = blocked * clear * (sun_deg > 0.0)
        phys = np.column_stack(
            [
                valley * stable,
                stable * depth,
                stable * depth * dry,
                stable * (1.0 - svf) * 6.0,
                shadow * depth,
                shadow,
                stable * hill,
                stable * valley * blocked,
                east_solar * clear * (1.0 - blocked),
                stable * tpi20 / 500.0,
                clear * depth * (1.0 - blocked),
                np.minimum(1.0, wind / 8.0) * tpi1 / 200.0,
            ]
        )
        phys[miss.astype(bool)] = 0.0
        phys = np.clip(phys, -2.0, 2.0).astype(np.float32)

        doy = to_utc_ns(sub["forecast_valid_time"]).dt.day_of_year.to_numpy(dtype=np.float64)
        phase = doy * 2.0 * np.pi / 365.0
        lead = pd.to_numeric(sub["forecast_lead_hours"], errors="coerce").fillna(48.0).to_numpy(dtype=np.float64)
        ctx = np.clip(
            np.column_stack(
                [np.ones(n_s), (lead - 48.0) / 24.0, np.sin(phase), np.cos(phase), (wind - 3.0) / 4.0, clear - 0.5, dry - 0.4, miss, sun_deg / 25.0, stable]
            ),
            -2.0,
            2.0,
        ).astype(np.float32)
        alt = pd.to_numeric(sub["station_elev_m"], errors="coerce").fillna(3600.0).to_numpy(dtype=np.float32)
        c_vec = np.c_[ctx, geom, ((alt - 3600.0) / 900.0).astype(np.float32)].astype(np.float32)

        raw = np.nan_to_num(raw_t[elig], nan=0.0).astype(np.float32)
        active = avail_t[elig].astype(np.float32)
        lk = locked_q[elig]
        # Panel04 sign convention: b = obs - fc = -bias_120
        b_raw = np.where((n_120[elig] >= 10) & (~lk[:, None]), -bias_120[elig], np.nan)
        ok = np.isfinite(b_raw).astype(np.float32)
        b = np.nan_to_num(b_raw, nan=0.0).astype(np.float32)
        s = np.nan_to_num(np.where(ok > 0, stdev_120[elig], np.nan), nan=2.6).astype(np.float32)
        n_arr = np.where(~lk[:, None], np.minimum(60.0, n_120[elig]), 0.0).astype(np.float32)
        age = np.where(ok > 0, 15.0, 60.0).astype(np.float32)
        dr = np.zeros_like(b, dtype=np.float32)

        def _silu(x: np.ndarray) -> np.ndarray:
            return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

        def _sigmoid(x: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

        def _softmax_last(x: np.ndarray) -> np.ndarray:
            m = np.max(x, axis=-1, keepdims=True)
            e = np.exp(x - m)
            return e / np.sum(e, axis=-1, keepdims=True)

        def _lin(x: np.ndarray, w: np.ndarray, bv: np.ndarray | None = None) -> np.ndarray:
            y = x @ w.T
            return y if bv is None else (y + bv)

        def _mlp(x: np.ndarray, st: Mapping[str, np.ndarray], pref: str, has_bias: bool = True) -> np.ndarray:
            lids = sorted({int(k.split(".")[1]) for k in st if k.startswith(pref + ".") and k.endswith(".weight")})
            h_cur = x
            for i_l, lid in enumerate(lids):
                h_cur = _lin(h_cur, st[f"{pref}.{lid}.weight"], st.get(f"{pref}.{lid}.bias") if has_bias else None)
                if i_l < len(lids) - 1:
                    h_cur = _silu(h_cur)
            return h_cur

        count = active.sum(axis=1, keepdims=True)
        mean_raw = (raw * active).sum(axis=1, keepdims=True) / count
        dif = raw - mean_raw
        spread = np.sqrt(np.maximum(((dif * dif) * active).sum(axis=1, keepdims=True) / count, 0.01))
        rel = -np.log1p(s * s) - (1.0 - ok) * np.float32(0.69314718)
        n_m = len(TP06_MODEL_ORDER)

        seed_preds: list[np.ndarray] = []
        for st in self._v04_states:
            g = np.stack(
                [
                    n_arr / 60.0,
                    age / 30.0,
                    s / 3.0,
                    dr / 2.0,
                    np.abs(dr) / 2.0,
                    b / 3.0,
                    np.abs(b) / 3.0,
                    dif / 4.0,
                    np.abs(dif + b) / 4.0,
                    np.broadcast_to(spread / 3.0, raw.shape),
                    np.broadcast_to(c_vec[:, 9:10], raw.shape),
                    np.broadcast_to(c_vec[:, 1:2], raw.shape),
                ],
                axis=-1,
            )
            alpha = _sigmoid(1.38 + _mlp(np.clip(g, -3.0, 3.0), st, "conf").squeeze(-1)) * ok
            val = raw + alpha * b
            val_mean = (val * active).sum(axis=1, keepdims=True) / count
            logits = st["logprior"][None, :] + rel * (alpha + (1.0 - ok))
            u = np.stack(
                [dif / 4.0, (val - val_mean) / 3.0, b / 3.0, s / 3.0, dr / 2.0, n_arr / 60.0, age / 30.0, ok, alpha],
                axis=-1,
            )
            idcode = np.broadcast_to(st["idcode"][None, :, :], (len(raw), n_m, 8))
            e_in = np.concatenate([np.clip(u, -3.0, 3.0), idcode], axis=2)
            e = _silu(
                _lin(
                    _silu(_lin(e_in, st["encoder.0.weight"], st["encoder.0.bias"])),
                    st["encoder.2.weight"],
                    st["encoder.2.bias"],
                )
            )
            pool = (e * active[:, :, None]).sum(axis=1) / count
            ctx_all = np.concatenate([c_vec, mean_raw / 15.0, spread / 3.0, count / 11.0, pool], axis=1)
            e_cat = np.concatenate([e, np.broadcast_to(ctx_all[:, None, :], (len(raw), n_m, ctx_all.shape[1]))], axis=2)
            gate = 1.4 * np.tanh(_mlp(e_cat, st, "score").squeeze(-1))
            logits = logits + gate
            w = _softmax_last(np.where(active == 0.0, -1e6, logits))
            r = 1.5 * np.tanh(_mlp(phys, st, "res", has_bias=False).squeeze(-1) / 1.5)
            seed_preds.append(((w * val).sum(axis=1) + r).astype(np.float64))

        out[elig] = 0.5 * (seed_preds[0] + seed_preds[1])
        return out
