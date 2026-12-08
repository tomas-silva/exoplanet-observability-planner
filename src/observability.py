from __future__ import annotations

import time
from typing import Any

from astropy.coordinates import EarthLocation, get_sun
from astropy.time import Time
import astropy.units as u
from astroplan import Observer
import numpy as np
import pandas as pd
from pathlib import Path
from astropy.time import Time
import astropy.units as u

from src.physics import (
    analytic_eclipse_duration,
    build_radvel_model,
    build_sky_coord,
    compute_analytic_transit_duration_with_diagnostics,
    compute_berv_kms,
    compute_rv_semiamplitude_ms,
    mean_anomaly_from_true,
    resolve_conjunction_epoch,
    resolve_transit_duration_hours,
    true_anomaly_from_mean,
)

FALLBACK_DEFAULTS: dict[str, tuple[str, float, str]] = {
    "pl_orbeccen": ("ecc", 0.0, "Assumed circular orbit (pl_orbeccen missing -> ecc = 0.0)"),
    "pl_orblper": ("omega_deg", 0.0, "Assumed argument of periastron omega = 0.0 deg (pl_orblper missing)"),
    "pl_orbincl": ("inc_deg", 90.0, "Assumed edge-on inclination i = 90.0 deg (pl_orbincl missing)"),
    "st_radv": ("sys_rv_kms", 0.0, "Assumed systemic RV = 0.0 km/s (st_radv missing)"),
    "st_vsin": ("vsin_i_kms", 0.0, "Assumed projected rotation vsin(i) = 0.0 km/s (st_vsin missing)"),
}


def resolve_fallback_assumptions(target_info: pd.Series) -> dict[str, Any]:
    """Extract allowed fallback parameters and record explicit warnings when catalog values are NaN."""
    warnings_list: list[str] = []
    fallback_map: dict[str, float] = {}
    values: dict[str, float] = {}

    for col, (key, default_val, msg) in FALLBACK_DEFAULTS.items():
        raw_val = target_info.get(col, np.nan)
        if pd.isna(raw_val):
            values[key] = float(default_val)
            fallback_map[key] = float(default_val)
            warnings_list.append(msg)
        else:
            values[key] = float(raw_val)

    return {
        "ecc": values["ecc"],
        "omega_deg": values["omega_deg"],
        "inc_deg": values["inc_deg"],
        "sys_rv_kms": values["sys_rv_kms"],
        "vsin_i_kms": values["vsin_i_kms"],
        "has_warning": len(warnings_list) > 0,
        "warnings": warnings_list,
        "fallback_values": fallback_map,
    }


def create_observer(observatory_name: str, timezone: str = "utc") -> tuple[Observer, EarthLocation]:
    """Instantiate an `astroplan.Observer` and `EarthLocation` for `observatory_name`."""
    observer = Observer.at_site(observatory_name, timezone=timezone)
    location = EarthLocation.of_site(observatory_name)
    return observer, location


def _airmass_mask_and_peak(
    altaz_coord: Any,
    min_airmass: float | None,
    max_airmass: float | None,
) -> tuple[np.ndarray, bool]:
    """Return `(valid_mask, reached_min_airmass)` for an `AltAz` coordinate array."""
    above_horizon = altaz_coord.alt > (0.0 * u.deg)
    secz = np.asarray(altaz_coord.secz, dtype=float)
    valid = above_horizon & np.isfinite(secz)

    if max_airmass is not None:
        valid = valid & (secz <= float(max_airmass))

    if min_airmass is not None:
        reached_min = bool(np.any(above_horizon & np.isfinite(secz) & (secz <= float(min_airmass))))
    else:
        reached_min = True

    return valid, reached_min


def compute_orbital_phases(
    times: Time,
    t0_conjunction_jd: float,
    period_days: float,
    ecc: float,
    omega_deg: float,
) -> np.ndarray:
    """Compute orbital phases in `[0, 1)` where `0.0` is inferior conjunction / transit."""
    omega_rad = np.radians(omega_deg)
    m_conj = float(mean_anomaly_from_true(np.pi / 2.0 - omega_rad, ecc))

    t_jd = np.asarray(times.jd, dtype=float)
    mean_anom_t = (m_conj + 2.0 * np.pi * (t_jd - float(t0_conjunction_jd)) / float(period_days)) % (2.0 * np.pi)
    f_t = true_anomaly_from_mean(mean_anom_t, ecc)
    return ((f_t + omega_rad - np.pi / 2.0) % (2.0 * np.pi)) / (2.0 * np.pi)


def _phase_in_window(phases: np.ndarray, phase_min: float, phase_max: float) -> np.ndarray:
    """Return boolean mask for phases inside `[phase_min, phase_max]`, supporting wrap-around."""
    p = np.mod(np.asarray(phases, dtype=float), 1.0)
    if phase_min <= phase_max:
        return (p >= phase_min) & (p <= phase_max)
    return (p >= phase_min) | (p <= phase_max)


def _phase_span(phases: np.ndarray) -> float:
    """Compute wrapped orbital phase span (in cycles, `0.0` to `1.0`) covered by `phases`."""
    arr = np.mod(np.asarray(phases, dtype=float), 1.0)
    if arr.size <= 1:
        return 0.0
    sorted_p = np.sort(arr)
    gaps = np.diff(sorted_p)
    wrap_gap = (1.0 - sorted_p[-1]) + sorted_p[0]
    largest_gap = float(max(np.max(gaps), wrap_gap))
    return max(0.0, 1.0 - largest_gap)


def _find_true_blocks(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive `(start_idx, end_idx)` index pairs for contiguous `True` runs in `mask`."""
    bool_mask = np.asarray(mask, dtype=bool)
    if bool_mask.size == 0 or not np.any(bool_mask):
        return []
    padded = np.concatenate(([False], bool_mask, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _planet_rv_model_kms(
    times: Time,
    target_info: pd.Series,
    t0_conjunction_jd: float,
    ecc: float,
    omega_deg: float,
    inc_deg: float,
) -> np.ndarray:
    """Evaluate planet orbital radial velocity in km/s relative to systemic RV."""
    m_planet = float(target_info["pl_bmassj"]) * u.M_jup
    m_star = float(target_info["st_mass"]) * u.M_sun
    period_days = float(target_info["pl_orbper"])
    period_q = period_days * u.day

    k_star_ms = compute_rv_semiamplitude_ms(
        m_planet=m_planet,
        m_star=m_star,
        period=period_q,
        inclination=np.radians(inc_deg) * u.rad,
        ecc=ecc,
        include_ecc_factor=True,
    ).to_value(u.m / u.s)

    k_planet_ms = -k_star_ms * (float(m_star.to_value(u.M_jup)) / float(m_planet.to_value(u.M_jup)))
    rv_model = build_radvel_model(
        k_ms=k_planet_ms,
        period_days=period_days,
        ecc=ecc,
        omega_deg=omega_deg,
        tc_jd=t0_conjunction_jd,
    )
    jd_arr = np.asarray(times.jd, dtype=float)
    return np.asarray(rv_model(jd_arr), dtype=float) / 1000.0


def evaluate_transit_observability(
    target_info: pd.Series,
    observer: Observer,
    location: EarthLocation,
    start_time: Time,
    end_time: Time,
    min_airmass: float | None,
    max_airmass: float | None,
    sun_limit: u.Quantity,
    phase_min: float | None,
    phase_max: float | None,
    phase_range_min: float,
    min_obs_duration: u.Quantity,
    max_obs_duration: u.Quantity | None,
    manual_overrides: dict[str, Any] | None,
    allow_partial_transits: bool = True,
) -> dict[str, Any]:
    """Evaluate observable transits in `[start_time, end_time]` for a single target."""
    target_name = str(target_info["pl_name"])
    coord = build_sky_coord(target_info["ra"], target_info["dec"])
    assumptions = resolve_fallback_assumptions(target_info)
    warnings_list = list(assumptions["warnings"])
    fallback_map = dict(assumptions["fallback_values"])

    t0_jd, epoch_source = resolve_conjunction_epoch(target_info, verbose=False)
    if t0_jd is None:
        return {
            "target": target_name,
            "observable": False,
            "reason": "missing_conjunction_epoch",
            "epoch_source": epoch_source,
            "duration_source": "none",
            "transit_duration_hours": np.nan,
            "analytic_calc_attempted": False,
            "analytic_calc_status": "not_attempted_missing_epoch",
            "computed_duration_hours": np.nan,
            "analytic_calc_detail": "",
            "observable_midtimes": [],
            **assumptions,
        }

    duration_source = "archive_or_override"
    calc_diag: dict[str, Any] = {
        "attempted": False,
        "status": "not_needed_archive_or_override",
        "computed_value_hours": np.nan,
        "detail": "",
    }
    try:
        dur_hours = resolve_transit_duration_hours(
            target_info=target_info,
            target_name=target_name,
            manual_overrides=manual_overrides,
        )
    except ValueError:
        computed_dur, calc_diag = compute_analytic_transit_duration_with_diagnostics(target_info)
        if computed_dur is None:
            return {
                "target": target_name,
                "observable": False,
                "reason": "missing_pl_trandur_and_uncomputable",
                "epoch_source": epoch_source,
                "duration_source": "none",
                "transit_duration_hours": np.nan,
                "analytic_calc_attempted": calc_diag["attempted"],
                "analytic_calc_status": calc_diag["status"],
                "computed_duration_hours": calc_diag["computed_value_hours"],
                "analytic_calc_detail": calc_diag["detail"],
                "observable_midtimes": [],
                **assumptions,
            }
        dur_hours = computed_dur
        duration_source = "computed_analytic"
        fallback_map["transit_duration_hours"] = float(dur_hours)
        warnings_list.append(
            f"Computed analytic transit duration T14 = {dur_hours:.3f} h ({calc_diag['detail']})"
        )

    assumptions_updated = {
        **assumptions,
        "has_warning": len(warnings_list) > 0,
        "warnings": warnings_list,
        "fallback_values": fallback_map,
    }

    period_days = float(target_info["pl_orbper"])
    half_dur_days = (dur_hours * u.hour / 2.0).to_value(u.day)

    ecc = assumptions["ecc"]
    omega_deg = assumptions["omega_deg"]
    inc_deg = assumptions["inc_deg"]
    sys_rv = assumptions["sys_rv_kms"]

    min_n = int(np.floor((float(start_time.jd) - t0_jd) / period_days)) - 1
    max_n = int(np.ceil((float(end_time.jd) - t0_jd) / period_days)) + 1

    observable_midtimes: list[dict[str, Any]] = []
    for n_idx in range(min_n, max_n + 1):
        t_mid_jd = t0_jd + n_idx * period_days
        t_mid_actual = Time(t_mid_jd, format="jd", scale="utc")
        t_start = Time(t_mid_jd - half_dur_days, format="jd", scale="utc")
        t_end = Time(t_mid_jd + half_dur_days, format="jd", scale="utc")

        if t_end < start_time or t_start > end_time:
            continue

        outside_search_window = (float(t_start.jd) < float(start_time.jd)) or (float(t_end.jd) > float(end_time.jd))
        if outside_search_window and not allow_partial_transits:
            continue

        win_start_jd = max(float(t_start.jd), float(start_time.jd))
        win_end_jd = min(float(t_end.jd), float(end_time.jd))
        if win_end_jd <= win_start_jd:
            continue

        grid = Time(
            np.linspace(win_start_jd, win_end_jd, 150),
            format="jd",
            scale="utc",
        )
        altaz = observer.altaz(grid, coord)
        sun_alt = get_sun(grid).transform_to(altaz.frame).alt

        above_horizon = altaz.alt > (0.0 * u.deg)
        secz = np.asarray(altaz.secz, dtype=float)
        am_mask = above_horizon & np.isfinite(secz)
        if max_airmass is not None:
            am_mask = am_mask & (secz <= float(max_airmass))

        dark_mask = sun_alt <= sun_limit

        if not allow_partial_transits:
            if not bool(np.all(am_mask)) or not bool(np.all(dark_mask)):
                continue

        vis_mask = am_mask & dark_mask
        if phase_min is not None and phase_max is not None:
            grid_phases = compute_orbital_phases(grid, t0_jd, period_days, ecc, omega_deg)
            vis_mask = vis_mask & _phase_in_window(grid_phases, float(phase_min), float(phase_max))

        if not np.any(vis_mask):
            continue

        if min_airmass is not None:
            vis_secz = secz[vis_mask]
            vis_alt = altaz.alt[vis_mask]
            reached_min = bool(
                np.any((vis_alt > (0.0 * u.deg)) & np.isfinite(vis_secz) & (vis_secz <= float(min_airmass)))
            )
            if not reached_min:
                continue

        obs_times = grid[vis_mask]
        dur_q = (obs_times[-1] - obs_times[0]).to(u.hour) if len(obs_times) > 1 else (0.0 * u.hour)
        if dur_q < min_obs_duration:
            continue
        if max_obs_duration is not None and dur_q > max_obs_duration:
            continue

        obs_phases = compute_orbital_phases(obs_times, t0_jd, period_days, ecc, omega_deg)
        if phase_range_min > 0.0 and _phase_span(obs_phases) < float(phase_range_min):
            continue

        rv_planet = _planet_rv_model_kms(obs_times, target_info, t0_jd, ecc, omega_deg, inc_deg)
        berv = compute_berv_kms(obs_times, coord, location)
        rv_total = sys_rv + rv_planet - berv
        delta_rv_kms = float(np.max(rv_total) - np.min(rv_total)) if rv_total.size > 0 else 0.0

        mid_time = obs_times[0] + (obs_times[-1] - obs_times[0]) / 2.0
        obs_secz = secz[vis_mask]
        is_partial = bool(
            outside_search_window
            or (not bool(np.all(dark_mask)))
            or (not bool(np.all(am_mask)))
        )
        observable_midtimes.append(
            {
                "cycle": n_idx,
                "transit_mid_utc": t_mid_actual.isot,
                "full_transit_start_utc": t_start.isot,
                "full_transit_end_utc": t_end.isot,
                "mid_utc": mid_time.isot,
                "start_utc": obs_times[0].isot,
                "end_utc": obs_times[-1].isot,
                "t_mid_jd": float(mid_time.jd),
                "duration_hours": float(dur_q.to_value(u.hour)),
                "is_partial_transit": is_partial,
                "min_alt_deg": float(np.min(altaz.alt[vis_mask]).to_value(u.deg)),
                "max_alt_deg": float(np.max(altaz.alt[vis_mask]).to_value(u.deg)),
                "start_airmass": float(obs_secz[0]),
                "end_airmass": float(obs_secz[-1]),
                "min_airmass": float(np.min(obs_secz)),
                "max_airmass": float(np.max(obs_secz)),
                "delta_rv_kms": delta_rv_kms,
            }
        )

    max_drv = max((m["delta_rv_kms"] for m in observable_midtimes), default=0.0)
    total_hours = sum((m["duration_hours"] for m in observable_midtimes), 0.0)
    return {
        "target": target_name,
        "observable": len(observable_midtimes) > 0,
        "reason": "" if len(observable_midtimes) > 0 else "no_observable_windows",
        "epoch_source": epoch_source,
        "duration_source": duration_source,
        "transit_duration_hours": float(dur_hours),
        "analytic_calc_attempted": calc_diag["attempted"],
        "analytic_calc_status": calc_diag["status"],
        "computed_duration_hours": calc_diag["computed_value_hours"],
        "analytic_calc_detail": calc_diag["detail"],
        "n_windows": len(observable_midtimes),
        "total_duration_hours": total_hours,
        "max_delta_rv_kms": max_drv,
        "observable_midtimes": observable_midtimes,
        **assumptions_updated,
    }

def evaluate_emission_observability(
    target_info: pd.Series,
    observer: Observer,
    location: EarthLocation,
    start_time: Time,
    end_time: Time,
    time_grid_steps: int,
    min_airmass: float | None,
    max_airmass: float | None,
    sun_limit: u.Quantity,
    phase_min: float,
    phase_max: float,
    phase_range_min: float,
    min_obs_duration: u.Quantity,
    max_obs_duration: u.Quantity,
) -> dict[str, Any]:
    """Evaluate observable phase / emission midtimes across `[start_time, end_time]`."""
    target_name = str(target_info["pl_name"])
    coord = build_sky_coord(target_info["ra"], target_info["dec"])
    assumptions = resolve_fallback_assumptions(target_info)

    t0_jd, epoch_source = resolve_conjunction_epoch(target_info, verbose=False)
    if t0_jd is None:
        return {
            "target": target_name,
            "observable": False,
            "reason": "missing_conjunction_epoch",
            "epoch_source": epoch_source,
            "observable_midtimes": [],
            **assumptions,
        }

    period_days = float(target_info["pl_orbper"])
    ecc = assumptions["ecc"]
    omega_deg = assumptions["omega_deg"]
    inc_deg = assumptions["inc_deg"]
    sys_rv = assumptions["sys_rv_kms"]

    grid = Time(
        np.linspace(float(start_time.jd), float(end_time.jd), int(time_grid_steps)),
        format="jd",
        scale="utc",
    )
    altaz = observer.altaz(grid, coord)
    sun_alt = get_sun(grid).transform_to(altaz.frame).alt
    phases = compute_orbital_phases(grid, t0_jd, period_days, ecc, omega_deg)

    am_mask, _ = _airmass_mask_and_peak(altaz, min_airmass, max_airmass)
    obs_mask = (
        am_mask
        & (sun_alt <= sun_limit)
        & _phase_in_window(phases, float(phase_min), float(phase_max))
    )

    blocks = _find_true_blocks(obs_mask)
    max_dur_days = max_obs_duration.to_value(u.day)
    min_dur_days = min_obs_duration.to_value(u.day)

    observable_midtimes: list[dict[str, Any]] = []
    for s_idx, e_idx in blocks:
        if min_airmass is not None:
            block_altaz = altaz[s_idx : e_idx + 1]
            block_secz = np.asarray(block_altaz.secz, dtype=float)
            reached_min = bool(
                np.any(
                    (block_altaz.alt > (0.0 * u.deg))
                    & np.isfinite(block_secz)
                    & (block_secz <= float(min_airmass))
                )
            )
            if not reached_min:
                continue

        t_s = grid[s_idx]
        t_e = grid[e_idx]
        dur_days = float(t_e.jd - t_s.jd)

        if dur_days > max_dur_days:
            mid_jd = 0.5 * (float(t_s.jd) + float(t_e.jd))
            trim_start = Time(mid_jd - 0.5 * max_dur_days, format="jd", scale="utc")
            trim_end = Time(mid_jd + 0.5 * max_dur_days, format="jd", scale="utc")
            sub_mask = obs_mask & (grid.jd >= trim_start.jd) & (grid.jd <= trim_end.jd)
            sub_indices = np.flatnonzero(sub_mask)
            if sub_indices.size == 0:
                continue
            s_idx, e_idx = int(sub_indices[0]), int(sub_indices[-1])
            t_s, t_e = grid[s_idx], grid[e_idx]
            dur_days = float(t_e.jd - t_s.jd)

        if dur_days < min_dur_days:
            continue

        win_phases = phases[s_idx : e_idx + 1]
        if phase_range_min > 0.0 and _phase_span(win_phases) < float(phase_range_min):
            continue

        win_times = grid[s_idx : e_idx + 1]
        rv_planet = _planet_rv_model_kms(win_times, target_info, t0_jd, ecc, omega_deg, inc_deg)
        berv = compute_berv_kms(win_times, coord, location)
        rv_total = sys_rv + rv_planet - berv
        delta_rv_kms = float(np.max(rv_total) - np.min(rv_total)) if rv_total.size > 0 else 0.0

        mid_time = t_s + (t_e - t_s) / 2.0
        win_secz = np.asarray(altaz.secz, dtype=float)[s_idx : e_idx + 1]
        observable_midtimes.append(
            {
                "mid_utc": mid_time.isot,
                "start_utc": t_s.isot,
                "end_utc": t_e.isot,
                "t_mid_jd": float(mid_time.jd),
                "duration_hours": float((dur_days * u.day).to_value(u.hour)),
                "phase_start": float(win_phases[0]),
                "phase_end": float(win_phases[-1]),
                "phase_span": float(_phase_span(win_phases)),
                "min_alt_deg": float(np.min(altaz.alt[s_idx : e_idx + 1]).to_value(u.deg)),
                "max_alt_deg": float(np.max(altaz.alt[s_idx : e_idx + 1]).to_value(u.deg)),
                "start_airmass": float(win_secz[0]),
                "end_airmass": float(win_secz[-1]),
                "min_airmass": float(np.min(win_secz)),
                "max_airmass": float(np.max(win_secz)),
                "delta_rv_kms": delta_rv_kms,
            }
        )

    dur_14 = analytic_eclipse_duration(target_info, contacts="14")
    dur_23 = analytic_eclipse_duration(target_info, contacts="23")
    max_drv = max((m["delta_rv_kms"] for m in observable_midtimes), default=0.0)
    total_hours = sum((m["duration_hours"] for m in observable_midtimes), 0.0)

    return {
        "target": target_name,
        "observable": len(observable_midtimes) > 0,
        "reason": "" if len(observable_midtimes) > 0 else "no_observable_windows",
        "epoch_source": epoch_source,
        "analytic_eclipse_dur_14_hours": float(dur_14.to_value(u.hour)) if dur_14 is not None else np.nan,
        "analytic_eclipse_dur_23_hours": float(dur_23.to_value(u.hour)) if dur_23 is not None else np.nan,
        "n_windows": len(observable_midtimes),
        "total_duration_hours": total_hours,
        "max_delta_rv_kms": max_drv,
        "observable_midtimes": observable_midtimes,
        **assumptions,
    }


def run_observability_scan(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Run transit or emission observability across all rows in `df` using parameters from `cfg`."""
    obs_cfg = cfg["observability"]
    time_cfg = cfg["time_window"]
    arch_cfg = cfg["archive"]

    observer, location = create_observer(
        observatory_name=cfg["observatory"]["name"],
        timezone=cfg["observatory"].get("timezone", "utc"),
    )

    mode = obs_cfg["mode"]
    transit_cfg = obs_cfg["transit"]
    emission_cfg = obs_cfg["emission"]

    total_targets = len(df)
    print(f"[SCAN] Starting {mode} observability scan for {total_targets} candidate target(s)...", flush=True)

    records: list[dict[str, Any]] = []
    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        t_start_perf = time.perf_counter()
        target_name = str(row.get("pl_name", f"row_{idx}"))
        print(f"[SCAN] ({idx}/{total_targets}) Checking {target_name}...", flush=True)

        if mode == "transit":
            res = evaluate_transit_observability(
                target_info=row,
                observer=observer,
                location=location,
                start_time=time_cfg["start_time"],
                end_time=time_cfg["end_time"],
                min_airmass=obs_cfg.get("min_airmass"),
                max_airmass=obs_cfg.get("max_airmass"),
                sun_limit=obs_cfg["sun_limit"],
                phase_min=transit_cfg["phase_min"],
                phase_max=transit_cfg["phase_max"],
                phase_range_min=float(transit_cfg["phase_range_min"]),
                min_obs_duration=transit_cfg["min_obs_duration"],
                max_obs_duration=transit_cfg["max_obs_duration"],
                manual_overrides=arch_cfg.get("manual_overrides"),
                allow_partial_transits=bool(transit_cfg.get("allow_partial_transits", True)),
            )
        else:
            res = evaluate_emission_observability(
                target_info=row,
                observer=observer,
                location=location,
                start_time=time_cfg["start_time"],
                end_time=time_cfg["end_time"],
                time_grid_steps=int(obs_cfg["time_grid_steps"]),
                min_airmass=obs_cfg.get("min_airmass"),
                max_airmass=obs_cfg.get("max_airmass"),
                sun_limit=obs_cfg["sun_limit"],
                phase_min=float(emission_cfg["phase_min"]),
                phase_max=float(emission_cfg["phase_max"]),
                phase_range_min=float(emission_cfg["phase_range_min"]),
                min_obs_duration=emission_cfg["min_obs_duration"],
                max_obs_duration=emission_cfg["max_obs_duration"],
            )

        elapsed = time.perf_counter() - t_start_perf
        status_msg = (
            f"observable={res['observable']}, windows={res.get('n_windows', 0)}, "
            f"max_dRV={res.get('max_delta_rv_kms', 0.0):.2f} km/s, "
            f"dur_src={res.get('duration_source', 'n/a')}, warnings={len(res.get('warnings', []))}, "
            f"reason={res.get('reason') or 'ok'} ({elapsed:.2f}s)"
        )
        print(f"[SCAN] ({idx}/{total_targets}) {target_name}: {status_msg}", flush=True)

        merged_row = row.to_dict()
        merged_row.update(
            {
                "observable": res["observable"],
                "has_warning": res["has_warning"],
                "warnings": res["warnings"],
                "fallback_values": res["fallback_values"],
                "skip_reason": res.get("reason", ""),
                "epoch_source": res.get("epoch_source", ""),
                "duration_source": res.get("duration_source", ""),
                "transit_duration_hours": res.get("transit_duration_hours", np.nan),
                "analytic_calc_attempted": res.get("analytic_calc_attempted", False),
                "analytic_calc_status": res.get("analytic_calc_status", ""),
                "computed_duration_hours": res.get("computed_duration_hours", np.nan),
                "analytic_calc_detail": res.get("analytic_calc_detail", ""),
                "n_windows": res.get("n_windows", 0),
                "total_obs_duration_hours": res.get("total_duration_hours", 0.0),
                "max_delta_rv_kms": res.get("max_delta_rv_kms", 0.0),
                "observable_midtimes": res.get("observable_midtimes", []),
            }
        )
        if "analytic_eclipse_dur_14_hours" in res:
            merged_row["analytic_eclipse_dur_14_hours"] = res["analytic_eclipse_dur_14_hours"]
        if "analytic_eclipse_dur_23_hours" in res:
            merged_row["analytic_eclipse_dur_23_hours"] = res["analytic_eclipse_dur_23_hours"]
        records.append(merged_row)

    print(f"[SCAN] Finished scanning {total_targets} target(s).", flush=True)
    return pd.DataFrame(records)


def format_valid_window_line(
    target_name: str,
    entry: dict,
    t0_conj_jd: float,
    period_days: float,
) -> str:
    t0_time = Time(t0_conj_jd, format="jd", scale="utc")
    t_start = Time(entry["start_utc"], scale="utc")
    t_end = Time(entry["end_utc"], scale="utc")

    p_start = (((t_start - t0_time).to_value(u.day)) / period_days) % 1.0
    p_end = (((t_end - t0_time).to_value(u.day)) / period_days) % 1.0

    start_str = t_start.iso
    end_str = t_end.iso
    dur_h = float(entry["duration_hours"])
    am_start = float(entry["start_airmass"])
    am_end = float(entry["end_airmass"])

    return (
        f"[VALID WINDOW] {target_name}: {start_str} → {end_str}, "
        f"duration: {dur_h:.2f} h, airmass: {am_start:.2f} → {am_end:.2f}, "
        f"phase: {p_start:.3f} → {p_end:.3f}"
    )


def save_target_valid_windows(
    out_txt_path: Path,
    target_name: str,
    entries: list[dict],
    t0_conj_jd: float,
    period_days: float,
) -> Path:
    out_txt_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        format_valid_window_line(target_name, entry, t0_conj_jd, period_days)
        for entry in entries
    ]
    out_txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_txt_path