from __future__ import annotations

from typing import Any

from astropy import constants as c
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
import astropy.units as u
import numpy as np
import pandas as pd
import radvel
import math

from src.data_loader import normalize_target_name


def build_sky_coord(ra: Any, dec: Any) -> SkyCoord:
    """Build a `SkyCoord` from right ascension and declination values."""
    if isinstance(ra, str) and isinstance(dec, str):
        try:
            return SkyCoord(f"{ra} {dec}", unit=(u.hourangle, u.deg))
        except Exception:
            pass
    return SkyCoord(ra=float(ra) * u.deg, dec=float(dec) * u.deg)


def compute_berv_kms(
    times: Time,
    coord: SkyCoord,
    observatory: EarthLocation,
) -> np.ndarray:
    """Compute Barycentric Earth Radial Velocity (BERV) in km/s for one or more times."""
    if times.isscalar:
        barycorr = coord.radial_velocity_correction(obstime=times, location=observatory).to(u.km / u.s)
        return np.array([float(barycorr.value)], dtype=float)

    values = [
        float(coord.radial_velocity_correction(obstime=t, location=observatory).to(u.km / u.s).value)
        for t in times
    ]
    return np.asarray(values, dtype=float)


def mean_anomaly_from_true(f_rad: np.ndarray | float, ecc: float) -> np.ndarray | float:
    """Convert true anomaly `f` (radians) to mean anomaly `M` (radians)."""
    f_arr = np.asarray(f_rad, dtype=float)
    ecc_anom = 2.0 * np.arctan2(
        np.sqrt(1.0 - ecc) * np.sin(f_arr / 2.0),
        np.sqrt(1.0 + ecc) * np.cos(f_arr / 2.0),
    )
    mean_anom = ecc_anom - ecc * np.sin(ecc_anom)
    return float(mean_anom) if np.ndim(f_rad) == 0 else mean_anom


def true_anomaly_from_mean(
    mean_anom_rad: np.ndarray | float,
    ecc: float,
    tol: float = 1e-8,
    max_iter: int = 50,
) -> np.ndarray:
    """Solve Kepler's equation numerically from mean anomaly `M` to true anomaly `f` (radians)."""
    mean_arr = np.mod(np.asarray(mean_anom_rad, dtype=float), 2.0 * np.pi)
    ecc_anom = mean_arr.copy()
    for _ in range(max_iter):
        delta_e = (ecc_anom - ecc * np.sin(ecc_anom) - mean_arr) / (1.0 - ecc * np.cos(ecc_anom))
        ecc_anom = ecc_anom - delta_e
        if np.all(np.abs(delta_e) < tol):
            break
    return 2.0 * np.arctan2(
        np.sqrt(1.0 + ecc) * np.sin(ecc_anom / 2.0),
        np.sqrt(1.0 - ecc) * np.cos(ecc_anom / 2.0),
    )


def resolve_conjunction_epoch(target_info: pd.Series, verbose: bool = True) -> tuple[float | None, str]:
    """Return `(t0_jd, source)` for inferior conjunction / transit mid-time in JD."""
    t_tran = target_info.get("pl_tranmid", np.nan)
    if pd.notna(t_tran):
        return float(t_tran), "pl_tranmid"

    t_peri = target_info.get("pl_orbtper", np.nan)
    period = target_info.get("pl_orbper", np.nan)
    if pd.isna(t_peri) or pd.isna(period):
        return None, "unavailable"

    ecc = 0.0 if pd.isna(target_info.get("pl_orbeccen", np.nan)) else float(target_info["pl_orbeccen"])
    lper = 0.0 if pd.isna(target_info.get("pl_orblper", np.nan)) else float(target_info["pl_orblper"])
    omega_rad = np.radians(lper)

    mean_anom_c = float(mean_anomaly_from_true(np.pi / 2.0 - omega_rad, ecc))
    t0_jd = float(t_peri) + float(period) * mean_anom_c / (2.0 * np.pi)

    if verbose:
        print(
            f"[EPOCH] No pl_tranmid; derived Tc = {t0_jd:.5f} from "
            f"Tp = {float(t_peri):.5f}, e = {ecc:.3f}, omega = {lper:.1f} deg"
        )
    return float(t0_jd), "derived_from_pl_orbtper"


def resolve_transit_duration_hours(
    target_info: pd.Series,
    target_name: str,
    manual_overrides: dict[str, Any] | None = None,
) -> float:
    """Resolve transit duration in hours or raise an error pointing to `data/manual_overrides.yaml`."""
    override_map = {
        normalize_target_name(k): float(v)
        for k, v in ((manual_overrides or {}).get("pl_trandur_hours") or {}).items()
        if v is not None
    }
    key = normalize_target_name(target_name)
    if key in override_map:
        return override_map[key]

    raw_dur = target_info.get("pl_trandur", np.nan)
    if pd.notna(raw_dur) and float(raw_dur) > 0:
        return float(raw_dur)

    raise ValueError(
        f"Missing transit duration ('pl_trandur') for target '{target_name}'. "
        f"Add an entry for '{target_name}' under 'pl_trandur_hours' in data/manual_overrides.yaml."
    )


def eclipse_time_near(
    t0_transit_jd: float,
    period_days: float,
    ecc: float,
    omega_deg: float,
    reference_time: Time,
) -> Time:
    """Compute secondary eclipse epoch nearest `reference_time`."""
    omega_rad = np.radians(omega_deg)

    m_tran = float(mean_anomaly_from_true(np.pi / 2.0 - omega_rad, ecc))
    m_ecl = float(mean_anomaly_from_true(3.0 * np.pi / 2.0 - omega_rad, ecc))
    delta_m = (m_ecl - m_tran) % (2.0 * np.pi)

    t_ecl0 = t0_transit_jd + period_days * delta_m / (2.0 * np.pi)
    n_cycles = round((float(reference_time.jd) - t_ecl0) / period_days)
    return Time(t_ecl0 + n_cycles * period_days, format="jd")


def analytic_eclipse_duration(target_info: pd.Series, contacts: str = "14") -> u.Quantity | None:
    """Compute analytic secondary eclipse duration (`'14'` total or `'23'` full occultation)."""
    try:
        period = float(target_info["pl_orbper"]) * u.day
        semi_major_rsun = (float(target_info["pl_orbsmax"]) * u.AU).to(u.R_sun)
        r_star = float(target_info["st_rad"]) * u.R_sun
        r_planet = (float(target_info["pl_rade"]) * u.R_earth).to(u.R_sun)
    except (TypeError, ValueError, KeyError):
        return None

    if not np.all(np.isfinite([semi_major_rsun.value, r_star.value, r_planet.value, period.value])):
        return None

    inc_deg = 90.0 if pd.isna(target_info.get("pl_orbincl", np.nan)) else float(target_info["pl_orbincl"])
    i_rad = np.radians(inc_deg)

    ecc = 0.0 if pd.isna(target_info.get("pl_orbeccen", np.nan)) else float(target_info["pl_orbeccen"])
    omega_deg = 0.0 if pd.isna(target_info.get("pl_orblper", np.nan)) else float(target_info["pl_orblper"])
    w_rad = np.radians(omega_deg)

    denom = 1.0 - ecc * np.sin(w_rad)
    if denom <= 0:
        return None

    ecc_factor = (1.0 - ecc**2) / denom
    k_ratio = (r_planet / r_star).decompose().value
    impact_b = (semi_major_rsun / r_star).decompose().value * np.cos(i_rad) * ecc_factor
    if impact_b >= (1.0 + k_ratio):
        return None

    edge = (1.0 + k_ratio) if contacts == "14" else (1.0 - k_ratio)
    term = edge**2 - impact_b**2
    if term < 0:
        return None

    arg = (r_star / semi_major_rsun).decompose().value * np.sqrt(term) / np.sin(i_rad)
    if not -1.0 <= arg <= 1.0:
        return None

    return (period / np.pi * np.arcsin(arg) * ecc_factor).to(u.hour)


def orbit_xy_normalized(f_rad: np.ndarray | float, ecc: float, rot_angle_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized (`a = 1`) observer-aligned orbit coordinates `(x, y)`."""
    f_arr = np.asarray(f_rad, dtype=float)
    rad = (1.0 - ecc**2) / (1.0 + ecc * np.cos(f_arr))
    x_raw = rad * np.cos(f_arr)
    y_raw = rad * np.sin(f_arr)
    x_rot = np.cos(rot_angle_rad) * x_raw - np.sin(rot_angle_rad) * y_raw
    y_rot = np.sin(rot_angle_rad) * x_raw + np.cos(rot_angle_rad) * y_raw
    return x_rot, y_rot


def compute_rv_semiamplitude_ms(
    m_planet: u.Quantity,
    m_star: u.Quantity,
    period: u.Quantity,
    inclination: u.Quantity,
    ecc: float = 0.0,
    include_ecc_factor: bool = False,
) -> u.Quantity:
    """Compute radial velocity semi-amplitude `K` in m/s."""
    period_s = period.to(u.s)
    k_val = ((2.0 * np.pi * c.G) ** (1.0 / 3.0) * m_planet * np.sin(inclination)) / (
        (period_s ** (1.0 / 3.0)) * ((m_star + m_planet) ** (2.0 / 3.0))
    )
    if include_ecc_factor:
        k_val = k_val / np.sqrt(1.0 - ecc**2)
    return k_val.to(u.m / u.s)


def build_radvel_model(
    k_ms: float,
    period_days: float,
    ecc: float,
    omega_deg: float,
    tc_jd: float,
) -> radvel.RVModel:
    """Construct a single-planet `radvel.RVModel` in m/s."""
    omega_rad = np.radians(omega_deg)
    secosw = np.sqrt(ecc) * np.cos(omega_rad)
    sesinw = np.sqrt(ecc) * np.sin(omega_rad)

    params = radvel.Parameters(1, basis="per tc secosw sesinw k")
    params["k1"] = radvel.Parameter(value=float(k_ms))
    params["per1"] = radvel.Parameter(value=float(period_days))
    params["secosw1"] = radvel.Parameter(value=float(secosw))
    params["sesinw1"] = radvel.Parameter(value=float(sesinw))
    params["tc1"] = radvel.Parameter(value=float(tc_jd))
    return radvel.RVModel(params)


def timescale_tidal_synchronization_gyr(
    mp_mjup: float,
    rp_rjup: float,
    period_days: float,
    q_factor: float = 1e5,
    wp_rad_s: float = 1.7e-4,
) -> float:
    """Compute tidal synchronization timescale in Gyr."""
    if any(pd.isna(val) for val in (mp_mjup, rp_rjup, period_days)):
        return np.nan
    if float(rp_rjup) <= 0:
        return np.nan
    wj_rad_s = 1.7e-4
    return float(
        0.067
        * (float(q_factor) / 1e5)
        * (float(wp_rad_s) / wj_rad_s)
        * float(mp_mjup)
        * ((1.0 / float(rp_rjup)) ** 3)
        * ((float(period_days) / 10.0) ** 4)
    )


def tidal_internal_temperature_k(
    m_star: u.Quantity,
    r_planet: u.Quantity,
    semi_major: u.Quantity,
    period: u.Quantity,
    ecc: float,
    q_factor: float = 1e6,
    corrected: bool = True,
) -> u.Quantity:
    """Compute equilibrium tidal internal temperature `T_int` in Kelvin."""
    n_motion = (2.0 * np.pi / period.to(u.s).value) * (u.rad / u.s)
    m_star_kg = m_star.to(u.kg)
    r_p_m = r_planet.to(u.m)
    a_m = semi_major.to(u.m)
    e_val = float(ecc)

    e_dot = (63.0 / (4.0 * float(q_factor))) * (
        (c.G * (m_star_kg**2) * (r_p_m**5) * n_motion.value * (e_val**2)) / (a_m**6)
    ) * (u.W)

    if corrected:
        corr = (
            1.0
            + (54.0 / 7.0) * (e_val**2)
            + (1133.0 / 28.0) * (e_val**4)
            + (31845.0 / 224.0) * (e_val**6)
            + (381909.0 / 896.0) * (e_val**8)
        )
        e_dot = e_dot * corr

    flux_tide = e_dot / (4.0 * np.pi * (r_p_m**2))
    t_int = (flux_tide / c.sigma_sb) ** 0.25
    return t_int.to(u.K)


def change_in_tidal_temperature_k(
    m_star: u.Quantity,
    r_planet: u.Quantity,
    semi_major: u.Quantity,
    period: u.Quantity,
    ecc: float,
    corrected: bool = True,
    verbose: bool = False,
) -> u.Quantity:
    """Compute difference in tidal internal temperature between `Q = 1e4` and `Q = 1e6`."""
    t_low = tidal_internal_temperature_k(m_star, r_planet, semi_major, period, ecc, q_factor=1e4, corrected=corrected)
    t_med = tidal_internal_temperature_k(m_star, r_planet, semi_major, period, ecc, q_factor=1e5, corrected=corrected)
    t_high = tidal_internal_temperature_k(m_star, r_planet, semi_major, period, ecc, q_factor=1e6, corrected=corrected)
    if verbose:
        print(f"Tidal internal temperatures for Q=1e4, 1e5, 1e6: {t_low}, {t_med}, {t_high}")
    return (t_low - t_high).to(u.K)


def compute_analytic_transit_duration_with_diagnostics(
    target_info: pd.Series,
) -> tuple[float | None, dict[str, Any]]:
    """Compute geometric transit duration T14 in hours and return diagnostic metadata."""
    diag: dict[str, Any] = {
        "attempted": False,
        "status": "not_attempted",
        "computed_value_hours": np.nan,
        "detail": "",
    }

    period_raw = target_info.get("pl_orbper", np.nan)
    rp_re_raw = target_info.get("pl_rade", np.nan)
    rs_rsun_raw = target_info.get("st_rad", np.nan)

    missing_core = [
        col
        for col, val in (("pl_orbper", period_raw), ("pl_rade", rp_re_raw), ("st_rad", rs_rsun_raw))
        if pd.isna(val)
    ]
    if missing_core:
        diag["status"] = "missing_core_inputs"
        diag["detail"] = f"Missing required inputs for analytic T14: {', '.join(missing_core)}"
        return None, diag

    period_days = float(period_raw)
    rp_re = float(rp_re_raw)
    rs_rsun = float(rs_rsun_raw)
    if period_days <= 0.0 or rp_re <= 0.0 or rs_rsun <= 0.0:
        diag["status"] = "invalid_core_inputs"
        diag["detail"] = "Non-positive pl_orbper, pl_rade, or st_rad prevented analytic T14 calculation"
        return None, diag

    a_raw = target_info.get("pl_orbsmax", np.nan)
    if pd.notna(a_raw) and float(a_raw) > 0.0:
        a_m = (float(a_raw) * u.AU).to_value(u.m)
        semi_major_source = "pl_orbsmax"
    else:
        m_star_raw = target_info.get("st_mass", np.nan)
        if pd.isna(m_star_raw) or float(m_star_raw) <= 0.0:
            diag["status"] = "missing_semi_major_axis_and_mass"
            diag["detail"] = "Missing pl_orbsmax and valid st_mass needed for Kepler's 3rd law"
            return None, diag
        m_star_kg = (float(m_star_raw) * u.M_sun).to_value(u.kg)
        period_s = (period_days * u.day).to_value(u.s)
        g_val = c.G.to_value(u.m**3 / (u.kg * u.s**2))
        a_m = ((g_val * m_star_kg * period_s**2) / (4.0 * math.pi**2)) ** (1.0 / 3.0)
        semi_major_source = "kepler_3rd_law(st_mass)"

    diag["attempted"] = True

    if a_m <= 0.0:
        diag["status"] = "invalid_semi_major_axis"
        diag["detail"] = f"Non-positive semi-major axis from {semi_major_source}"
        return None, diag

    r_planet_m = (rp_re * u.R_earth).to_value(u.m)
    r_star_m = (rs_rsun * u.R_sun).to_value(u.m)
    k_rp_rs = r_planet_m / r_star_m

    inc_raw = target_info.get("pl_orbincl", np.nan)
    inc_deg = 90.0 if pd.isna(inc_raw) else float(inc_raw)
    inc_rad = math.radians(inc_deg)
    sin_i = math.sin(inc_rad)
    cos_i = math.cos(inc_rad)
    if abs(sin_i) <= 1e-12:
        diag["status"] = "non_transiting_inclination"
        diag["detail"] = f"sin(i) ~= 0 for inclination {inc_deg:.2f} deg"
        return None, diag

    ecc_raw = target_info.get("pl_orbeccen", np.nan)
    ecc = 0.0 if pd.isna(ecc_raw) else float(ecc_raw)
    ecc = max(0.0, min(ecc, 0.99))

    omega_raw = target_info.get("pl_orblper", np.nan)
    omega_rad = 0.0 if pd.isna(omega_raw) else math.radians(float(omega_raw))

    ecc_factor = math.sqrt(max(1.0 - ecc**2, 1e-12)) / max(1.0 + ecc * math.sin(omega_rad), 1e-6)
    impact_param = (a_m * cos_i / r_star_m) * ecc_factor

    sum_radii_sq = (1.0 + k_rp_rs) ** 2
    chord_sq = sum_radii_sq - impact_param**2
    if chord_sq <= 0.0:
        diag["status"] = "non_transiting_impact_parameter"
        diag["detail"] = (
            f"No transit chord: (1 + Rp/Rs)^2 - b^2 = {chord_sq:.4f} <= 0 "
            f"(b={impact_param:.3f}, Rp/Rs={k_rp_rs:.4f}, a_src={semi_major_source})"
        )
        return None, diag

    sin_arg = ((r_star_m / a_m) * math.sqrt(chord_sq) / abs(sin_i)) * ecc_factor
    if sin_arg > 1.0:
        raw_dur_hours = float(((period_days / math.pi) * math.asin(1.0) * u.day).to_value(u.hour))
        diag["computed_value_hours"] = raw_dur_hours if np.isfinite(raw_dur_hours) else np.nan
        if sin_arg - 1.0 < 1e-6:
            sin_arg = 1.0
        else:
            diag["status"] = "sin_argument_gt_1"
            diag["detail"] = (
                f"Transit chord sin argument = {sin_arg:.4f} > 1 "
                f"(a_src={semi_major_source}, b={impact_param:.3f})"
            )
            return None, diag

    dur_days = (period_days / math.pi) * math.asin(sin_arg)
    dur_hours = float((dur_days * u.day).to_value(u.hour))
    diag["computed_value_hours"] = dur_hours
    if not np.isfinite(dur_hours) or dur_hours <= 0.0:
        diag["status"] = "invalid_duration_value"
        diag["detail"] = f"Calculated duration {dur_hours} h is non-positive or non-finite"
        return None, diag

    diag["status"] = "computed_valid"
    diag["detail"] = f"Computed T14 = {dur_hours:.3f} h using {semi_major_source}"
    return dur_hours, diag


def compute_analytic_transit_duration_hours(target_info: pd.Series) -> float | None:
    """Compute geometric transit duration T14 in hours when `pl_trandur` is unavailable."""
    dur_hours, _ = compute_analytic_transit_duration_with_diagnostics(target_info)
    return dur_hours