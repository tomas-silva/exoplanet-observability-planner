from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

from astropy.modeling.models import BlackBody
import astropy.units as u
from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive
import numpy as np
import pandas as pd

DEFAULT_ARCHIVE_COLUMNS = (
    "pl_name, ra, dec, pl_bmassj, pl_bmasse, pl_bmasselim, pl_radj, pl_rade, "
    "pl_orbsmax, pl_orbper, pl_orbeccen, pl_orbincl, pl_tranmid, pl_orbtper, "
    "pl_trandur, pl_orblper, st_mass, st_rad, st_teff, st_vsin, st_radv, "
    "st_age, sy_jmag, sy_kmag"
)


def normalize_target_name(name: Any) -> str:
    """Normalize target names for case-insensitive matching."""
    return str(name).strip().lower()


def _earth_mass_to_kg(mass_earth: Any) -> float:
    """Convert Earth masses to kilograms."""
    return float(mass_earth) * u.M_earth.to(u.kg)


def _earth_radius_to_m(rad_earth: Any) -> float:
    """Convert Earth radii to meters."""
    return float(rad_earth) * u.R_earth.to(u.m)


def _solar_radius_to_m(rad_sun: Any) -> float:
    """Convert Solar radii to meters."""
    return float(rad_sun) * u.R_sun.to(u.m)


def fetch_or_load_archive(
    table: str = "pscomppars",
    use_offline: bool = True,
    save_offline: bool = False,
    offline_csv_path: str | Path | None = None,
    columns: str = DEFAULT_ARCHIVE_COLUMNS,
    where: str | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load exoplanet archive data from an offline CSV or query NASA Exoplanet Archive."""
    offline_path = Path(offline_csv_path) if offline_csv_path is not None else None

    if use_offline and not force_refresh:
        if offline_path is None or not offline_path.exists():
            msg = (
                f"Offline archive CSV not found at '{offline_path}'. "
                "Set archive.use_offline=false (and archive.save_offline=true to cache it) "
                "or pass --refresh-archive to query NExScI."
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
            raise FileNotFoundError(msg)
        return pd.read_csv(offline_path)

    query_kwargs: dict[str, Any] = {"table": table, "select": columns}
    if where:
        query_kwargs["where"] = where

    astropy_table = NasaExoplanetArchive.query_criteria(**query_kwargs)
    df = astropy_table.to_pandas()

    if save_offline and offline_path is not None:
        offline_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(offline_path, index=False)

    return df


def apply_manual_overrides(
    df: pd.DataFrame,
    manual_overrides: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Apply target-level manual overrides from `data/manual_overrides.yaml`."""
    out = df.copy()
    if "pl_name" not in out.columns or not manual_overrides:
        return out

    name_keys = out["pl_name"].map(normalize_target_name)

    radv_map = {
        normalize_target_name(k): float(v)
        for k, v in (manual_overrides.get("st_radv_kms") or {}).items()
        if v is not None
    }
    if radv_map and "st_radv" in out.columns:
        mask = name_keys.isin(radv_map.keys())
        out.loc[mask, "st_radv"] = name_keys[mask].map(radv_map)

    massj_map = {
        normalize_target_name(k): float(v)
        for k, v in (manual_overrides.get("pl_bmassj") or {}).items()
        if v is not None
    }
    if massj_map and "pl_bmassj" in out.columns:
        mask = name_keys.isin(massj_map.keys())
        out.loc[mask, "pl_bmassj"] = name_keys[mask].map(massj_map)

    trandur_map = {
        normalize_target_name(k): float(v)
        for k, v in (manual_overrides.get("pl_trandur_hours") or {}).items()
        if v is not None
    }
    if trandur_map and "pl_trandur" in out.columns:
        mask = name_keys.isin(trandur_map.keys())
        out.loc[mask, "pl_trandur"] = name_keys[mask].map(trandur_map)

    extra_params = manual_overrides.get("additional_params") or {}
    if isinstance(extra_params, dict) and extra_params:
        drop_names = {
            normalize_target_name(k)
            for k, vals in extra_params.items()
            if isinstance(vals, dict) and normalize_target_name(vals.get("pl_orblper", "")) == "not known"
        }
        if drop_names:
            out = out[~name_keys.isin(drop_names)].copy()
            name_keys = out["pl_name"].map(normalize_target_name)

        for idx, key in name_keys.items():
            vals = extra_params.get(out.loc[idx, "pl_name"]) or extra_params.get(key)
            if not isinstance(vals, dict):
                continue
            for col, val in vals.items():
                if val is None or normalize_target_name(val) == "not known":
                    continue
                if col in out.columns and pd.isna(out.loc[idx, col]):
                    out.loc[idx, col] = val

    return out


def _compute_density_g_cm3(row: pd.Series) -> float:
    """Compute planet bulk density in g/cm^3 from Earth mass and radius."""
    mass_earth = row.get("pl_bmasse", np.nan)
    rad_earth = row.get("pl_rade", np.nan)
    if pd.isna(mass_earth) or pd.isna(rad_earth) or float(rad_earth) <= 0:
        return np.nan
    mass_kg = _earth_mass_to_kg(mass_earth)
    radius_m = _earth_radius_to_m(rad_earth)
    volume_m3 = (4.0 / 3.0) * np.pi * (radius_m**3)
    return (mass_kg / volume_m3) * 1e-3


def _compute_tsm(row: pd.Series) -> float:
    """Compute Transmission Spectroscopy Metric (Kempton et al. 2018)."""
    r_p = row.get("pl_rade", np.nan)
    m_p = row.get("pl_bmasse", np.nan)
    r_star = row.get("st_rad", np.nan)
    mag_j = row.get("sy_jmag", np.nan)
    t_eq = row.get("T_eq_calc", np.nan)

    if any(pd.isna(x) for x in (r_p, m_p, r_star, mag_j, t_eq)):
        return np.nan
    if float(m_p) == 0 or float(r_star) == 0:
        return np.nan

    r_p_val = float(r_p)
    if r_p_val < 1.5:
        scale_factor = 0.19
    elif r_p_val < 2.75:
        scale_factor = 1.26
    elif r_p_val < 4.0:
        scale_factor = 1.28
    elif r_p_val < 10.0:
        scale_factor = 1.15
    else:
        scale_factor = 1.0

    return float(
        scale_factor
        * (r_p_val**3 * float(t_eq))
        / (float(m_p) * float(r_star) ** 2)
        * 10.0 ** (-float(mag_j) / 5.0)
    )


def _compute_esm(row: pd.Series) -> float:
    """Compute Emission Spectroscopy Metric at 7.5 um (Kempton et al. 2018)."""
    r_p = row.get("pl_rade", np.nan)
    r_star = row.get("st_rad", np.nan)
    t_eq = row.get("T_eq_calc", np.nan)
    t_star = row.get("st_teff", np.nan)
    mag_k = row.get("sy_kmag", np.nan)

    if any(pd.isna(x) for x in (r_p, r_star, t_eq, t_star, mag_k)):
        return np.nan
    if float(r_star) == 0:
        return np.nan

    t_day = 1.10 * float(t_eq) * u.K
    bb_planet = BlackBody(temperature=t_day)
    bb_star = BlackBody(temperature=float(t_star) * u.K)

    b_planet = float(bb_planet(7.5 * u.um).value)
    b_star = float(bb_star(7.5 * u.um).value)
    if b_star == 0:
        return np.nan

    radius_ratio = _earth_radius_to_m(r_p) / _solar_radius_to_m(r_star)
    return float(4.29e6 * (b_planet / b_star) * (radius_ratio**2) * 10.0 ** (-float(mag_k) / 5.0))


def enrich_exoplanet_table(df: pd.DataFrame) -> pd.DataFrame:
    """Add calculated physical parameters (`pl_dens_calc`, `T_eq_calc`, `TSM`, `ESM`)."""
    out = df.copy()

    out["pl_dens_calc"] = out.apply(_compute_density_g_cm3, axis=1)

    t_star = pd.to_numeric(out.get("st_teff"), errors="coerce").to_numpy(dtype=float) * u.K
    r_star = pd.to_numeric(out.get("st_rad"), errors="coerce").to_numpy(dtype=float) * u.R_sun
    semi_major = pd.to_numeric(out.get("pl_orbsmax"), errors="coerce").to_numpy(dtype=float) * u.AU

    with np.errstate(divide="ignore", invalid="ignore"):
        teq_q = t_star * np.sqrt(r_star / semi_major) * (0.25**0.25)
    out["T_eq_calc"] = teq_q.to_value(u.K)

    out["TSM"] = out.apply(_compute_tsm, axis=1)
    out["ESM"] = out.apply(_compute_esm, axis=1)
    return out


def clean_exoplanet_table(
    df: pd.DataFrame,
    require_ecc_and_massj: bool = False,
    exclude_mass_upper_limits: bool = False,
    require_earth_mass_and_radius: bool = False,
) -> pd.DataFrame:
    """Apply configurable cleaning cuts to an enriched exoplanet table."""
    out = df.copy()

    if require_ecc_and_massj:
        out = out[out["pl_orbeccen"].notna() & out["pl_bmassj"].notna()].copy()

    if exclude_mass_upper_limits and "pl_bmasselim" in out.columns:
        out = out[out["pl_bmasselim"].isna() | (out["pl_bmasselim"] == 0)].copy()

    if require_earth_mass_and_radius:
        out = out[out["pl_bmasse"].notna() & out["pl_rade"].notna()].copy()

    return out


def apply_column_filters(
    df: pd.DataFrame,
    filters: dict[str, tuple[float | None, float | None]] | None,
) -> pd.DataFrame:
    """Filter rows by `{column: (min_val, max_val)}` inclusive bounds."""
    out = df.copy()
    if not filters:
        return out

    for col, (min_val, max_val) in filters.items():
        if col not in out.columns:
            raise KeyError(f"Filter column '{col}' not found in exoplanet table.")
        if min_val is not None:
            out = out[out[col] >= min_val]
        if max_val is not None:
            out = out[out[col] <= max_val]

    return out


def trace_target(name: str, df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> None:
    """Print diagnostic info showing whether a target exists and survives cleaning."""
    key = normalize_target_name(name)
    in_raw = df_raw[df_raw["pl_name"].map(normalize_target_name) == key]
    if in_raw.empty:
        print(f"[TRACE] {name}: absent from the queried table entirely.")
        stem = key.split(" b")[0].replace(" ", "")
        near = df_raw[
            df_raw["pl_name"]
            .map(normalize_target_name)
            .str.replace(" ", "", regex=False)
            .str.contains(stem, na=False)
        ]
        if not near.empty:
            print(f"        -> similar names present: {near['pl_name'].tolist()}")
        return

    row = in_raw.iloc[0]
    checks = {
        "pl_orbeccen not NaN": pd.notna(row.get("pl_orbeccen", np.nan)),
        "pl_bmassj not NaN": pd.notna(row.get("pl_bmassj", np.nan)),
        "mass not upper limit": pd.isna(row.get("pl_bmasselim", np.nan)) or row.get("pl_bmasselim") == 0,
        "pl_bmasse not NaN": pd.notna(row.get("pl_bmasse", np.nan)),
        "pl_rade not NaN": pd.notna(row.get("pl_rade", np.nan)),
    }
    failed = [label for label, passed in checks.items() if not passed]
    if failed:
        print(f"[TRACE] {name}: present in raw table but flagged on: {failed}")
    elif in_raw.index[0] not in df_clean.index:
        print(f"[TRACE] {name}: absent from cleaned table.")
    else:
        print(f"[TRACE] {name}: present in cleaned table.")


def load_stellar_ages_table(
    ages_csv_path: str | Path | None,
    default_age_gyr: float,
) -> pd.DataFrame:
    """Load stellar ages / tidal extras CSV and fill missing `st_age` values."""
    if ages_csv_path is None:
        return pd.DataFrame(columns=["pl_name", "st_age"])
    path = Path(ages_csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Stellar ages CSV not found at: {path}")
    df_ages = pd.read_csv(path)
    if "st_age" in df_ages.columns:
        df_ages["st_age"] = df_ages["st_age"].fillna(default_age_gyr)
    return df_ages