from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import astropy.constants as c
from astropy.time import Time
import astropy.units as u
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data_loader import (
    apply_column_filters,
    apply_manual_overrides,
    clean_exoplanet_table,
    enrich_exoplanet_table,
    fetch_or_load_archive,
    normalize_target_name,
    trace_target,
)
from src.observability import (
    create_observer,
    resolve_fallback_assumptions,
    run_observability_scan,
    save_target_valid_windows,
)
from src.physics import (
    analytic_eclipse_duration,
    build_radvel_model,
    build_sky_coord,
    compute_rv_semiamplitude_ms,
    resolve_conjunction_epoch,
    resolve_transit_duration_hours,
)
from src.plotting import (
    plot_full_orbit_rv_curves,
    plot_nightly_rv_window,
    plot_observability_summary,
    plot_observable_diagram,
    plot_orbit_diagrams,
    save_orbit_rv_timeseries,
)

# ==============================================================================
# CHANGE YOUR INPUT YAML FILE HERE
# Examples:
#   PROJECT_ROOT / "configs" / "examples" / "transits_singles_eccentric_full_transits.yaml"
#   PROJECT_ROOT / "configs" / "examples" / "transits_singles_eccentric_partial_transits.yaml"
#   PROJECT_ROOT / "configs" / "examples" / "transits_singles_Gemini_North.yaml"
#   PROJECT_ROOT / "configs" / "examples" / "transits_singles_Paranal.yaml"
#   PROJECT_ROOT / "configs" / "examples" / "transits_singles_Roque_de_los_Muchachos.yaml"
#   PROJECT_ROOT / "configs" / "examples" / "transits_filter.yaml"
#   PROJECT_ROOT / "configs" / "examples" / "dayside.yaml"
#   PROJECT_ROOT / "configs" / "examples" / "quadrature.yaml"
#   PROJECT_ROOT / "configs" / "examples" / "nightside.yaml"
# ==============================================================================
CONFIG_FILE = PROJECT_ROOT / "configs" / "examples" / "transits_singles_Paranal.yaml"


def _resolve_plotted_transit_duration_hours(
    row: pd.Series,
    target_name: str,
    manual_overrides: dict | None,
) -> float:
    """Reuse already-resolved transit duration when available, falling back to resolver."""
    resolved_dur = pd.to_numeric(row.get("transit_duration_hours"), errors="coerce")
    if pd.notna(resolved_dur) and np.isfinite(float(resolved_dur)) and float(resolved_dur) > 0.0:
        return float(resolved_dur)
    return resolve_transit_duration_hours(
        target_info=row,
        target_name=target_name,
        manual_overrides=manual_overrides,
    )


def _sanitize_json_map(mapping: dict[str, Any] | None) -> dict[str, Any]:
    """Replace non-finite floats with `None` so JSON serialization stays valid."""
    if not isinstance(mapping, dict):
        return {}
    cleaned: dict[str, Any] = {}
    for k, v in mapping.items():
        if isinstance(v, float) and not np.isfinite(v):
            cleaned[k] = None
        else:
            cleaned[k] = v
    return cleaned


def _format_results_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize list/dict columns so `results_df` serializes cleanly to CSV."""
    csv_ready = df.copy()
    if "observable_midtimes" in csv_ready.columns:
        csv_ready["observable_midtimes"] = csv_ready["observable_midtimes"].map(
            lambda items: json.dumps([m["mid_utc"] if isinstance(m, dict) else m for m in (items or [])])
        )
    if "warnings" in csv_ready.columns:
        csv_ready["warnings"] = csv_ready["warnings"].map(
            lambda w: " | ".join(w) if isinstance(w, list) else str(w or "")
        )
    if "fallback_values" in csv_ready.columns:
        csv_ready["fallback_values"] = csv_ready["fallback_values"].map(
            lambda d: json.dumps(_sanitize_json_map(d)) if isinstance(d, dict) else str(d or "{}")
        )
    return csv_ready


def main() -> None:
    t_run_start = time.perf_counter()

    # 1. Load YAML config (observatory, dates, mode, target/filter selection, output path)
    print(f"[INIT] Loading config: {CONFIG_FILE}", flush=True)
    cfg = load_config(CONFIG_FILE, project_root=PROJECT_ROOT)
    mode = cfg["observability"]["mode"]  # "transit" or "emission"
    max_airmass = cfg["observability"].get("max_airmass")
    arch_cfg = cfg["archive"]
    out_cfg = cfg["output"]
    print(f"[INIT] Mode='{mode}', Observatory='{cfg['observatory']['name']}'", flush=True)

    # 2. Load exoplanet archive CSV (or query NExScI if configured)
    print("[DATA] Loading exoplanet archive table...", flush=True)
    df_raw = fetch_or_load_archive(
        table=arch_cfg.get("table", "pscomppars"),
        use_offline=bool(arch_cfg.get("use_offline", True)),
        save_offline=bool(arch_cfg.get("save_offline", False)),
        offline_csv_path=arch_cfg.get("offline_csv_path"),
    )
    print(f"[DATA] Loaded {len(df_raw)} archive rows.", flush=True)

    # 3. Apply target overrides from manual_overrides.yaml and compute physical metrics
    print("[DATA] Applying manual overrides and computing physical metrics...", flush=True)
    df_overridden = apply_manual_overrides(df_raw, arch_cfg.get("manual_overrides"))
    df_enriched = enrich_exoplanet_table(df_overridden)

    # 4. Apply basic cleaning cuts for the selected mode
    df_clean = clean_exoplanet_table(
        df_enriched,
        require_ecc_and_massj=(mode == "emission"),
        exclude_mass_upper_limits=(mode == "emission"),
        require_earth_mass_and_radius=False,
    )
    print(f"[DATA] {len(df_clean)} rows remaining after base cleaning.", flush=True)

    # 5. Select targets ("singles" list or "filter" bounds)
    run_mode = cfg["selection"]["run_mode"]
    if run_mode == "singles":
        wanted_names = cfg["selection"]["targets"]
        wanted_keys = {normalize_target_name(name) for name in wanted_names}
        df_candidates = df_clean[df_clean["pl_name"].map(normalize_target_name).isin(wanted_keys)].copy()

        found_keys = set(df_candidates["pl_name"].map(normalize_target_name))
        for name in wanted_names:
            if normalize_target_name(name) not in found_keys:
                trace_target(name, df_overridden, df_clean)
    else:
        df_candidates = apply_column_filters(df_clean, cfg["selection"]["filters_normalized"])
    print(f"[SELECT] {len(df_candidates)} candidate target(s) matched selection ('{run_mode}').", flush=True)

    # 6. Run observability scan across candidate targets using YAML-configured parameters
    results_df = run_observability_scan(df_candidates, cfg)

    # Separate targets missing pl_trandur (with no manual override) so the pipeline continues
    missing_trandur_df = pd.DataFrame()
    if mode == "transit" and not results_df.empty and "skip_reason" in results_df.columns:
        missing_mask = results_df["skip_reason"] == "missing_pl_trandur_and_uncomputable"
        if np.any(missing_mask):
            diag_cols = [
                c_name
                for c_name in (
                    "pl_name",
                    "skip_reason",
                    "analytic_calc_attempted",
                    "analytic_calc_status",
                    "computed_duration_hours",
                    "analytic_calc_detail",
                )
                if c_name in results_df.columns
            ]
            missing_trandur_df = results_df.loc[missing_mask, diag_cols].rename(
                columns={"pl_name": "target", "skip_reason": "cause"}
            ).copy()
            missing_trandur_df["explanation"] = missing_trandur_df.apply(
                lambda r: (
                    f"Missing pl_trandur and no manual override; "
                    f"analytic_calc_attempted={r.get('analytic_calc_attempted', False)} "
                    f"({r.get('analytic_calc_status', 'unknown')}): {r.get('analytic_calc_detail', '')}"
                ),
                axis=1,
            )
            for _, m_row in missing_trandur_df.iterrows():
                print(
                    f"[SKIP] {m_row['target']}: analytic_calc_attempted={m_row.get('analytic_calc_attempted', False)} "
                    f"({m_row.get('analytic_calc_status', 'unknown')}) — {m_row.get('analytic_calc_detail', '')}",
                    flush=True,
                )
            results_df = results_df.loc[~missing_mask].copy()

    scalar_filters = cfg["selection"].get("scalar_filters") or {}
    drv_key = "min_transit_deltarv_kms" if mode == "transit" else "min_window_deltarv_kms"
    if drv_key in scalar_filters and scalar_filters[drv_key] is not None and not results_df.empty:
        before_drv = len(results_df)
        results_df = results_df[results_df["max_delta_rv_kms"] >= float(scalar_filters[drv_key])].copy()
        print(
            f"[FILTER] Scalar filter {drv_key} >= {scalar_filters[drv_key]}: {before_drv} -> {len(results_df)} target(s).",
            flush=True,
        )

    # 7. Create output folder and write pre-night summary CSV before per-night calculations
    run_dir = Path(out_cfg["run_dir_path"])
    run_dir.mkdir(parents=True, exist_ok=True)
    png_dpi = int(out_cfg["png_dpi"])
    save_pdfs = bool(out_cfg["save_pdfs"])
    run_pdfs_dir: Path | None = None
    if save_pdfs:
        run_pdfs_dir = run_dir / "_pdfs"
        run_pdfs_dir.mkdir(exist_ok=True)

    if not missing_trandur_df.empty:
        missing_csv_path = run_dir / "targets_without_transit_duration.csv"
        missing_trandur_df.to_csv(missing_csv_path, index=False)
        print(f"[CSV] Saved targets without transit duration to: {missing_csv_path}", flush=True)

    pre_night_csv_path = run_dir / "targets_matching_requirements.csv"
    _format_results_for_csv(results_df).to_csv(pre_night_csv_path, index=False)
    print(
        f"[CSV] Saved {len(results_df)} matching target(s) before night calculations to: {pre_night_csv_path}",
        flush=True,
    )

    print("[OBS] Initializing observer and site coordinates...", flush=True)
    observer, location = create_observer(
        observatory_name=cfg["observatory"]["name"],
        timezone=cfg["observatory"].get("timezone", "utc"),
    )

    # 8. Generate per-target RV plots, RV time-series files, auxiliary orbit/RV figures, and warning records
    observable_rows: list[dict[str, Any]] = []
    warning_rows: list[dict[str, Any]] = []
    n_plot_targets = len(results_df)

    print(f"[PLOTS] Generating products for {n_plot_targets} target(s)...", flush=True)
    for row_idx, (df_idx, row) in enumerate(results_df.iterrows(), start=1):
        t_target_start = time.perf_counter()
        target_name = str(row["pl_name"])
        print(f"[PLOTS] ({row_idx}/{n_plot_targets}) Processing {target_name}...", flush=True)

        assumptions = resolve_fallback_assumptions(row)
        target_warnings: list[str] = list(row.get("warnings") or [])
        target_fallbacks: dict[str, Any] = _sanitize_json_map(row.get("fallback_values"))

        t0_jd, _ = resolve_conjunction_epoch(row, verbose=False)
        if t0_jd is None or pd.isna(row.get("pl_orbper")) or pd.isna(row.get("pl_bmassj")) or pd.isna(row.get("st_mass")):
            target_warnings.append("Skipped plotting (missing core orbital/mass parameters)")
            has_warn = len(target_warnings) > 0
            warnings_str = " | ".join(target_warnings)
            fallbacks_json = json.dumps(target_fallbacks)
            results_df.loc[df_idx, "has_warning"] = has_warn
            results_df.loc[df_idx, "warnings"] = warnings_str
            results_df.loc[df_idx, "fallback_values"] = fallbacks_json
            if has_warn:
                warning_rows.append(
                    {
                        "pl_name": target_name,
                        "observable": bool(row.get("observable", False)),
                        "n_windows": int(row.get("n_windows", 0)),
                        "assumptions_made": warnings_str,
                        "fallback_values": fallbacks_json,
                    }
                )
            print(
                f"[PLOTS] ({row_idx}/{n_plot_targets}) {target_name}: skipped plotting (missing core orbital/mass parameters).",
                flush=True,
            )
            continue

        period_days = float(row["pl_orbper"])
        period_q = period_days * u.day
        m_planet_q = float(row["pl_bmassj"]) * c.M_jup
        m_star_q = float(row["st_mass"]) * c.M_sun

        a_au = float(row["pl_orbsmax"]) * u.AU if pd.notna(row.get("pl_orbsmax")) else None
        r_star_q = float(row["st_rad"]) * u.R_sun if pd.notna(row.get("st_rad")) else None
        teff_k = float(row["st_teff"]) * u.K if pd.notna(row.get("st_teff")) else None

        ecc = float(assumptions["ecc"])
        omega_deg = float(assumptions["omega_deg"])
        inc_deg = float(assumptions["inc_deg"]) * u.deg
        sys_rv_kms = float(assumptions["sys_rv_kms"])
        vsin_i_kms = float(assumptions["vsin_i_kms"])

        k_star_ms = compute_rv_semiamplitude_ms(
            m_planet=m_planet_q,
            m_star=m_star_q,
            period=period_q,
            inclination=inc_deg.to(u.rad),
            ecc=ecc,
            include_ecc_factor=True,
        ).to_value(u.m / u.s)
        rv_mod = build_radvel_model(
            k_ms=k_star_ms,
            period_days=period_days,
            ecc=ecc,
            omega_deg=omega_deg,
            tc_jd=t0_jd,
        )

        coord = build_sky_coord(row["ra"], row["dec"])
        mass_ratio = float((m_star_q / m_planet_q).decompose().value)

        target_dir = run_dir / target_name
        aux_fig_dir = target_dir / "aux_fig"
        target_files_dir = target_dir / "files"

        target_dir.mkdir(parents=True, exist_ok=True)
        aux_fig_dir.mkdir(exist_ok=True)
        target_files_dir.mkdir(exist_ok=True)

        target_pdfs_dir: Path | None = None
        aux_pdfs_dir: Path | None = None
        if save_pdfs:
            target_pdfs_dir = target_dir / "_pdfs"
            aux_pdfs_dir = aux_fig_dir / "_pdfs"
            target_pdfs_dir.mkdir(exist_ok=True)
            aux_pdfs_dir.mkdir(exist_ok=True)

        if mode == "transit":
            dur_hours = _resolve_plotted_transit_duration_hours(
                row=row,
                target_name=target_name,
                manual_overrides=arch_cfg.get("manual_overrides"),
            )
            plot_full_orbit_rv_curves(
                rv_mod=rv_mod,
                tic_days=t0_jd,
                period_days=period_days,
                half_span_hours=dur_hours / 2.0,
                mass_ratio_star_over_planet=mass_ratio,
                out_dir=aux_fig_dir,
                png_dpi=png_dpi,
                save_pdfs=save_pdfs,
                pdf_dir=aux_pdfs_dir,
            )

        midtime_entries = row.get("observable_midtimes") or []
        n_windows = len(midtime_entries)
        save_target_valid_windows(
            out_txt_path=target_files_dir / f"valid_windows_{target_name}.txt",
            target_name=target_name,
            entries=midtime_entries,
            t0_conj_jd=t0_jd,
            period_days=period_days,
        )
        if n_windows:
            print(f"[PLOTS] ({row_idx}/{n_plot_targets}) {target_name}: plotting {n_windows} night window(s)...", flush=True)
        last_drv = None
        for w_idx, entry in enumerate(midtime_entries, start=1):
            w_mid = Time(entry["mid_utc"], scale="utc")
            actual_t_mid = Time(entry["transit_mid_utc"], scale="utc") if entry.get("transit_mid_utc") else w_mid
            t_full_start = (
                Time(entry["full_transit_start_utc"], scale="utc")
                if entry.get("full_transit_start_utc")
                else None
            )
            t_full_end = (
                Time(entry["full_transit_end_utc"], scale="utc")
                if entry.get("full_transit_end_utc")
                else None
            )

            night_label = actual_t_mid.datetime.strftime("%Y-%m-%d %H:%M UTC")
            print(
                f"[PLOTS] ({row_idx}/{n_plot_targets}) {target_name} — night {w_idx}/{n_windows} ({night_label}): "
                f"computing RV time series & plot...",
                flush=True,
            )
            if "start_utc" in entry and entry["start_utc"]:
                w_start = Time(entry["start_utc"], scale="utc")
            elif mode == "transit":
                dur_h = _resolve_plotted_transit_duration_hours(
                    row=row,
                    target_name=target_name,
                    manual_overrides=arch_cfg.get("manual_overrides"),
                )
                w_start = w_mid - (dur_h * u.hour) / 2.0
            else:
                w_start = w_mid

            if "end_utc" in entry and entry["end_utc"]:
                w_end = Time(entry["end_utc"], scale="utc")
            elif mode == "transit":
                dur_h = _resolve_plotted_transit_duration_hours(
                    row=row,
                    target_name=target_name,
                    manual_overrides=arch_cfg.get("manual_overrides"),
                )
                w_end = w_mid + (dur_h * u.hour) / 2.0
            else:
                w_end = w_mid

            save_orbit_rv_timeseries(
                rv_mod=rv_mod,
                coord=coord,
                location=location,
                window_mid=w_mid,
                period_q=period_q,
                sys_rv_kms=sys_rv_kms,
                mass_ratio_star_over_planet=mass_ratio,
                out_txt_path=target_files_dir / f"time_rvs_{target_name}_{w_mid.iso}.txt",
            )
            last_drv = plot_nightly_rv_window(
                target_info=row,
                rv_mod=rv_mod,
                observer=observer,
                location=location,
                window_start=w_start,
                window_mid=w_mid,
                window_end=w_end,
                t0_conj_jd=t0_jd,
                period_days=period_days,
                ecc=ecc,
                omega_deg=omega_deg,
                sys_rv_kms=sys_rv_kms,
                vsin_i_kms=vsin_i_kms,
                mass_ratio_star_over_planet=mass_ratio,
                out_stem=target_dir / f"RV_plot_{actual_t_mid.iso}",
                include_phase_and_orbit_inset=(mode == "emission"),
                max_airmass=max_airmass,
                transit_mid_time=actual_t_mid,
                full_transit_start=t_full_start,
                full_transit_end=t_full_end,
                png_dpi=png_dpi,
                save_pdfs=save_pdfs,
                pdf_dir=target_pdfs_dir,
            )

        if a_au is not None and r_star_q is not None and teff_k is not None:
            plot_orbit_diagrams(
                target_info=row,
                ecc=ecc,
                omega_deg=omega_deg,
                period_q=period_q,
                a_au=a_au,
                m_planet_q=m_planet_q,
                m_star_q=m_star_q,
                r_star_q=r_star_q,
                teff_k=teff_k,
                inclination_deg=inc_deg,
                out_dir=aux_fig_dir,
                png_dpi=png_dpi,
                save_pdfs=save_pdfs,
                pdf_dir=aux_pdfs_dir,
            )
        else:
            missing_orbit_cols = [
                col
                for col, val in (("pl_orbsmax", a_au), ("st_rad", r_star_q), ("st_teff", teff_k))
                if val is None
            ]
            target_warnings.append(
                f"Skipped Orbit_Teq/Orbit_RV diagrams because required catalog columns are missing: {', '.join(missing_orbit_cols)}"
            )

        ecl_dur_val: float | None = None
        if mode == "emission":
            ecl_dur = analytic_eclipse_duration(row, contacts="14")
            if ecl_dur is not None and np.isfinite(float(ecl_dur.to_value(u.hour))):
                ecl_dur_val = float(ecl_dur.to_value(u.hour))
            else:
                target_warnings.append("Analytic secondary eclipse duration unavailable (missing or non-transiting geometry)")

        has_warn = len(target_warnings) > 0
        warnings_str = " | ".join(target_warnings)
        fallbacks_json = json.dumps(target_fallbacks)

        results_df.loc[df_idx, "has_warning"] = has_warn
        results_df.loc[df_idx, "warnings"] = warnings_str
        results_df.loc[df_idx, "fallback_values"] = fallbacks_json

        if has_warn:
            warning_rows.append(
                {
                    "pl_name": target_name,
                    "observable": bool(row.get("observable", False)),
                    "n_windows": int(row.get("n_windows", 0)),
                    "assumptions_made": warnings_str,
                    "fallback_values": fallbacks_json,
                }
            )

        if bool(row.get("observable", False)):
            extra = dict(row)
            extra["has_warning"] = has_warn
            extra["warnings"] = warnings_str
            extra["fallback_values"] = fallbacks_json
            extra["assumptions_made"] = warnings_str
            extra["observable_midtimes"] = [m["mid_utc"] for m in midtime_entries]
            extra["delta_rv_window_kms"] = last_drv
            if mode == "emission":
                extra["eclipse_duration_hours"] = ecl_dur_val if ecl_dur_val is not None else np.nan
            observable_rows.append(extra)

        print(
            f"[PLOTS] ({row_idx}/{n_plot_targets}) {target_name} completed in {time.perf_counter() - t_target_start:.2f}s.",
            flush=True,
        )

    # 9. Save results CSVs, warning targets CSV, observability summary plot, and observable targets diagram
    print("[SAVE] Writing summary CSVs and run-level figures...", flush=True)
    csv_path = run_dir / "all_targets_that_match_requirements.csv"
    _format_results_for_csv(results_df).to_csv(csv_path, index=False)

    if warning_rows:
        warn_df = pd.DataFrame(warning_rows)
        warn_csv_path = run_dir / "warning_targets.csv"
        warn_df.to_csv(warn_csv_path, index=False)
        print(f"[CSV] Saved target assumption warnings to: {warn_csv_path}", flush=True)

    plot_observability_summary(
        results_df,
        out_stem=run_dir / f"{mode}_observability_summary",
        mode=mode,
        png_dpi=png_dpi,
        save_pdfs=save_pdfs,
        pdf_dir=run_pdfs_dir,
    )

    if observable_rows:
        obs_df = pd.DataFrame(observable_rows)
        plot_observable_diagram(
            observable_df=obs_df,
            count_col="n_windows",
            out_stem=run_dir / "observable_diagram",
            png_dpi=png_dpi,
            save_pdfs=save_pdfs,
            pdf_dir=run_pdfs_dir,
        )
        obs_df.to_csv(run_dir / "targets_observable.csv", index=False)

    print(f"Done in {time.perf_counter() - t_run_start:.2f}s. Results saved in: {run_dir}", flush=True)


if __name__ == "__main__":
    main()