from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from adjustText import adjust_text
from astropy import constants as c
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
import astropy.units as u
from astroplan import Observer
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm
import matplotlib.dates as mdates
from matplotlib.patches import Circle
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import pandas as pd

from src.physics import (
    analytic_eclipse_duration,
    build_sky_coord,
    compute_berv_kms,
    eclipse_time_near,
    mean_anomaly_from_true,
    orbit_xy_normalized,
    true_anomaly_from_mean,
)

AA_SINGLE_COL_WIDTH = 3.543311946
AA_DOUBLE_COL_WIDTH = 7.2712643025
DEFAULT_FIG_HEIGHT_FACTOR = 0.75
FONTSIZE_PLOT = 12


def apply_aa_style() -> None:
    """Configure clean matplotlib styling suited to A&A-style figures."""
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
        }
    )


def save_figure(
    fig: plt.Figure,
    out_stem: Path,
    png_dpi: int = 1200,
    save_pdfs: bool = True,
    pdf_dir: Path | None = None,
) -> list[Path]:
    """Save figure as PNG (and optional PDF in `pdf_dir` or next to PNG), then close it."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    png_path = out_stem.with_suffix(".png")
    fig.savefig(png_path, dpi=int(png_dpi), bbox_inches="tight")
    saved.append(png_path)

    if save_pdfs:
        target_pdf_dir = Path(pdf_dir) if pdf_dir is not None else out_stem.parent
        target_pdf_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = target_pdf_dir / f"{out_stem.name}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight")
        saved.append(pdf_path)

    plt.close(fig)
    return saved


def plot_parameter_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    out_stem: Path,
    color_col: str | None = None,
    size_col: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    xscale: str = "linear",
    yscale: str = "linear",
    label_col: str | None = "pl_name",
    max_labels: int = 25,
    png_dpi: int = 1200,
    save_pdfs: bool = True,
    pdf_dir: Path | None = None,
) -> list[Path] | None:
    """Plot a publication-ready scatter diagram between two catalog/derived columns."""
    apply_aa_style()
    if x_col not in df.columns or y_col not in df.columns:
        return None

    work = df.copy()
    work[x_col] = pd.to_numeric(work[x_col], errors="coerce")
    work[y_col] = pd.to_numeric(work[y_col], errors="coerce")
    work = work.dropna(subset=[x_col, y_col])
    if work.empty:
        return None

    fig, ax = plt.subplots(figsize=(AA_SINGLE_COL_WIDTH, AA_SINGLE_COL_WIDTH * 0.82))

    sizes = np.full(len(work), 24.0, dtype=float)
    if size_col and size_col in work.columns:
        s_vals = pd.to_numeric(work[size_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        s_pos = np.clip(s_vals, 0.0, None)
        if np.max(s_pos) > 0:
            sizes = 15.0 + 75.0 * (s_pos / np.max(s_pos))

    if color_col and color_col in work.columns:
        c_vals = pd.to_numeric(work[color_col], errors="coerce")
        sc = ax.scatter(
            work[x_col],
            work[y_col],
            c=c_vals,
            s=sizes,
            cmap="viridis",
            alpha=0.82,
            edgecolors="none",
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label(color_col)
    else:
        ax.scatter(work[x_col], work[y_col], s=sizes, alpha=0.82, edgecolors="none")

    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    ax.set_xlabel(xlabel or x_col)
    ax.set_ylabel(ylabel or y_col)
    if title:
        ax.set_title(title)

    if label_col and label_col in work.columns and len(work) <= max_labels:
        texts = [
            ax.text(float(row[x_col]), float(row[y_col]), str(row[label_col]), fontsize=6.5, clip_on=False)
            for _, row in work.iterrows()
        ]
        if texts:
            adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", lw=0.4, color="gray"))

    return save_figure(fig, out_stem=out_stem, png_dpi=png_dpi, save_pdfs=save_pdfs, pdf_dir=pdf_dir)


def plot_observability_summary(
    df_results: pd.DataFrame,
    out_stem: Path,
    mode: str = "transit",
    png_dpi: int = 1200,
    save_pdfs: bool = True,
    pdf_dir: Path | None = None,
) -> list[Path] | None:
    """Plot duration vs. max delta-RV across window for scanned targets with warning state."""
    apply_aa_style()
    if df_results.empty or "max_delta_rv_kms" not in df_results.columns:
        return None

    dur_col = "transit_duration_hours" if "transit_duration_hours" in df_results.columns else "total_obs_duration_hours"
    if dur_col not in df_results.columns:
        return None

    work = df_results.copy()
    work[dur_col] = pd.to_numeric(work[dur_col], errors="coerce")
    work["max_delta_rv_kms"] = pd.to_numeric(work["max_delta_rv_kms"], errors="coerce")
    work = work.dropna(subset=[dur_col, "max_delta_rv_kms"])
    if work.empty:
        return None

    fig, ax = plt.subplots(figsize=(AA_DOUBLE_COL_WIDTH * 0.75, AA_SINGLE_COL_WIDTH * 0.9))

    obs_mask = work.get("observable", pd.Series(False, index=work.index)).astype(bool)
    warn_mask = work.get("has_warning", pd.Series(False, index=work.index)).astype(bool)

    not_obs = work.loc[~obs_mask]
    obs_clean = work.loc[obs_mask & ~warn_mask]
    obs_warn = work.loc[obs_mask & warn_mask]

    if not not_obs.empty:
        ax.scatter(
            not_obs[dur_col],
            not_obs["max_delta_rv_kms"],
            color="0.7",
            label="Not observable",
            s=25,
        )
    if not obs_clean.empty:
        ax.scatter(
            obs_clean[dur_col],
            obs_clean["max_delta_rv_kms"],
            label="Observable",
            s=35,
        )
    if not obs_warn.empty:
        ax.scatter(
            obs_warn[dur_col],
            obs_warn["max_delta_rv_kms"],
            color="darkorange",
            label="Observable with warning",
            s=35,
        )

    ax.margins(x=0.14, y=0.12)

    obs_all = work.loc[obs_mask]
    if "pl_name" in obs_all.columns and len(obs_all) <= 20:
        texts = [
            ax.text(
                float(row[dur_col]),
                float(row["max_delta_rv_kms"]),
                str(row["pl_name"]),
                fontsize=7,
                clip_on=False,
            )
            for _, row in obs_all.iterrows()
        ]
        if texts:
            adjust_text(
                texts,
                ax=ax,
                expand=(1.2, 1.3),
                arrowprops=dict(arrowstyle="-", lw=0.4, color="0.5"),
            )

    x_label = "Transit Duration (hours)" if mode == "transit" else "Window Duration (hours)"
    ax.set_xlabel(x_label)
    ax.set_ylabel(r"$\Delta\mathrm{RV}$ across Window (km/s)")
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=3,
    )

    return save_figure(fig, out_stem=out_stem, png_dpi=png_dpi, save_pdfs=save_pdfs, pdf_dir=pdf_dir)


def plot_observable_diagram(
    observable_df: pd.DataFrame,
    count_col: str,
    out_stem: Path,
    png_dpi: int = 1200,
    save_pdfs: bool = True,
    pdf_dir: Path | None = None,
) -> list[Path] | None:
    """Plot planet mass vs. orbital period colored by TSM on linear axes."""
    apply_aa_style()
    if observable_df.empty:
        return None
    for col in ("pl_orbper", "pl_bmassj", "pl_name", count_col):
        if col not in observable_df.columns:
            return None

    work = observable_df.copy()
    work["pl_orbper"] = pd.to_numeric(work["pl_orbper"], errors="coerce")
    work["pl_bmassj"] = pd.to_numeric(work["pl_bmassj"], errors="coerce")
    work = work.dropna(subset=["pl_orbper", "pl_bmassj"])
    if work.empty:
        return None

    fig, ax = plt.subplots(figsize=(AA_DOUBLE_COL_WIDTH * 0.75, AA_SINGLE_COL_WIDTH * 0.9))

    if "TSM" in work.columns:
        work["TSM"] = pd.to_numeric(work["TSM"], errors="coerce")
        sc = ax.scatter(
            work["pl_orbper"],
            work["pl_bmassj"],
            c=work["TSM"],
            cmap="viridis",
            s=35,
            alpha=0.88,
            edgecolors="none",
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("TSM")
        cbar.ax.tick_params(labelsize=8)
    else:
        ax.scatter(
            work["pl_orbper"],
            work["pl_bmassj"],
            s=35,
            alpha=0.88,
            edgecolors="none",
        )

    ax.margins(x=0.14, y=0.12)

    if len(work) <= 15:
        texts = [
            ax.text(
                float(row["pl_orbper"]),
                float(row["pl_bmassj"]),
                f"{row['pl_name']} [{row[count_col]}]",
                fontsize=7,
                clip_on=False,
            )
            for _, row in work.iterrows()
        ]
        if texts:
            adjust_text(
                texts,
                ax=ax,
                expand=(1.2, 1.3),
                arrowprops=dict(arrowstyle="-", lw=0.4, color="0.5"),
            )

    ax.set_xlabel("Orbital Period (days)")
    ax.set_ylabel(r"Planet Mass ($M_{\mathrm{J}}$)")

    return save_figure(fig, out_stem=out_stem, png_dpi=png_dpi, save_pdfs=save_pdfs, pdf_dir=pdf_dir)


def plot_full_orbit_rv_curves(
    rv_mod: Any,
    tic_days: float,
    period_days: float,
    half_span_hours: float,
    mass_ratio_star_over_planet: float,
    out_dir: Path,
    png_dpi: int = 1200,
    save_pdfs: bool = True,
    pdf_dir: Path | None = None,
) -> None:
    """Plot full-orbit stellar (m/s) and planet (km/s) radial velocity curves around `tic`."""
    apply_aa_style()
    ti = np.linspace(tic_days - period_days, tic_days + period_days, 400)
    span_days = half_span_hours / 24.0
    w_start = tic_days - span_days
    w_end = tic_days + span_days

    rv_star_ms = np.asarray(rv_mod(ti), dtype=float)
    rv_planet_kms = (-mass_ratio_star_over_planet * rv_star_ms) / 1000.0

    fig, ax = plt.subplots(
        figsize=(AA_DOUBLE_COL_WIDTH, AA_SINGLE_COL_WIDTH * DEFAULT_FIG_HEIGHT_FACTOR),
        constrained_layout=True,
    )
    ax.plot(ti, rv_star_ms)
    ax.axvspan(w_start, w_end, color="gray", alpha=0.3, label="Transit")
    ax.set_xlabel("Time (BJD)")
    ax.set_ylabel("Radial Velocity (m/s)")
    save_figure(fig, out_stem=out_dir / "Stellar_RV", png_dpi=png_dpi, save_pdfs=save_pdfs, pdf_dir=pdf_dir)

    fig, ax = plt.subplots(
        figsize=(AA_DOUBLE_COL_WIDTH, AA_SINGLE_COL_WIDTH * DEFAULT_FIG_HEIGHT_FACTOR),
        constrained_layout=True,
    )
    ax.plot(ti, rv_planet_kms, label="Planet Radial Velocity")
    ax.axvspan(w_start, w_end, color="gray", alpha=0.3, label="Transit")
    ax.set_xlabel("Time (BJD)")
    ax.set_ylabel("Radial Velocity (km/s)")
    ax.legend()
    save_figure(fig, out_stem=out_dir / "Planet_RV", png_dpi=png_dpi, save_pdfs=save_pdfs, pdf_dir=pdf_dir)


def _shade_interval_vertical(
    ax: plt.Axes,
    time_range: Time,
    time_range_dt: list[datetime],
    t_start: Time | None,
    t_end: Time | None,
    clip_start: Time | None = None,
    clip_end: Time | None = None,
    **span_kwargs: Any,
) -> None:
    """Shade `[t_start, t_end]` horizontally on `ax` (time is on the y-axis)."""
    if t_start is None or t_end is None:
        return
    if clip_start is not None:
        t_start = max(t_start, clip_start)
    if clip_end is not None:
        t_end = min(t_end, clip_end)
    if t_end <= t_start:
        return
    if t_end < time_range[0] or t_start > time_range[-1]:
        return

    t_start = max(t_start, time_range[0])
    t_end = min(t_end, time_range[-1])

    max_idx = len(time_range_dt) - 1
    idx_start = max(0, min(int(np.searchsorted(time_range, t_start)), max_idx))
    idx_end = max(0, min(int(np.searchsorted(time_range, t_end)), max_idx))
    if idx_end <= idx_start:
        return

    ax.axhspan(time_range_dt[idx_start], time_range_dt[idx_end], **span_kwargs)


def plot_nightly_rv_window(
    target_info: pd.Series,
    rv_mod: Any,
    observer: Observer,
    location: EarthLocation,
    window_start: Time,
    window_mid: Time,
    window_end: Time,
    t0_conj_jd: float,
    period_days: float,
    ecc: float,
    omega_deg: float,
    sys_rv_kms: float,
    vsin_i_kms: float,
    mass_ratio_star_over_planet: float,
    out_stem: Path,
    include_phase_and_orbit_inset: bool = False,
    max_airmass: float | None = None,
    transit_mid_time: Time | None = None,
    full_transit_start: Time | None = None,
    full_transit_end: Time | None = None,
    png_dpi: int = 1200,
    save_pdfs: bool = True,
    pdf_dir: Path | None = None,
) -> float:
    """Plot nightly RV, airmass, and (optionally) phase + orbit inset for one observable midtime."""
    apply_aa_style()
    coord: SkyCoord = build_sky_coord(target_info["ra"], target_info["dec"])
    target_name = str(target_info["pl_name"])
    title_mid = transit_mid_time if transit_mid_time is not None else window_mid

    sun_set = observer.sun_set_time(window_mid, which="previous")
    sun_rise = observer.sun_rise_time(window_mid, which="next")
    if sun_rise <= sun_set:
        sun_rise = observer.sun_rise_time(sun_set, which="next")
    time_range = sun_set + np.linspace(0, (sun_rise - sun_set).to(u.second).value, 1001) * u.second
    time_range_dt = list(time_range.datetime)
    max_idx = len(time_range_dt) - 1

    def _safe_idx(t_val: Time | None, fallback: int) -> int:
        if t_val is None:
            return fallback
        try:
            if np.any(~np.isfinite(np.asarray(t_val.jd, dtype=float))):
                return fallback
            return max(0, min(int(np.searchsorted(time_range, t_val)), max_idx))
        except Exception:
            return fallback

    rv_star_ms = np.asarray(rv_mod(time_range.jd), dtype=float)
    rv_planet_ms = -mass_ratio_star_over_planet * rv_star_ms
    rv_berv = compute_berv_kms(time_range, coord, location)

    rv_star_plot = rv_star_ms / 1000.0 + sys_rv_kms
    rv_planet_plot = rv_planet_ms / 1000.0 + sys_rv_kms

    rv_start_planet_ms = -mass_ratio_star_over_planet * float(np.asarray(rv_mod(np.array([window_start.jd]))).item())
    rv_end_planet_ms = -mass_ratio_star_over_planet * float(np.asarray(rv_mod(np.array([window_end.jd]))).item())
    delta_rv_kms = (rv_end_planet_ms / 1000.0 + sys_rv_kms) - (rv_start_planet_ms / 1000.0 + sys_rv_kms)

    tw_eve_civ = observer.twilight_evening_civil(window_mid)
    tw_morn_civ = observer.twilight_morning_civil(window_mid)
    tw_eve_nau = observer.twilight_evening_nautical(window_mid)
    tw_morn_nau = observer.twilight_morning_nautical(window_mid)
    tw_eve_ast = observer.twilight_evening_astronomical(window_mid)
    tw_morn_ast = observer.twilight_morning_astronomical(window_mid)

    shade_start = full_transit_start if full_transit_start is not None else window_start
    shade_end = full_transit_end if full_transit_end is not None else window_end
    try:
        shade_start = max(shade_start, time_range[0])
    except Exception:
        pass
    try:
        shade_end = min(shade_end, time_range[-1])
    except Exception:
        pass

    w_start_idx = _safe_idx(shade_start, 0)
    w_end_idx = _safe_idx(shade_end, max_idx)

    if include_phase_and_orbit_inset:
        fig, (ax, ax_airmass, ax_phase) = plt.subplots(
            1,
            3,
            figsize=(2.6 * AA_DOUBLE_COL_WIDTH, 2 * AA_SINGLE_COL_WIDTH * DEFAULT_FIG_HEIGHT_FACTOR),
            constrained_layout=True,
            sharey=True,
            gridspec_kw={"width_ratios": [6, 1, 1.4]},
        )
    else:
        fig, (ax, ax_airmass) = plt.subplots(
            1,
            2,
            figsize=(2 * AA_DOUBLE_COL_WIDTH, 2 * AA_SINGLE_COL_WIDTH * DEFAULT_FIG_HEIGHT_FACTOR),
            constrained_layout=True,
            sharey=True,
            gridspec_kw={"width_ratios": [6, 1]},
        )
        ax_phase = None

    ax.plot(rv_star_plot, time_range_dt, label="Stellar Radial Velocity", color="darkorange")
    ax.plot(rv_planet_plot, time_range_dt, label="Planet Radial Velocity", color="crimson")
    ax.plot(rv_berv, time_range_dt, label="Barycentric Velocity", color="mediumseagreen")

    for t_a, t_n, t_c, lbl in [
        (tw_eve_ast, tw_eve_nau, tw_eve_civ, True),
        (tw_morn_ast, tw_morn_nau, tw_morn_civ, False),
    ]:
        default_edge = 0 if lbl else max_idx
        i_a = _safe_idx(t_a, default_edge)
        i_n = _safe_idx(t_n, default_edge)
        i_c = _safe_idx(t_c, default_edge)
        ax.axhspan(
            time_range_dt[i_a],
            time_range_dt[i_n],
            color="blue",
            alpha=0.1,
            label="Astronomical Twilight" if lbl else None,
        )
        ax.axhspan(
            time_range_dt[i_n],
            time_range_dt[i_c],
            color="blue",
            alpha=0.3,
            label="Nautical Twilight" if lbl else None,
        )
        ax.axhspan(
            time_range_dt[default_edge],
            time_range_dt[i_c],
            color="blue",
            alpha=0.5,
            label="Civil Twilight" if lbl else None,
        )

    window_label = "Observation Window" if include_phase_and_orbit_inset else "Transit Period"
    ax.axhspan(time_range_dt[w_start_idx], time_range_dt[w_end_idx], color="gray", alpha=0.3, label=window_label)

    t_eclipse = eclipse_time_near(t0_conj_jd, period_days, ecc, omega_deg, window_mid)
    t0_time = Time(t0_conj_jd, format="jd")
    occ_total_start = occ_total_end = occ_full_start = occ_full_end = None
    if include_phase_and_orbit_inset:
        t14 = analytic_eclipse_duration(target_info, contacts="14")
        t23 = analytic_eclipse_duration(target_info, contacts="23")
        if t14 is not None:
            occ_total_start = t_eclipse - t14 / 2
            occ_total_end = t_eclipse + t14 / 2
            if t23 is not None:
                occ_full_start = t_eclipse - t23 / 2
                occ_full_end = t_eclipse + t23 / 2

    def _add_occ_shading(target_ax: plt.Axes, add_labels: bool = False) -> None:
        if occ_total_start is None:
            return
        partial_used = False
        if occ_full_start is not None:
            if occ_total_start < window_end and occ_full_start > window_start:
                _shade_interval_vertical(
                    target_ax,
                    time_range,
                    time_range_dt,
                    occ_total_start,
                    occ_full_start,
                    clip_start=window_start,
                    clip_end=window_end,
                    color="orange",
                    alpha=0.15,
                    label="Partial Occultation" if add_labels else None,
                )
                partial_used = True
            _shade_interval_vertical(
                target_ax,
                time_range,
                time_range_dt,
                occ_full_start,
                occ_full_end,
                clip_start=window_start,
                clip_end=window_end,
                color="red",
                alpha=0.4,
                label="Full Occultation" if add_labels else None,
            )
            _shade_interval_vertical(
                target_ax,
                time_range,
                time_range_dt,
                occ_full_end,
                occ_total_end,
                clip_start=window_start,
                clip_end=window_end,
                color="orange",
                alpha=0.15,
                label="Partial Occultation" if (add_labels and not partial_used) else None,
            )
        else:
            _shade_interval_vertical(
                target_ax,
                time_range,
                time_range_dt,
                occ_total_start,
                occ_total_end,
                clip_start=window_start,
                clip_end=window_end,
                color="orange",
                alpha=0.15,
                label="Partial Occultation (grazing)" if add_labels else None,
            )

    if include_phase_and_orbit_inset:
        _add_occ_shading(ax, add_labels=True)

    ax.plot(rv_star_plot + vsin_i_kms, time_range_dt, label=r"$\pm$ v $\sin i$", color="black", linestyle="dashed")
    ax.plot(rv_star_plot - vsin_i_kms, time_range_dt, color="black", linestyle="dashed")

    ax.yaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.yaxis.set_major_locator(mdates.HourLocator(interval=1))
    yticks = ax.get_yticks()
    if len(yticks) > 2:
        ax.set_yticks(yticks[1:])
    ax.set_ylim(time_range_dt[0], time_range_dt[-1])
    ax.tick_params(axis="both", labelsize=FONTSIZE_PLOT)
    ax.set_ylabel("Time (UTC)", fontsize=FONTSIZE_PLOT)
    ax.set_xlabel("Radial Velocity (km/s)", fontsize=FONTSIZE_PLOT)
    ax.set_title(
        f"{target_name}: {title_mid.datetime.strftime('%Y-%m-%d %H:%M UTC')}",
        fontsize=FONTSIZE_PLOT,
    )
    ax.legend(fontsize=FONTSIZE_PLOT * 0.9)

    airmass = observer.altaz(time_range, coord).secz
    valid_am = (airmass > 0) & (airmass <= 3)
    ax_airmass.plot(airmass[valid_am], np.array(time_range_dt)[valid_am], color="black")
    ax_airmass.set_xlim(3, 1)
    ax_airmass.set_xlabel("Airmass", fontsize=FONTSIZE_PLOT)
    ax_airmass.tick_params(axis="both", labelsize=FONTSIZE_PLOT)
    ax_airmass.grid(alpha=0.3)
    ax_airmass.axhspan(time_range_dt[w_start_idx], time_range_dt[w_end_idx], color="gray", alpha=0.3)
    if include_phase_and_orbit_inset:
        _add_occ_shading(ax_airmass)
        if time_range_dt[0] <= t_eclipse.datetime <= time_range_dt[-1]:
            ax_airmass.axhline(t_eclipse.datetime, color="crimson", linestyle="--", linewidth=1.2, label="Secondary Eclipse")
            am_ecl = observer.altaz(t_eclipse, coord).secz
            ax_airmass.scatter(am_ecl, t_eclipse.datetime, color="crimson", zorder=5)

    am_start = float(observer.altaz(window_start, coord).secz)
    am_end = float(observer.altaz(window_end, coord).secz)

    tol_days = 1e-4
    if full_transit_start is not None and abs(float(window_start.jd - full_transit_start.jd)) > tol_days:
        if time_range_dt[0] <= window_start.datetime <= time_range_dt[-1]:
            ax_airmass.axhline(
                window_start.datetime,
                color="black",
                linestyle="dotted",
                linewidth=1.0,
                alpha=0.8,
            )

    if full_transit_end is not None and abs(float(window_end.jd - full_transit_end.jd)) > tol_days:
        if time_range_dt[0] <= window_end.datetime <= time_range_dt[-1]:
            ax_airmass.axhline(
                window_end.datetime,
                color="black",
                linestyle="dotted",
                linewidth=1.0,
                alpha=0.8,
            )

    ax_airmass.scatter(
        [am_start, am_end],
        [window_start.datetime, window_end.datetime],
        color="black",
        zorder=4,
    )
    ax_airmass.text(
        am_start - 0.1,
        window_start.datetime,
        f"{am_start:.2f}",
        fontsize=FONTSIZE_PLOT * 0.8,
        ha="left",
        va="center",
    )
    ax_airmass.text(
        am_end - 0.1,
        window_end.datetime,
        f"{am_end:.2f}",
        fontsize=FONTSIZE_PLOT * 0.8,
        ha="left",
        va="center",
    )

    if ax_phase is not None:
        phase_full = (((time_range - t0_time).to_value(u.day)) / period_days) % 1.0
        phase_at_eclipse = (((t_eclipse - t0_time).to_value(u.day)) / period_days) % 1.0

        ax_phase.plot(phase_full, time_range_dt, color="black")
        ax_phase.axvline(phase_at_eclipse, color="crimson", linestyle=":", linewidth=1)
        ax_phase.set_xlim(0, 1)
        ax_phase.set_xlabel("Orbital phase", fontsize=FONTSIZE_PLOT)
        ax_phase.tick_params(axis="both", labelsize=FONTSIZE_PLOT)
        ax_phase.grid(alpha=0.3)
        ax_phase.axhspan(time_range_dt[w_start_idx], time_range_dt[w_end_idx], color="gray", alpha=0.3)
        _add_occ_shading(ax_phase)
        if time_range_dt[0] <= t_eclipse.datetime <= time_range_dt[-1]:
            ax_phase.axhline(t_eclipse.datetime, color="crimson", linestyle="--", linewidth=1.2)

        p_start = float(phase_full[w_start_idx])
        p_end = float(phase_full[w_end_idx])
        ax_phase.scatter([p_start, p_end], [time_range_dt[w_start_idx], time_range_dt[w_end_idx]], color="black")
        ax_phase.text(p_start + 0.02, time_range_dt[w_start_idx], f"{p_start:.3f}", fontsize=FONTSIZE_PLOT * 0.8, ha="left", va="center")
        ax_phase.text(p_end + 0.02, time_range_dt[w_end_idx], f"{p_end:.3f}", fontsize=FONTSIZE_PLOT * 0.8, ha="left", va="center")

        omega_rad = np.radians(omega_deg)
        rot_angle = omega_rad - np.pi / 2.0
        f_transit = np.pi / 2.0 - omega_rad
        f_eclipse = 3.0 * np.pi / 2.0 - omega_rad
        m_transit = float(mean_anomaly_from_true(f_transit, ecc))

        axins = ax_phase.inset_axes([0.61, 0.003, 0.46 * 0.8, 0.28 * 0.8])
        theta_full = np.linspace(0, 2.0 * np.pi, 300)
        x_orb, y_orb = orbit_xy_normalized(theta_full - omega_rad, ecc, rot_angle)
        axins.plot(x_orb, y_orb, color="gray", linewidth=0.6)

        phi_arc = np.linspace(p_start, p_end if p_end >= p_start else p_end + 1.0, 60) % 1.0
        m_arc = (m_transit + phi_arc * 2.0 * np.pi) % (2.0 * np.pi)
        f_arc = true_anomaly_from_mean(m_arc, ecc)
        x_arc, y_arc = orbit_xy_normalized(f_arc, ecc, rot_angle)
        axins.plot(x_arc, y_arc, color="dodgerblue", linewidth=2.5, solid_capstyle="round")

        x_t, y_t = orbit_xy_normalized(f_transit, ecc, rot_angle)
        x_e, y_e = orbit_xy_normalized(f_eclipse, ecc, rot_angle)
        axins.scatter([0], [0], color="orange", s=25, zorder=5)
        axins.scatter([x_t], [y_t], color="black", s=10, zorder=5)
        axins.scatter([x_e], [y_e], color="crimson", s=10, zorder=5)

        r_max = float(np.max(np.hypot(x_orb, y_orb)))
        axins.annotate("", xy=(r_max * 1.35, 0), xytext=(r_max * 1.05, 0), arrowprops=dict(facecolor="black", arrowstyle="->", lw=0.8))
        axins.text(r_max * 1.4, 0, r"$\oplus$", fontsize=FONTSIZE_PLOT * 0.7, va="center")
        axins.annotate(
            "",
            xy=(x_orb[140], y_orb[140]),
            xytext=(x_orb[130], y_orb[130]),
            arrowprops=dict(arrowstyle="->", color="gray", lw=1.0, mutation_scale=10),
        )
        axins.set_xlim(-r_max * 1.6, r_max * 1.6)
        axins.set_ylim(-r_max * 1.3, r_max * 1.3)
        axins.set_aspect("equal")
        axins.axis("off")

    save_figure(fig, out_stem=out_stem, png_dpi=png_dpi, save_pdfs=save_pdfs, pdf_dir=pdf_dir)
    return float(delta_rv_kms)


def save_orbit_rv_timeseries(
    rv_mod: Any,
    coord: SkyCoord,
    location: EarthLocation,
    window_mid: Time,
    period_q: u.Quantity,
    sys_rv_kms: float,
    mass_ratio_star_over_planet: float,
    out_txt_path: Path,
) -> None:
    """Save BERV, stellar RV, and planet RV over one orbital period centered on `window_mid`."""
    out_txt_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = window_mid - period_q / 2.0
    t_end = window_mid + period_q / 2.0
    time_range = t_start + np.linspace(0, (t_end - t_start).to(u.second).value, 10001) * u.second

    rv_star_ms = np.asarray(rv_mod(time_range.jd), dtype=float)
    rv_planet_ms = -mass_ratio_star_over_planet * rv_star_ms
    rv_berv = compute_berv_kms(time_range, coord, location)
    time_offsets = (time_range - window_mid).to(u.second).value

    data = np.column_stack(
        (
            time_offsets,
            rv_berv,
            rv_star_ms / 1000.0 + sys_rv_kms,
            rv_planet_ms / 1000.0 + sys_rv_kms,
        )
    )
    np.savetxt(
        out_txt_path,
        data,
        header="Time_from_mid_window[s]   RV_berv[km/s]   RV_star[km/s]   RV_planet[km/s]",
        fmt="%.6f",
    )


def plot_orbit_diagrams(
    target_info: pd.Series,
    ecc: float,
    omega_deg: float,
    period_q: u.Quantity,
    a_au: u.Quantity,
    m_planet_q: u.Quantity,
    m_star_q: u.Quantity,
    r_star_q: u.Quantity,
    teff_k: u.Quantity,
    inclination_deg: u.Quantity,
    out_dir: Path,
    png_dpi: int = 1200,
    save_pdfs: bool = True,
    pdf_dir: Path | None = None,
) -> None:
    """Plot observer-aligned orbit diagrams colored by `Teq` and `RV`."""
    apply_aa_style()
    omega_rad = np.radians(omega_deg)
    i_rad = inclination_deg.to(u.rad)

    k_star = (
        (((2.0 * np.pi * c.G) ** (1.0 / 3.0) * m_planet_q * np.sin(i_rad)) / ((period_q.to(u.s)) ** (1.0 / 3.0) * ((m_star_q + m_planet_q) ** (2.0 / 3.0))))
        * (1.0 / np.sqrt(max(1.0 - ecc**2, 1e-12)))
    )
    average_flux_au = a_au * ((1.0 - ecc**2) ** 0.25)

    theta = np.linspace(0, 2.0 * np.pi, 1001)
    f = theta - omega_rad

    def _r_au(f_vals: np.ndarray | float) -> np.ndarray | float:
        return a_au.to_value(u.au) * (1.0 - ecc**2) / (1.0 + ecc * np.cos(f_vals))

    r_vals_au = np.asarray(_r_au(f), dtype=float)
    x_orig = r_vals_au * np.cos(f)
    y_orig = r_vals_au * np.sin(f)

    f_transit = np.pi / 2.0 - omega_rad
    r_transit_au = float(_r_au(f_transit))
    x_tr = r_transit_au * np.cos(f_transit)
    y_tr = r_transit_au * np.sin(f_transit)

    r_vals_m = (r_vals_au * u.AU).to_value(u.m)
    r_tr_m = (r_transit_au * u.AU).to_value(u.m)
    r_star_m = r_star_q.to_value(u.m)

    teq_arr = teff_k.to_value(u.K) * np.sqrt(r_star_m / (2.0 * r_vals_m))
    teq_transit = float(teff_k.to_value(u.K) * np.sqrt(r_star_m / (2.0 * r_tr_m)))

    rv_star = k_star * (np.cos(f + omega_rad) + ecc * np.cos(omega_rad))
    rv_planet_kms = (-(m_star_q / m_planet_q) * rv_star).to_value(u.km / u.s)
    rv_star_tr = k_star * (np.cos(np.pi / 2.0) + ecc * np.cos(omega_rad))
    rv_planet_tr_kms = float((-(m_star_q / m_planet_q) * rv_star_tr).to_value(u.km / u.s))

    rot_angle = omega_rad - np.pi / 2.0
    rot_mat = np.array([[np.cos(rot_angle), -np.sin(rot_angle)], [np.sin(rot_angle), np.cos(rot_angle)]])
    x_au, y_au = rot_mat @ np.vstack([x_orig, y_orig])
    x_tr_au, y_tr_au = rot_mat @ np.array([x_tr, y_tr])

    points = np.array([x_au, y_au]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    for colorbar in ("Teq", "RV"):
        fig, ax = plt.subplots(figsize=(8, 8))
        if colorbar == "Teq":
            color_main = teq_arr
            color_axis = r"$T_\mathrm{eq}$ (K)"
            cmap = plt.cm.viridis
            norm = plt.Normalize(vmin=float(np.min(color_main)), vmax=float(np.max(color_main)))
            color_primary = cmap(norm(teq_transit))
            rad_val = float(average_flux_au.to_value(u.au))
            if np.isfinite(rad_val):
                ax.add_patch(Circle((0, 0), radius=rad_val, color="black", linestyle="--", fill=False))
        else:
            color_main = rv_planet_kms
            color_axis = r"RV (km/s)"
            cmap = plt.cm.coolwarm
            bound = max(float(np.max(np.abs(color_main))), 1e-6)
            norm = TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)
            color_primary = cmap(norm(rv_planet_tr_kms))

        lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=4)
        lc.set_array(color_main)
        ax.add_collection(lc)

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=1)
        cbar = plt.colorbar(lc, cax=cax)
        cbar.set_label(color_axis, fontsize=FONTSIZE_PLOT)
        cbar.ax.tick_params(labelsize=FONTSIZE_PLOT)

        ax.scatter([0], [0], color="orange", label="Star (focus)", zorder=5)
        ax.scatter(x_tr_au, y_tr_au, color=color_primary, zorder=5, s=100, edgecolor="black", label="Primary Transit")
        ax.annotate(
            "Primary \nTransit",
            (x_tr_au, y_tr_au),
            textcoords="offset points",
            xytext=(10, -30),
            color="black",
            fontsize=FONTSIZE_PLOT,
        )
        ax.tick_params(axis="both", labelsize=FONTSIZE_PLOT)
        ax.set_aspect("equal", adjustable="box")
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_xlabel("AU", fontsize=FONTSIZE_PLOT)
        ax.set_ylabel("AU", fontsize=FONTSIZE_PLOT)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.annotate(
            "",
            xy=(0.93, 0.9),
            xycoords="axes fraction",
            xytext=(0.82, 0.9),
            textcoords="axes fraction",
            arrowprops=dict(facecolor="black", arrowstyle="->", lw=1.5),
        )
        ax.text(0.95, 0.9, r"$\oplus$", transform=ax.transAxes, fontsize=FONTSIZE_PLOT, ha="center", va="center")

        if any(a.has_data() for a in fig.axes):
            save_figure(fig, out_stem=out_dir / f"Orbit_{colorbar}", png_dpi=png_dpi, save_pdfs=save_pdfs, pdf_dir=pdf_dir)
        else:
            plt.close(fig)