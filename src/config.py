from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import astropy.units as u
from astropy.time import Time
import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into a copy of `base`."""
    merged = deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _load_yaml_with_extends(config_path: Path, visited: set[Path] | None = None) -> dict[str, Any]:
    """Load a YAML file and resolve `extends` paths relative to the current file."""
    resolved_path = config_path.resolve()
    if visited is None:
        visited = set()
    if resolved_path in visited:
        raise ValueError(f"Circular config inheritance detected at: {resolved_path}")
    visited.add(resolved_path)

    if not resolved_path.exists():
        raise FileNotFoundError(f"Config file not found: {resolved_path}")

    with resolved_path.open("r", encoding="utf-8") as handle:
        raw_data = yaml.safe_load(handle) or {}

    if not isinstance(raw_data, dict):
        raise ValueError(f"Top-level YAML structure must be a mapping in: {resolved_path}")

    parent_rel = raw_data.pop("extends", None)
    if parent_rel is not None:
        parent_path = (resolved_path.parent / str(parent_rel)).resolve()
        parent_data = _load_yaml_with_extends(parent_path, visited=visited)
        return _deep_merge(parent_data, raw_data)

    return raw_data


def _resolve_project_path(path_str: str | Path | None, project_root: Path) -> Path | None:
    """Resolve relative paths against `project_root`."""
    if path_str is None:
        return None
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


def _sanitize_path_part(text: str) -> str:
    """Make a string safe for use as a single folder name."""
    cleaned = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in str(text).strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "default"


def _parse_bool(val: Any, default: bool, field_name: str) -> bool:
    """Parse boolean config values cleanly without silently misinterpreting strings."""
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in {"true", "yes", "1", "on"}:
            return True
        if norm in {"false", "no", "0", "off"}:
            return False
    raise ValueError(f"Invalid boolean value for '{field_name}': {val!r}")


def load_manual_overrides(overrides_path: Path | None) -> dict[str, Any]:
    """Load optional manual overrides YAML file."""
    default_overrides: dict[str, Any] = {
        "st_radv_kms": {},
        "pl_bmassj": {},
        "pl_trandur_hours": {},
        "additional_params": {},
    }
    if overrides_path is None or not overrides_path.exists():
        return default_overrides

    with overrides_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Overrides file must contain a mapping: {overrides_path}")

    merged = deepcopy(default_overrides)
    for section in ("st_radv_kms", "pl_bmassj", "pl_trandur_hours", "additional_params"):
        if isinstance(data.get(section), dict):
            merged[section].update(data[section])
    return merged


def normalize_filters(raw_filters: dict[str, Any] | None) -> dict[str, tuple[float | None, float | None]]:
    """Normalize filter definitions into `{column: (min_val, max_val)}` tuples."""
    if not raw_filters:
        return {}

    normalized: dict[str, tuple[float | None, float | None]] = {}
    for col, bounds in raw_filters.items():
        if bounds is None:
            continue
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            low = float(bounds[0]) if bounds[0] is not None else None
            high = float(bounds[1]) if bounds[1] is not None else None
            normalized[str(col)] = (low, high)
        else:
            raise ValueError(
                f"Invalid filter bounds for '{col}': expected [min, max], (min, max), or null, got {bounds!r}"
            )
    return normalized


def build_run_relpath(cfg: dict[str, Any]) -> Path:
    """Build `<Mode>/<Observatory>/<SelectionName>` relative to `output.root_dir`."""
    mode = cfg["observability"]["mode"]
    mode_folder = "Transits" if mode == "transit" else "Emissions"

    obs_name = cfg.get("observatory", {}).get("name", "unknown_observatory")
    obs_folder = _sanitize_path_part(obs_name)

    output_cfg = cfg["output"]
    if output_cfg.get("run_folder_name"):
        leaf_folder = _sanitize_path_part(str(output_cfg["run_folder_name"]))
        return Path(mode_folder) / obs_folder / leaf_folder
    if output_cfg.get("run_name"):
        leaf_folder = _sanitize_path_part(str(output_cfg["run_name"]))
        return Path(mode_folder) / obs_folder / leaf_folder

    selection = cfg["selection"]
    run_mode = selection["run_mode"]

    if run_mode == "singles":
        targets = [str(t).strip() for t in (selection.get("targets") or []) if str(t).strip()]
        if targets:
            joined_targets = "_".join(_sanitize_path_part(t) for t in targets)
            leaf_folder = f"singles_{joined_targets}"
        else:
            leaf_folder = "singles_targetnames"
        return Path(mode_folder) / obs_folder / leaf_folder

    short_names = {
        "pl_bmassj": "massj",
        "pl_bmasse": "masse",
        "pl_orbeccen": "ecc",
        "TSM": "TSM",
        "ESM": "ESM",
        "T_eq_calc": "Teq",
        "pl_dens_calc": "dens",
        "pl_orbper": "per",
        "pl_rade": "rade",
        "pl_radj": "radj",
        "st_teff": "Teff",
        "st_mass": "Mstar",
        "st_rad": "Rstar",
        "min_transit_deltarv_kms": "dRV",
        "min_window_deltarv_kms": "dRV",
    }

    parts: list[str] = []
    for col, (low, high) in normalize_filters(selection.get("filters")).items():
        label = short_names.get(col, col)
        low_str = f"{low:g}" if low is not None else ""
        high_str = f"-{high:g}" if high is not None else ""
        parts.append(f"{label}{low_str}{high_str}")

    for key, val in (selection.get("scalar_filters") or {}).items():
        if val is not None:
            label = short_names.get(key, key)
            parts.append(f"{label}{val}")

    leaf_folder = _sanitize_path_part("_".join(parts)) if parts else f"{mode}_filter"
    return Path(mode_folder) / obs_folder / leaf_folder


def build_run_name(cfg: dict[str, Any]) -> str:
    """Return the relative run folder path as a string."""
    return str(build_run_relpath(cfg))


def load_config(
    config_path: str | Path,
    cli_overrides: dict[str, Any] | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load YAML config + inheritance + optional CLI overrides and return normalized settings."""
    root = Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parent.parent
    cfg = _load_yaml_with_extends(Path(config_path))

    if cli_overrides:
        cfg = _deep_merge(cfg, cli_overrides)

    obs_cfg = cfg.setdefault("observability", {})
    mode = str(obs_cfg.get("mode", "transit")).lower()
    if mode not in {"transit", "emission"}:
        raise ValueError(f"Unsupported observability mode '{mode}'. Expected 'transit' or 'emission'.")
    obs_cfg["mode"] = mode

    sel_cfg = cfg.setdefault("selection", {})
    run_mode = str(sel_cfg.get("run_mode", "singles")).lower()
    if run_mode not in {"singles", "filter"}:
        raise ValueError(f"Unsupported selection.run_mode '{run_mode}'. Expected 'singles' or 'filter'.")
    sel_cfg["run_mode"] = run_mode
    sel_cfg["targets"] = [str(t) for t in (sel_cfg.get("targets") or [])]
    sel_cfg["filters_normalized"] = normalize_filters(sel_cfg.get("filters"))

    min_am = obs_cfg.get("min_airmass")
    max_am = obs_cfg.get("max_airmass")
    obs_cfg["min_airmass"] = float(min_am) if min_am is not None else None
    obs_cfg["max_airmass"] = float(max_am) if max_am is not None else None
    obs_cfg["sun_limit"] = float(obs_cfg.get("sun_limit_deg", -18.0)) * u.deg

    transit_cfg = obs_cfg.setdefault("transit", {})
    transit_cfg["allow_partial_transits"] = _parse_bool(
        transit_cfg.get("allow_partial_transits"),
        default=True,
        field_name="observability.transit.allow_partial_transits",
    )
    transit_cfg["min_obs_duration"] = float(transit_cfg.get("min_obs_duration_hours", 0.0)) * u.hour
    max_tran_dur = transit_cfg.get("max_obs_duration_hours")
    transit_cfg["max_obs_duration"] = float(max_tran_dur) * u.hour if max_tran_dur is not None else None

    emission_cfg = obs_cfg.setdefault("emission", {})
    emission_cfg["min_obs_duration"] = float(emission_cfg.get("min_obs_duration_hours", 0.0)) * u.hour
    emission_cfg["max_obs_duration"] = float(emission_cfg.get("max_obs_duration_hours", 15.0)) * u.hour

    time_cfg = cfg.setdefault("time_window", {})
    time_cfg["start_time"] = Time(str(time_cfg["start_utc"]), scale="utc")
    time_cfg["end_time"] = Time(str(time_cfg["end_utc"]), scale="utc")

    arch_cfg = cfg.setdefault("archive", {})
    arch_cfg["offline_csv_path"] = _resolve_project_path(arch_cfg.get("offline_csv"), root)
    arch_cfg["ages_csv_path"] = _resolve_project_path(arch_cfg.get("ages_csv"), root)
    arch_cfg["overrides_file_path"] = _resolve_project_path(arch_cfg.get("overrides_file"), root)
    arch_cfg["manual_overrides"] = load_manual_overrides(arch_cfg["overrides_file_path"])

    out_cfg = cfg.setdefault("output", {})
    out_cfg["project_root"] = root
    root_dir_path = _resolve_project_path(out_cfg.get("root_dir", "outputs"), root)
    out_cfg["root_dir_path"] = root_dir_path
    rel_run_path = build_run_relpath(cfg)
    out_cfg["resolved_run_name"] = str(rel_run_path)
    out_cfg["run_dir_path"] = Path(root_dir_path) / rel_run_path

    return cfg