# Exoplanet Observability & Radial Velocity Planning Pipeline

An easy-to-run observing proposal and night-planning tool for ground-based exoplanet spectroscopy. It identifies observable transit and emission windows from a given observatory and date range, computes nightly radial velocity (RV) shifts—including stellar RV, planetary orbital motion, systemic velocity, and barycentric Earth radial velocity (BERV)—and exports proposal-ready plots, tables, and auxiliary files and plots.

## You know the science case, what are the best nights to achieve it?

- **Prepare observing proposals quickly:** Find the targets and exact night-by-night observing windows over any date range.
- **Filter for telluric-friendly RV shifts:** Screen candidate targets using minimum radial velocity shift thresholds ($\Delta\mathrm{RV}$) across the observable window, alongside catalog and physical parameter cuts.
- **Inspect every night in detail:** Generate per-night RV and sky-visibility products as well as concise summaries and orbital diagnostics.

## Observing Modes & Workflows

### Selection Modes
* **`singles` mode:** You already have a specific target list (e.g., `HD 209458 b` and `HD 189733 b`) and want to find their best observing windows, airmass tracks, and nightly RV behavior.
* **`filter` mode:** You want to search across a parameter space (such as radius, mass, period, equilibrium temperature, or Transmission Spectroscopy Metric `TSM` [1]) and apply a minimum $\Delta\mathrm{RV}$ threshold to surface top candidates.

### Observation Types
* **Transits (full and/or partial):** Plan primary transits, with optional partial-transit clipping (`allow_partial_transits`) when events begin or end in twilight or near the airmass limits.
* **Emission observations (any orbital phase):** Plan secondary eclipse windows as well as custom orbital phase ranges across the orbit.

## Observatory, Sky & Filter Configuration

Runs are driven by YAML configuration files (see `configs/examples/`), where you configure:

- **Observatory & sky constraints:** Choose your site (such as Paranal Observatory, Gemini North, or Roque de los Muchachos), UTC time window, twilight/Sun altitude limit (`sun_limit_deg`, e.g., `-18.0` deg for astronomical twilight), airmass bounds, and time-grid resolution.
- **Target & scalar filters:** Set column ranges (`filters`) and cutoffs such as `min_transit_deltarv_kms`.
- **Archive, cache & overrides:** Query the NASA Exoplanet Archive [2] (`pscomppars`) directly or load/save local cached tables (`NASA_exoplanets_offline.csv`), apply target-specific overrides via `manual_overrides.yaml`, and inspect fallback assumptions (such as default $\omega$ when `pl_orblper` is missing or analytic transit duration calculation when `pl_trandur` is absent).
- 
## Quickstart

1. **Install dependencies** in your Python environment (`astropy`, `radvel`, `numpy`, `pandas`, `matplotlib`, etc.).
2. **Select or create a YAML config** in `configs/examples/` (for example, a transit singles config, a transit filter config, or an emission config).
3. **Run the pipeline** from the project root:

   ```bash
   python run_observability.py
   ```


## Outputs

Each run writes its products to `outputs/<run_folder_name>/` (or an auto-named run folder under `outputs/`):

### Summary CSVs & Run-Level Diagrams
- **Pre-night & final summary CSVs:** Export tables of matching/evaluated targets (including warning records for fallback assumptions and observable target summaries) so you can inspect candidates and metrics right away.
- **Observability summary & target diagrams:** High-level plots summarizing candidate observability, target properties, and observing opportunities.

### Per-Night Transit & Emission Plots
- **Transit plots:** Show the transit window against twilight bands, airmass evolution, and stellar/planetary/barycentric radial velocities so you can judge each observing window and $\Delta\mathrm{RV}$ coverage at a glance.
- **Emission plots:** Show the observing window around the requested orbital phase (such as secondary eclipse or custom orbital phases) together with sky/airmass context and RV curves, including phase and orbit inset views.


Example transit plot: 
<!-- Example transit plot: replace path below with your example transit plot -->
![Example Transit Night Plot](<outputs/Transits/Gemini_North/example_singles_Gemini_North/HD 209458 b/RV_plot_2025-06-29 12:09:20.png>)

Example emission plot: 
<!-- Example emission plot: replace path below with your example emission plot -->
![Example Emission Night Plot](<outputs/Emissions/Gemini_North/example_dayside/WASP-33 b/RV_plot_2025-09-09 12:11:51.png>)


### Auxiliary Files & Eccentric Orbit Diagrams
- **Concise valid windows file (`valid_windows_<target>.txt`):** Lists each observable night/window with start, mid, and end times, durations, partial-transit flags, airmass bounds, and $\Delta\mathrm{RV}$ values.
- **Orbital & observer RV time series (`time_rvs_<target>_<window>.txt`):** Tabulates expected radial velocities (planetary, stellar, systemic, and BERV) and observing geometry across the window.
- **Auxiliary orbit & RV diagrams (`aux_fig/`):** Includes full-orbit RV curves and orbit diagrams (illustrating orbital geometry, eccentricity, periastron orientation, and equilibrium temperature / RV variation around the orbit).

Example HAT-P-17 b:
<table>
  <tr>
    <td align="center">
      <img src="outputs/Transits/Gemini_North/example_eccentric_HAT_P_17_b_full_transits/HAT-P-17%20b/aux_fig/Orbit_RV.png" alt="HAT-P-17 b Eccentric Orbit RV Diagram" width="100%">
    </td>
    <td align="center">
      <img src="outputs/Transits/Gemini_North/example_eccentric_HAT_P_17_b_full_transits/HAT-P-17%20b/aux_fig/Orbit_Teq.png" alt="HAT-P-17 b Eccentric Orbit Equilibrium Temperature Diagram" width="100%">
    </td>
  </tr>
</table>


## Key Conventions & Notes

* **Orbital phase convention:** Orbital phase is defined on $[0.0, 1.0)$ anchored at mid-transit / inferior conjunction (`phase = 0.0` / `1.0`), with secondary eclipse near `0.5` for circular orbits.
* **`dRV` over the observable window:** Radial velocity span (`delta_rv_kms` / `max_delta_rv_kms`) is evaluated over the *observable* grid points (`vis_mask`) rather than assuming an unobstructed full transit—so twilight or airmass clipping naturally affects the reported $\Delta\mathrm{RV}$.
* **Reproducibility & caching:** Using a local offline CSV (`use_offline: True`) vs. querying the live NASA Exoplanet Archive (`use_offline: False`), or running `singles` vs. `filter` mode, can yield different candidate sets or values if the archive or cache has been updated.

## References & Acknowledgements

- **[1]** Kempton, E. M.-R., et al. (2018), *A Framework for Prioritizing the TESS Planetary Candidates Most Amenable to Atmospheric Characterization*, PASP, 130, 114402.
- **[2]** Christiansen, J. L., et al. (2025), *The NASA Exoplanet Archive and Exoplanet Follow-up Observing Program: Data, Tools, and Usage*, PSJ, 6, 186.
- **Archive & Software:** This tool has made use of the NASA Exoplanet Archive, which is operated by the California Institute of Technology, under contract with the National Aeronautics and Space Administration under the Exoplanet Exploration Program. This tool relies on open-source Python packages such as `astropy` (Astropy Collaboration et al. 2013, 2018, 2022), `radvel` (Fulton et al. 2018), `numpy` (Harris et al. 2020), `pandas` (pandas development team 2020; Wes McKinney 2010), and `matplotlib` (Hunter 2007).
