# CNX702 – insulation leakage and energy availability of a 702 kWp PV plant

Code for the paper "Moisture memory and insulation-constrained energy availability of a tropical photovoltaic plant: evidence from seven years of field operation" (submitted to Renewable Energy).

## Contents
- `code/` – the full analysis pipeline (Python 3.13.7; exact package versions in `code/requirements.txt`)
- `code/sim_kernels.py` – the data-free switching simulator and conductance-conserving allocation (used by `avail_core.py` and `cons_core.py`)
- `code/tests/` – unit tests of the simulator (`test_simulator.py`, no data needed) and a regression check that needs the plant data
- `results/` – every number reported in the manuscript and the supplement, as JSON and CSV (aggregated results; no plant time series)
- `external_raw/plos_flood/`, `external_raw/romania/repo.zip` – the open benchmark data (CC-BY-4.0, redistributed with attribution:
  Ketjoy, Mensin and Chamsa-ard, PLOS ONE 17(9): e0274839, 2022; Linca et al., Two-Site Solar PV Inverter & Weather Dataset, 2026)

The plant records (inverter logs, pyranometer, on-site station) belong to the operator and are not redistributed; they are available
from the corresponding author on reasonable request. ERA5, METAR and NASA POWER are open and are downloaded by the scripts.
The results contain modified Copernicus Climate Change Service information [2026] (ERA5 hourly data on single levels,
https://doi.org/10.24381/cds.adbb2d47). Neither the European Commission nor ECMWF is responsible for any use that may be made of
the Copernicus information or data it contains.

## What can be reproduced at which level
| Level | Needs | Command (from `code/`) |
|---|---|---|
| Simulator logic (unit tests) | nothing | `python -m pytest tests -q` |
| Reported arithmetic | `results/` | `python check_consistency.py` |
| Cross-plant benchmarks (Section 4.11, Tables S25–S26) | `external_raw/` (included) | `python -I s17_download_benchmark.py --verify`, `python -I s17a_sanitize_benchmark.py`, `python s17_benchmark.py` |
| Full reproduction | plant, station and ERA5 data | set the input directories, then `python run_all.py` |

**Table numbering.** The paper cites Supplementary Tables S1–S7 and Extended Tables E1–E41. The Extended Tables are the complete
tabulations, as CSV files in `results/extended_tables/` (`index.csv` lists captions and notes). Supplementary Tables S1–S7 are
selected rows of E1, E18, E21, E24, E28, E36 and E41 (`results/supp_reduce.json`). Table and Note numbers elsewhere in this README,
in the code, in the result files and in `check_consistency.py` are working numbers (Tables S1–S34 with S12b, S13b–d, S15b–c).
`results/supp_renumber.json` maps each working table number to its Extended Table number (working → Sn = En). The methodological
notes of the analysis are documented in the code and are not published as a separate supplement.

`check_consistency.py` re-verifies the reported arithmetic from `results/*.json`; it does not re-run the models. The compliance
probability of every candidate monitoring-block size is in `results/sizing_compliance_by_size.csv` (1,000 draws, all designs, conditions
and loss targets) and `results/sizing_compliance_fine_grid.csv` (10,000 draws, 6 kWp steps near the 90% boundary).

## Full reproduction (with the plant data)
Set the input directories (there are no machine-specific defaults; a missing directory stops the script with a message), then run:
```
# Linux / macOS
export CNX702_RAW=/path/to/inverter_exports_and_operator_log
export CNX702_ERA5=/path/to/era5_netcdf
export CNX702_STATION=/path/to/onsite_station
# Windows PowerShell
$env:CNX702_RAW = "D:\path\to\inverter_exports_and_operator_log"   # likewise CNX702_ERA5, CNX702_STATION

python s15_download_external.py          # METAR (Iowa Environmental Mesonet) and NASA POWER, once
python -I s17_download_benchmark.py      # PLOS ONE S1/S2 and the Romanian data set pinned to git commit e14509a, once
python run_all.py
```
Alternatively put the three paths in `code/paths_local.json` (keys as above; not distributed). Downloaded open files are parsed with the
standard library under `python -I` (s15a, s17a) before use. `external_data_manifest.json` lists the source URL, version, licence and SHA-256
of every external file; `s17_download_benchmark.py --verify` checks them. The Monte Carlo steps (s13, s16, s18) take one to two hours each on a
desktop computer.

| Step | Script | Output |
|---|---|---|
| ingest, clock, weather, capacity | s01, s01b, s02, s03 | work/ (not distributed) |
| thresholds and events, conductance, moisture memory, localisation | s04–s07 | thresholds.json, conductance.json, moisture_memory.json, locator.json |
| early warning, robustness | s09, s11 | forecast.json, robustness.json |
| availability model, architectures, scenarios | s12 (avail_core.py, sim_kernels.py) | availability.json |
| conserving model, Monte Carlo, sizing, audits | s13 (cons_core.py) | review2.json |
| grounding evidence, β_ext, 2023–2024 | s14 | review3.json |
| open humidity and irradiance checks | s15a, s15 | external.json |
| fine-grid sizing boundary | s16 | review4.json, sizing_compliance_*.csv |
| cross-plant benchmarks | s17_download_benchmark, s17a, s17 | benchmark.json |
| protection-logic sensitivity (V0–V5), timestamp-gap audit, longer restart delays, all four variants combined (V6) | s18, s18b, s18c | simulator_checks.json |
| deterministic block limits in whole 6 kWp strings | s12b | deterministic_whole_strings.json |
| dew-gate criterion and baseline-fitting sensitivity of the event-attributed loss (Table S28) | s19 | attribution_checks.json |
| independent verification of the variants (reference simulator, recomputed draws, JSON vs CSV) | tests/verify_s18_variants.py | console (needs plant data) |
| tests of the main inferences: energy-weighted exceedance curve, memory models M0–M3, wetting vs drying, event-masking validation (Tables S29–S31) | s20_novelty_checks.py | novelty.json |
| ranking-reversal map and dry/wet leakage allocation (Tables S32–S33) | s20b_regime_map.py | regime.json |
| held-out-year test of the block sizing, 1,000 draws (superseded in the text) | s20c_heldout_design.py | heldout_design.json |
| held-out-year test, 10,000 draws, independent design/test bootstraps, common months (Table S34) | s20d_heldout_refine.py, s20e_heldout_summary.py | heldout_refine.json, heldout_summary.json |
| figures | s10, s10b | figures/ |

## Simulator assumptions (sim_kernels.py) and their sensitivity options
The original logic clears the switching state at each calendar-day change (midnight; the records cover 24 h, so this happens in darkness),
treats the start-up insulation test as one-shot followed by the restart delay, counts delays in records and ignores gaps. `SIMOPT` switches
each assumption (state carried over midnight; qualification held during the delay; delays in elapsed time; reset after gaps); s18 evaluates
all variants on the same Monte Carlo draws.

## Random seeds
Monte Carlo and conserving allocation: `numpy.random.default_rng(1303)`; sizing draws: `default_rng([1303, i])`; boundary and fine-grid
draws: `default_rng([1303, 99, i])`; protection-logic sensitivity: `default_rng([1818, i])`; trend bootstrap: seed 11
(`common.growth_boot`); benchmark bootstraps: seeds 17, 23, 29, 31.

## Data dictionary (results/)
- `availability.json` – baselines, event-attributed loss, architecture losses, admissible block sizes, scenarios
- `review2.json` – energy audit, conserving allocation, Monte Carlo quantiles and convergence, sizing table and compliance, switching agreement
- `review3.json` – DC grounding evidence, energy by year, full-plant extrapolation exponent, 2023–2024 comparison
- `review4.json` – fine-grid boundary check, per-array quantiles
- `external.json` – METAR vs ERA5 humidity and memory model, NASA POWER irradiance and satellite-driven baseline (incl. common timestamps)
- `benchmark.json` – cross-plant benchmarks (PLOS ONE modules, Romanian inverters)
- `simulator_checks.json` – timestamp-gap audit, overnight evidence, protection-logic variants (paired Monte Carlo and sizing)
- `attribution_checks.json` – dew-gate criterion and baseline-fitting sensitivity (Table S28)
- `novelty.json` – exceedance curve L₀(τ_b) by year/season with bootstrap intervals, memory-model comparison, wetting/drying, masking bias
- `regime.json` – ranking-reversal boundaries, Monte Carlo reversal probability by tolerance ratio, dry/wet allocation cases
- `heldout_design.json` – sizes selected on design years and their compliance in held-out years (1,000 draws)
- `heldout_refine.json`, `heldout_summary.json` – 10,000-draw held-out test: compliance by size, and selections on the Table S15c candidates
- `exceedance_curve.csv` – L0(tau_b) by subset with bootstrap bands, and the dynamic simulator curves
- `regime_map.csv` – string-vs-central loss for every block size, trip resistance, mode, delay and allocation draw
- `sizing_compliance_by_size.csv` – condition, design, P_kWp, target_pct, n, p_comply, wilson_lo, wilson_hi, loss_q50/q90/q95
- `sizing_compliance_fine_grid.csv` – design, units, P_kWp, n, p_comply, wilson_lo, wilson_hi, admissible_point, admissible_conservative

## Licence
Code (`code/`): MIT licence, see `LICENSE`. Aggregated results (`results/`): Creative Commons Attribution 4.0 International (CC-BY-4.0), see `LICENSE-results`. The external benchmark data in `external_raw/` keep their own CC-BY-4.0 licences and attributions (see Contents).

## Logs
logs/ holds the output of the unit tests, the consistency audit and the checksum verification run on the code in this repository, and of the plant-data regression test and tests/verify_s18_variants.py run by the authors with the plant records.
