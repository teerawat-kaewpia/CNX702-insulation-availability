"""Run the full pipeline in order. Raw input directories: environment variables CNX702_RAW, CNX702_ERA5, CNX702_STATION (or code/paths_local.json);
the plant, station and ERA5 data are not distributed. s08_design.py is superseded by s12_availability.py (revision 1) and is no longer run.
The open external data are fetched once with s15_download_external.py (METAR, NASA POWER) and s17_download_benchmark.py (PLOS ONE, Romania);
the downloaded files are parsed with the standard library under `python -I` (s15a, s17a) before they are used. Run from the code folder.
Without plant data, run only:  python -m pytest tests -q ; python -I s17_download_benchmark.py --verify ; python -I s17a_sanitize_benchmark.py ;
python s17_benchmark.py ; python check_consistency.py"""
import subprocess, sys
STEPS = [["-m", "pytest", "tests", "-q"],
         "s01_ingest_inverter.py", "s01b_clock.py", ["s02_weather.py", "era5"], ["s02_weather.py", "rc"], ["s02_weather.py", "station"],
         "s03_capacity.py", "s04_thresholds_events.py", "s05_conductance.py", "s06_moisture_memory.py", "s07_locator.py",
         "s09_forecast.py", "s11_robustness.py", "s12_availability.py", "s12b_whole_strings.py", "s13_review2.py", "s14_review3.py", "tests/regression_plant_data.py",
         ["-I", "s15a_sanitize_external.py"], "s15_external.py", "s16_review4.py",
         ["-I", "s17_download_benchmark.py", "--verify"], ["-I", "s17a_sanitize_benchmark.py"], "s17_benchmark.py", "s18_simulator_checks.py", "s18b_long_delay.py", "s18c_all_variants.py", "s19_attribution_checks.py", "tests/verify_s18_variants.py", "s20_novelty_checks.py", "s20b_regime_map.py", "s20c_heldout_design.py", "s20d_heldout_refine.py", "s20e_heldout_summary.py",
         "check_consistency.py", "s10_figures.py", "s10b_figures_framework.py"]
for s in STEPS:
    cmd = [sys.executable] + (s if isinstance(s, list) else [s])
    print(">>", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)
