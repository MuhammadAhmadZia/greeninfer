# Changelog

## 0.1.0 (unreleased)

- First release: benchmark() for one or many models across batch sizes with latency percentiles, throughput, energy (RAPL or CPU-time estimate), CO2 and cost per million predictions; model facts; environment capture; CSV/JSON export; CLI for saved XGBoost, LightGBM, CatBoost and scikit-learn models.
- Re-check (4 Dec 2026), measurement method reviewed:
  - `repeats` (default 3): every value is the median of independent timed runs, with min and max reported; the summary warns about spreads over 10%.
  - RAPL idle power is measured first and subtracted (`idle_seconds`, default 2 s); gross energy and idle watts are kept.
  - `rapl_status` explains why RAPL is not used, including counters that exist but are root-only since CVE-2020-8694.
  - CPU-time estimate can add memory power (Green Algorithms, 0.3725 W/GB), and `pue` applies data-centre overhead.
  - `n_threads` sets prediction threads for XGBoost, LightGBM, CatBoost and scikit-learn; the environment records the CPU governor, maximum frequency and thread variables.
  - Default grid intensity is now the Ember world average used by CO2.js (473 gCO2e/kWh, was 475).
  - XGBoost tree counts no longer call `get_dump` on very large models; boosting rounds are reported.
  - CLI: `--repeats`, `--threads`, `--idle-seconds`, `--memory-gb`, `--pue`.
