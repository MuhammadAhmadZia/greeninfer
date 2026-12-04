---
name: gbdt-inference-benchmark
description: "Benchmarks and reduces latency, energy, CO2 and cost per prediction of XGBoost, LightGBM, CatBoost and sklearn models with greeninfer. Use for green AI research or cheaper model serving."
license: MIT
metadata:
  author: Muhammad Ahmad Zia (https://www.ahmadzia.com)
  version: "0.1.0"
  companion-package: greeninfer (PyPI)
---

# GBDT inference benchmark

Measure what each prediction costs in time, energy, CO2 and money, then cut it without losing accuracy.

## Step 1: Set up a fair run

- Prefer Google Colab or a fixed Linux machine. On Colab, save data, models and results to Google Drive so a disconnect does not lose work, and skip steps whose outputs already exist.
- Use public datasets that need no login unless the user provides data.
- Install: `pip install greeninfer xgboost lightgbm scikit-learn` (add `catboost` if needed).
- Fix thread counts for every model with `n_threads=` (greeninfer sets `nthread`, `n_jobs`, `num_threads` or `thread_count` for the library) and report them.
- Use the same test rows for every model.

## Step 2: Benchmark

```python
from greeninfer import benchmark
res = benchmark(models_dict, X_test, batch_sizes=(1, 8, 64, 512, 2048),
                min_seconds=3, repeats=5, n_threads=<threads>, tdp_watts=<CPU TDP>,
                grid_g_per_kwh=<grid intensity>, pue=<1.0 local, provider PUE on cloud>, usd_per_hour=<machine price>)
print(res.summary())
res.to_csv(f"{OUT}/results.csv"); res.to_json(f"{OUT}/results.json")
```

- Batch size 1 matters for real-time serving (checkout, fraud checks, recommendations on page load). Large batches matter for nightly scoring. Always include both.
- `repeats` runs the timed loop several times; report the median and the min-max spread it returns. If the summary warns of over 10% spread, rerun on a quieter machine.
- On bare-metal Linux with root, RAPL measures energy and idle power is subtracted automatically; elsewhere (Colab) the energy is the Green Algorithms CPU-time estimate. Check `res.environment['rapl']['reason']` and state the method.
- Record accuracy (AUC, F1, RMSE) for the same models in the same table: speed without accuracy is meaningless.

## Step 3: Read the energy number honestly

- `rapl` means measured CPU package energy (Linux with powercap access).
- `cpu-time-estimate` means CPU time x TDP / cores: a model, good for comparing runs on the same machine, not an absolute figure. Say this in any write-up, with the TDP used.
- Grid intensity changes CO2 a lot: state the value and its source. Do not invent it; ask the user for their country or region, or look up a current figure.

## Step 4: Make inference cheaper

Try these in order and re-benchmark after each, checking accuracy stays within the user's tolerance:

1. **Batch requests** where latency allows (micro-batching a few milliseconds of traffic).
2. **Fewer trees:** early stopping on a validation set; often a large share of trees add almost nothing.
3. **Shallower trees or fewer leaves** (`max_depth`, `num_leaves`).
4. **Fewer features:** drop features with near-zero importance; less data to move per row.
5. **Threads:** for single-row latency, 1 thread is often fastest; for big batches, use physical cores.
6. **Compile the model** with a tree compiler (for example Treelite, or lleaves for LightGBM) or convert to ONNX, then benchmark again. Verify predictions match the original within tolerance.
7. **Library choice:** compare XGBoost, LightGBM and CatBoost at the same accuracy; rankings often flip between batch size 1 and large batches.

## Step 5: Report

Give a table per model and batch size with accuracy, p50 and p95 latency, microseconds per row, energy per 1,000 predictions, CO2 and cost per million, plus the environment (CPU, cores, threads, library versions, energy method, TDP, grid intensity). Recommend a configuration for the user's serving pattern, with the trade-off stated in one line.

For a paper, add a reproducibility note: hardware, software versions, seeds, number of repeats, and that the code and results files are saved.
