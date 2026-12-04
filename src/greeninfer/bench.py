"""Core benchmark."""

from __future__ import annotations

import csv
import json
import os
import platform
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from .energy import make_meter, rapl_status
from .models import model_info, predict_fn as _predict_fn, set_threads

# World average carbon intensity of electricity, about 473 gCO2e/kWh (Ember data as shipped in
# CO2.js, 2026). Pass your country's or cloud region's value for real results.
DEFAULT_GRID_G_PER_KWH = 473.0


@dataclass
class BatchResult:
    model: str
    batch_size: int
    calls: int
    rows: int
    latency_ms_p50: float
    latency_ms_p95: float
    latency_ms_p99: float
    latency_ms_mean: float
    us_per_row: float
    rows_per_sec: float
    joules_per_1k: float
    wh_per_1m: float
    g_co2_per_1m: float
    usd_per_1m: Optional[float]
    energy_method: str
    repeats: int = 1
    us_per_row_min: Optional[float] = None
    us_per_row_max: Optional[float] = None
    joules_per_1k_min: Optional[float] = None
    joules_per_1k_max: Optional[float] = None
    joules_per_1k_gross: Optional[float] = None
    idle_watts: Optional[float] = None
    threads: Optional[int] = None


@dataclass
class BenchmarkResult:
    results: List[BatchResult]
    environment: Dict[str, Any]
    models: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    settings: Dict[str, Any] = field(default_factory=dict)

    def rows(self) -> List[Dict[str, Any]]:
        return [asdict(r) for r in self.results]

    def to_dataframe(self):
        import pandas as pd
        return pd.DataFrame(self.rows())

    def to_csv(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        rows = self.rows()
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        return path

    def to_json(self, path: Optional[str] = None) -> str:
        data = json.dumps({"results": self.rows(), "environment": self.environment, "models": self.models, "settings": self.settings}, indent=2, default=str)
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w") as f:
                f.write(data)
        return data

    def summary(self) -> str:
        head = f"{'model':<18}{'batch':>7}{'p50 ms':>10}{'p95 ms':>10}{'us/row':>10}{'rows/s':>12}{'J/1k':>10}{'Wh/1M':>10}{'gCO2/1M':>10}{'$/1M':>10}"
        lines = [head, "-" * len(head)]
        for r in self.results:
            usd = f"{r.usd_per_1m:.4f}" if r.usd_per_1m is not None else "-"
            lines.append(f"{r.model[:17]:<18}{r.batch_size:>7}{r.latency_ms_p50:>10.3f}{r.latency_ms_p95:>10.3f}{r.us_per_row:>10.2f}{r.rows_per_sec:>12.0f}{r.joules_per_1k:>10.3f}{r.wh_per_1m:>10.3f}{r.g_co2_per_1m:>10.3f}{usd:>10}")
        method = self.results[0].energy_method if self.results else "-"
        lines.append("")
        reps = self.settings.get("repeats", 1)
        if reps and reps > 1:
            spread = max(((r.us_per_row_max or 0) - (r.us_per_row_min or 0)) / r.us_per_row for r in self.results if r.us_per_row) if self.results else 0
            lines.append(f"Each row is the median of {reps} repeats. Largest spread in us/row between repeats: {spread * 100:.0f}%."
                         + (" Over 10%: close other programs, fix the CPU frequency, or raise min_seconds." if spread > 0.1 else ""))
        lines.append(f"Energy method: {method}. Grid intensity: {self.settings.get('grid_g_per_kwh')} gCO2/kWh. PUE: {self.settings.get('pue', 1.0)}. "
                     f"CPU: {self.environment.get('cpu')} ({self.environment.get('logical_cores')} logical cores, governor {self.environment.get('cpu_governor') or 'unknown'}).")
        if method == "cpu-time-estimate":
            lines.append(f"Estimate = process CPU time x {self.settings.get('tdp_watts')} W TDP / logical cores (Green Algorithms model). "
                         f"RAPL not used: {self.environment.get('rapl', {}).get('reason', 'not requested')}.")
        elif method == "rapl" and self.results and self.results[0].idle_watts is not None:
            lines.append(f"RAPL package energy with idle power ({self.results[0].idle_watts:.1f} W) subtracted. Gross values are in joules_per_1k_gross.")
        return "\n".join(lines)


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _read(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def environment() -> Dict[str, Any]:
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": _cpu_name(),
        "logical_cores": os.cpu_count(),
        "numpy": np.__version__,
        "colab": "COLAB_RELEASE_TAG" in os.environ or os.path.exists("/content"),
        # Frequency scaling and thread settings change latency more than most model changes do.
        "cpu_governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "cpu_max_mhz": (lambda v: round(int(v) / 1000) if v and v.isdigit() else None)(_read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq")),
        "threads_env": {k: os.environ[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS") if k in os.environ},
        "rapl": rapl_status(),
    }
    for lib in ("xgboost", "lightgbm", "catboost", "sklearn"):
        try:
            m = __import__(lib)
            env[lib] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001
            pass
    return env


def _pct(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def benchmark(
    models: Any,
    X: Any,
    batch_sizes: Iterable[int] = (1, 32, 1024),
    *,
    min_seconds: float = 2.0,
    max_calls: int = 20000,
    warmup: int = 20,
    repeats: int = 3,
    energy: str = "auto",
    tdp_watts: float = 85.0,
    memory_gb: float = 0.0,
    idle_seconds: float = 2.0,
    pue: float = 1.0,
    grid_g_per_kwh: float = DEFAULT_GRID_G_PER_KWH,
    usd_per_hour: Optional[float] = None,
    n_threads: Optional[int] = None,
    predict_fn: Optional[Callable] = None,
    seed: int = 0,
    rapl_root: str = "/sys/class/powercap",
) -> BenchmarkResult:
    """Benchmark one model or a dict of {name: model} on rows of X.

    For each batch size, the model is called repeatedly on random batches drawn from X for at least
    ``min_seconds`` (or ``max_calls`` calls). This timed loop runs ``repeats`` times; reported values
    are medians, with the min and max across repeats. Energy is measured over the same loops.

    repeats: independent timed runs per batch size (3 by default) so you can see run-to-run spread.
    idle_seconds: with RAPL, seconds of idle measurement before each model; idle power is subtracted
        so results show the energy the inference adds (0 to report gross package energy).
    memory_gb: add memory power to the CPU-time estimate (Green Algorithms, 0.3725 W/GB).
    pue: data-centre Power Usage Effectiveness applied to energy, CO2 (1.0 for a laptop; cloud
        providers publish theirs, often 1.1 to 1.2).
    n_threads: set the library's prediction threads (XGBoost, LightGBM, CatBoost, scikit-learn n_jobs).
        Batch-of-one latency depends strongly on this; record it either way.
    usd_per_hour: price of the machine (for example your cloud instance) to compute $ per million predictions.
    grid_g_per_kwh: carbon intensity of the electricity grid where the model runs.
    """
    if not isinstance(models, dict):
        models = {type(models).__name__: models}
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    X = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be 2-dimensional (rows x features)")
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    results: List[BatchResult] = []
    infos: Dict[str, Dict[str, Any]] = {}

    for name, model in models.items():
        if n_threads is not None and predict_fn is None:
            set_threads(model, n_threads)
        fn = predict_fn or _predict_fn(model, n_threads=n_threads)[0]
        infos[name] = model_info(model)

        # Idle power (RAPL only): what the package draws when this process does nothing.
        idle_w = None
        probe = make_meter(energy, tdp_watts, memory_gb, rapl_root)
        if probe.method == "rapl" and idle_seconds > 0:
            probe.start()
            time.sleep(idle_seconds)
            r = probe.stop()
            idle_w = r.joules / r.seconds if r.seconds > 0 else 0.0

        for bs in batch_sizes:
            bs = int(bs)
            if bs < 1:
                raise ValueError("batch sizes must be >= 1")
            # pre-build batches so slicing cost is not timed
            pool_size = 64
            batches = []
            for _ in range(pool_size):
                idx = rng.integers(0, n, size=bs)
                batches.append(np.ascontiguousarray(X[idx]))
            for i in range(warmup):
                fn(batches[i % pool_size])

            all_lat: List[float] = []
            runs = []
            method = "-"
            for _ in range(repeats):
                meter = make_meter(energy, tdp_watts, memory_gb, rapl_root)
                latencies: List[float] = []
                calls = 0
                meter.start()
                t_start = time.perf_counter()
                while True:
                    b = batches[calls % pool_size]
                    t0 = time.perf_counter()
                    fn(b)
                    latencies.append(time.perf_counter() - t0)
                    calls += 1
                    if calls >= max_calls or (time.perf_counter() - t_start) >= min_seconds:
                        break
                reading = meter.stop()
                method = reading.method
                rows = calls * bs
                busy = sum(latencies)
                gross = reading.joules
                net = max(0.0, gross - idle_w * reading.seconds) if idle_w is not None else gross
                runs.append({"calls": calls, "rows": rows, "busy": busy, "us_per_row": busy / rows * 1e6,
                             "j_per_row": net / rows if rows else 0.0, "gross_j_per_row": gross / rows if rows else 0.0})
                all_lat.extend(latencies)

            med = lambda key: statistics.median(r[key] for r in runs)  # noqa: E731
            rows = sum(r["rows"] for r in runs)
            calls = sum(r["calls"] for r in runs)
            us_per_row = med("us_per_row")
            rows_per_sec = 1e6 / us_per_row if us_per_row > 0 else float("inf")
            j_per_row = med("j_per_row") * pue
            wh_per_1m = j_per_row * 1e6 / 3600.0
            usd = (usd_per_hour / 3600.0) / rows_per_sec * 1e6 if usd_per_hour else None
            results.append(BatchResult(
                model=name,
                batch_size=bs,
                calls=calls,
                rows=rows,
                latency_ms_p50=_pct(all_lat, 50) * 1e3,
                latency_ms_p95=_pct(all_lat, 95) * 1e3,
                latency_ms_p99=_pct(all_lat, 99) * 1e3,
                latency_ms_mean=statistics.fmean(all_lat) * 1e3,
                us_per_row=us_per_row,
                rows_per_sec=rows_per_sec,
                joules_per_1k=j_per_row * 1000,
                wh_per_1m=wh_per_1m,
                g_co2_per_1m=wh_per_1m / 1000.0 * grid_g_per_kwh,
                usd_per_1m=usd,
                energy_method=method,
                repeats=repeats,
                us_per_row_min=min(r["us_per_row"] for r in runs),
                us_per_row_max=max(r["us_per_row"] for r in runs),
                joules_per_1k_min=min(r["j_per_row"] for r in runs) * pue * 1000,
                joules_per_1k_max=max(r["j_per_row"] for r in runs) * pue * 1000,
                joules_per_1k_gross=med("gross_j_per_row") * pue * 1000 if idle_w is not None else None,
                idle_watts=idle_w,
                threads=n_threads,
            ))
    settings = {"batch_sizes": list(batch_sizes), "min_seconds": min_seconds, "max_calls": max_calls, "warmup": warmup,
                "repeats": repeats, "energy": energy, "tdp_watts": tdp_watts, "memory_gb": memory_gb, "idle_seconds": idle_seconds,
                "pue": pue, "grid_g_per_kwh": grid_g_per_kwh, "usd_per_hour": usd_per_hour, "n_threads": n_threads}
    return BenchmarkResult(results=results, environment=environment(), models=infos, settings=settings)
