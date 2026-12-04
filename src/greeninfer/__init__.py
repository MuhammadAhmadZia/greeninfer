"""greeninfer: latency, energy, CO2 and cost per prediction for tree models and beyond."""

from .bench import BatchResult, BenchmarkResult, benchmark, environment
from .energy import MEMORY_W_PER_GB, CpuTimeMeter, RaplMeter, make_meter, rapl_status
from .models import load_model, model_info, predict_fn, set_threads

__all__ = [
    "benchmark", "BenchmarkResult", "BatchResult", "environment",
    "CpuTimeMeter", "RaplMeter", "make_meter", "rapl_status", "MEMORY_W_PER_GB",
    "load_model", "model_info", "predict_fn", "set_threads",
]
__version__ = "0.1.0"
