"""Energy meters.

Two backends:

* ``RaplMeter`` reads Intel/AMD RAPL counters from ``/sys/class/powercap`` (Linux, bare metal or
  VMs that expose them). This is a hardware measurement of CPU package energy.
* ``CpuTimeMeter`` estimates energy from the CPU time this process used, scaled by a per-core
  power figure (TDP divided by logical cores), optionally plus memory power. This is the
  Green Algorithms model (Lannelongue, Grealey and Inouye, Advanced Science, 2021). It works
  everywhere, including Google Colab, but it is a model, not a measurement. Results say which
  backend was used.

RAPL counts the whole CPU package, including other processes and idle power. ``benchmark``
can measure idle power first and subtract it (``idle_seconds``), which is the usual way to
report the energy a workload adds.

Since the PLATYPUS disclosure (CVE-2020-8694), Linux makes ``energy_uj`` readable by root
only. ``rapl_status`` explains why RAPL is not used, so a silent fallback never hides it.
"""

from __future__ import annotations

import glob
import os
import time
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class EnergyReading:
    joules: float
    seconds: float
    method: str  # "rapl" or "cpu-time-estimate"


# Green Algorithms memory power: 0.3725 W per GB of memory in use (Lannelongue et al., 2021).
MEMORY_W_PER_GB = 0.3725


class CpuTimeMeter:
    """Estimate energy as process CPU seconds x (TDP / logical cores) [+ memory GB x 0.3725 W x wall seconds].

    ``tdp_watts`` defaults to 85 W, a common fallback for unknown server CPUs. Pass the real TDP
    of your CPU for better estimates (``lscpu`` shows the model; the vendor lists its TDP).
    ``memory_gb`` adds memory power for the memory your process uses (0 = leave out).
    """

    method = "cpu-time-estimate"

    def __init__(self, tdp_watts: float = 85.0, logical_cores: Optional[int] = None, memory_gb: float = 0.0):
        self.tdp_watts = float(tdp_watts)
        self.cores = logical_cores or os.cpu_count() or 1
        self.memory_gb = float(memory_gb or 0.0)
        self._t0 = self._c0 = 0.0

    def start(self) -> None:
        self._c0 = time.process_time()
        self._t0 = time.perf_counter()

    def stop(self) -> EnergyReading:
        cpu = time.process_time() - self._c0
        wall = time.perf_counter() - self._t0
        joules = cpu * (self.tdp_watts / self.cores) + self.memory_gb * MEMORY_W_PER_GB * wall
        return EnergyReading(joules=joules, seconds=wall, method=self.method)


class RaplMeter:
    """Read package energy from RAPL powercap counters. Handles counter wrap-around."""

    method = "rapl"

    def __init__(self, root: str = "/sys/class/powercap"):
        self.domains: List[str] = sorted(
            d for d in glob.glob(os.path.join(root, "intel-rapl:*"))
            if os.path.basename(d).count(":") == 1  # package level only, not sub-domains
        )
        self._start: List[int] = []
        self._t0 = 0.0

    @staticmethod
    def available(root: str = "/sys/class/powercap") -> bool:
        for d in glob.glob(os.path.join(root, "intel-rapl:*")):
            try:
                with open(os.path.join(d, "energy_uj")) as f:
                    int(f.read())
                return True
            except (OSError, ValueError):
                continue
        return False

    def _read(self) -> List[int]:
        values = []
        for d in self.domains:
            with open(os.path.join(d, "energy_uj")) as f:
                values.append(int(f.read()))
        return values

    def _max(self, d: str) -> int:
        try:
            with open(os.path.join(d, "max_energy_range_uj")) as f:
                return int(f.read())
        except (OSError, ValueError):
            return 2**32

    def start(self) -> None:
        self._start = self._read()
        self._t0 = time.perf_counter()

    def stop(self) -> EnergyReading:
        end = self._read()
        wall = time.perf_counter() - self._t0
        total_uj = 0
        for d, a, b in zip(self.domains, self._start, end):
            total_uj += b - a if b >= a else (self._max(d) - a) + b
        return EnergyReading(joules=total_uj / 1e6, seconds=wall, method=self.method)


def rapl_status(root: str = "/sys/class/powercap") -> dict:
    """Whether RAPL can be used here, and if not, why (missing, or present but not readable)."""
    dirs = [d for d in glob.glob(os.path.join(root, "intel-rapl:*")) if os.path.basename(d).count(":") == 1]
    if not dirs:
        return {"available": False, "reason": "no RAPL counters (typical in VMs, containers, Colab and macOS)"}
    denied = False
    for d in dirs:
        try:
            with open(os.path.join(d, "energy_uj")) as f:
                int(f.read())
            names = []
            for x in dirs:
                try:
                    with open(os.path.join(x, "name")) as nf:
                        names.append(nf.read().strip())
                except OSError:
                    names.append(os.path.basename(x))
            return {"available": True, "reason": "ok", "domains": names}
        except PermissionError:
            denied = True
        except (OSError, ValueError):
            continue
    if denied:
        return {"available": False, "reason": "RAPL counters exist but are readable by root only (Linux restricts them since CVE-2020-8694). Run as root or grant read access to /sys/class/powercap/intel-rapl:*/energy_uj."}
    return {"available": False, "reason": "RAPL counters could not be read"}


def make_meter(energy: str = "auto", tdp_watts: float = 85.0, memory_gb: float = 0.0, rapl_root: str = "/sys/class/powercap"):
    """Return a meter. ``energy`` is "auto", "rapl" or "cpu-time"."""
    if energy == "rapl" or (energy == "auto" and RaplMeter.available(rapl_root)):
        return RaplMeter(rapl_root)
    if energy in ("auto", "cpu-time", "tdp"):
        return CpuTimeMeter(tdp_watts=tdp_watts, memory_gb=memory_gb)
    raise ValueError(f"Unknown energy backend: {energy!r}. Use 'auto', 'rapl' or 'cpu-time'.")
