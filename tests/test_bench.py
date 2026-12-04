import json
import os

import numpy as np
import pytest

from greeninfer import CpuTimeMeter, RaplMeter, benchmark, load_model, make_meter
from greeninfer.cli import main


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2000, 12)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] * X[:, 2] > 0).astype(int)
    return X, y


def test_sklearn_and_callable(data):
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, y = data
    m = HistGradientBoostingClassifier(max_iter=30).fit(X, y)
    res = benchmark({"hgb": m, "fn": lambda b: b.sum(axis=1)}, X, batch_sizes=(1, 64), min_seconds=0.1, energy="cpu-time")
    assert len(res.results) == 4
    for r in res.results:
        assert r.rows == r.calls * r.batch_size
        assert r.latency_ms_p50 > 0 and r.rows_per_sec > 0
        assert r.joules_per_1k >= 0 and r.g_co2_per_1m >= 0
        assert r.energy_method == "cpu-time-estimate"
    hgb = [r for r in res.results if r.model == "hgb"]
    assert hgb[1].us_per_row < hgb[0].us_per_row, "batching should lower per-row cost"
    assert "size_bytes" in res.models["hgb"]
    assert "hgb" in res.summary()


def test_cost_per_million(data):
    X, _ = data
    res = benchmark(lambda b: b[:, 0] > 0, X, batch_sizes=(256,), min_seconds=0.05, usd_per_hour=0.10)
    r = res.results[0]
    expected = 0.10 / 3600 / r.rows_per_sec * 1e6
    assert r.usd_per_1m == pytest.approx(expected)


def test_xgboost_lightgbm_files(tmp_path, data):
    xgb = pytest.importorskip("xgboost")
    lgb = pytest.importorskip("lightgbm")
    X, y = data
    xm = xgb.XGBClassifier(n_estimators=20, max_depth=3).fit(X, y)
    xpath = tmp_path / "m.json"
    xm.save_model(xpath)
    lm = lgb.LGBMClassifier(n_estimators=20, verbose=-1).fit(X, y)
    lpath = tmp_path / "m.txt"
    lm.booster_.save_model(str(lpath))
    res = benchmark({"xgb": load_model(str(xpath)), "lgb": load_model(str(lpath))}, X, batch_sizes=(1,), min_seconds=0.05)
    assert {r.model for r in res.results} == {"xgb", "lgb"}
    assert res.models["xgb"]["trees"] == 20
    assert res.models["lgb"]["trees"] == 20


def test_cli_saves_files(tmp_path, data):
    from sklearn.ensemble import HistGradientBoostingRegressor
    import joblib
    X, y = data
    mpath = tmp_path / "m.joblib"
    joblib.dump(HistGradientBoostingRegressor(max_iter=10).fit(X, y), mpath)
    csv_path = tmp_path / "rows.csv"
    header = ",".join([f"f{i}" for i in range(X.shape[1])] + ["target"])
    np.savetxt(csv_path, np.column_stack([X[:300], y[:300]]), delimiter=",", header=header, comments="")
    out_csv = tmp_path / "out" / "res.csv"
    out_json = tmp_path / "out" / "res.json"
    assert main(["bench", "--model", str(mpath), "--data", str(csv_path), "--drop", "target", "--batch-sizes", "1,8",
                 "--seconds", "0.05", "--csv", str(out_csv), "--json", str(out_json)]) == 0
    assert out_csv.exists()
    payload = json.loads(out_json.read_text())
    assert len(payload["results"]) == 2 and "environment" in payload


def test_rapl_meter_with_fake_sysfs(tmp_path):
    d = tmp_path / "intel-rapl:0"
    d.mkdir()
    (d / "energy_uj").write_text("1000000")
    (d / "max_energy_range_uj").write_text("2000000")
    sub = tmp_path / "intel-rapl:0:0"
    sub.mkdir()
    (sub / "energy_uj").write_text("5")
    assert RaplMeter.available(str(tmp_path))
    m = RaplMeter(str(tmp_path))
    assert len(m.domains) == 1, "sub-domains are ignored"
    m.start()
    (d / "energy_uj").write_text("500000")  # wrapped around
    r = m.stop()
    assert r.joules == pytest.approx(1.5)


def test_make_meter_choices():
    assert isinstance(make_meter("cpu-time"), CpuTimeMeter)
    with pytest.raises(ValueError):
        make_meter("magic")


# ---- Re-check (Dec 2026) ----

def test_repeats_report_median_and_spread(data):
    X, _ = data
    res = benchmark(lambda b: b.sum(axis=1), X, batch_sizes=(16,), min_seconds=0.03, repeats=4, energy="cpu-time")
    r = res.results[0]
    assert r.repeats == 4
    assert r.us_per_row_min <= r.us_per_row <= r.us_per_row_max
    assert r.joules_per_1k_min <= r.joules_per_1k <= r.joules_per_1k_max
    assert "median of 4 repeats" in res.summary()
    with pytest.raises(ValueError):
        benchmark(lambda b: b, X, batch_sizes=(1,), repeats=0)


def test_rapl_idle_power_is_subtracted(tmp_path, data, monkeypatch):
    """A fake package that draws 10 W idle: the busy loop adds CPU work on top; net = gross - idle."""
    import time as _t
    from greeninfer import energy as E
    d = tmp_path / "intel-rapl:0"
    d.mkdir()
    (d / "energy_uj").write_text("0")
    t0 = _t.perf_counter()
    monkeypatch.setattr(E.RaplMeter, "_read", lambda self: [int((_t.perf_counter() - t0) * 10 * 1e6)])
    X, _ = data
    res = benchmark(lambda b: b.sum(axis=1), X, batch_sizes=(8,), min_seconds=0.05, repeats=1, idle_seconds=0.1, rapl_root=str(tmp_path))
    r = res.results[0]
    assert r.energy_method == "rapl"
    assert r.idle_watts == pytest.approx(10, rel=0.05)
    assert r.joules_per_1k == pytest.approx(0, abs=r.joules_per_1k_gross * 0.1), "only idle power: almost nothing added"
    assert r.joules_per_1k_gross > 0
    assert "idle power" in res.summary()


def test_rapl_status_explains_why(tmp_path, monkeypatch):
    from greeninfer import rapl_status
    assert rapl_status(str(tmp_path))["available"] is False
    d = tmp_path / "intel-rapl:0"
    d.mkdir()
    (d / "energy_uj").write_text("1")
    (d / "name").write_text("package-0")
    assert rapl_status(str(tmp_path)) == {"available": True, "reason": "ok", "domains": ["package-0"]}
    import builtins
    real_open = builtins.open
    def deny(path, *a, **k):
        if str(path).endswith("energy_uj"):
            raise PermissionError(13, "Permission denied")
        return real_open(path, *a, **k)
    monkeypatch.setattr(builtins, "open", deny)
    s = rapl_status(str(tmp_path))
    assert s["available"] is False and "root" in s["reason"]


def test_memory_power_and_pue(data):
    from greeninfer import MEMORY_W_PER_GB
    m = CpuTimeMeter(tdp_watts=0.0, memory_gb=8)
    m.start()
    import time as _t
    _t.sleep(0.05)
    r = m.stop()
    assert r.joules == pytest.approx(8 * MEMORY_W_PER_GB * r.seconds)
    X, _ = data
    f = lambda b: b.sum(axis=1)  # noqa: E731
    a = benchmark(f, X, batch_sizes=(64,), min_seconds=0.05, repeats=1, energy="cpu-time", pue=1.0, seed=1)
    b = benchmark(f, X, batch_sizes=(64,), min_seconds=0.05, repeats=1, energy="cpu-time", pue=2.0, seed=1)
    assert b.results[0].g_co2_per_1m > a.results[0].g_co2_per_1m * 1.3, "PUE scales energy and CO2"
    assert b.settings["pue"] == 2.0


def test_thread_control(data):
    xgb = pytest.importorskip("xgboost")
    lgb = pytest.importorskip("lightgbm")
    from greeninfer import set_threads, predict_fn
    X, y = data
    xm = xgb.XGBClassifier(n_estimators=5, max_depth=2).fit(X, y)
    set_threads(xm, 1)
    assert xm.get_params()["n_jobs"] == 1
    lb = lgb.LGBMClassifier(n_estimators=5, verbose=-1).fit(X, y).booster_
    fn, lib = predict_fn(lb, n_threads=1)
    assert lib == "lightgbm" and fn(X[:3]).shape == (3,)
    res = benchmark({"xgb": xm}, X, batch_sizes=(1,), min_seconds=0.02, repeats=1, n_threads=1)
    assert res.results[0].threads == 1 and res.settings["n_threads"] == 1
    assert res.models["xgb"]["rounds"] == 5


def test_environment_records_what_changes_latency():
    from greeninfer import environment
    env = environment()
    for k in ("cpu_governor", "threads_env", "rapl"):
        assert k in env
    assert "reason" in env["rapl"]
