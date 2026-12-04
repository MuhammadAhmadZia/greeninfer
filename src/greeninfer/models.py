"""Helpers to load models and get a fast predict function plus basic model facts."""

from __future__ import annotations

import os
import pickle
from typing import Any, Callable, Dict, Tuple


def set_threads(model: Any, n: int) -> None:
    """Set prediction threads where the library keeps it on the model object."""
    mod = type(model).__module__
    name = type(model).__name__
    try:
        if mod.startswith("xgboost") and name == "Booster":
            model.set_param({"nthread": int(n)})
        elif mod.startswith("xgboost"):
            model.set_params(n_jobs=int(n))
            model.get_booster().set_param({"nthread": int(n)})
        elif mod.startswith("lightgbm") and name != "Booster":
            model.set_params(n_jobs=int(n))
        elif mod.startswith("sklearn") and "n_jobs" in model.get_params():
            model.set_params(n_jobs=int(n))
    except Exception:  # noqa: BLE001 - best effort
        pass


def predict_fn(model: Any, n_threads: Any = None) -> Tuple[Callable, str]:
    """Return (callable, library) for a model. Uses the fastest standard path per library.

    XGBoost Booster uses ``inplace_predict`` (no DMatrix construction per call). LightGBM Booster and
    CatBoost take the thread count as a predict argument, so it is bound here.
    """
    mod = type(model).__module__
    name = type(model).__name__
    if mod.startswith("xgboost") and name == "Booster":
        if hasattr(model, "inplace_predict"):
            return model.inplace_predict, "xgboost"
        import xgboost as xgb  # pragma: no cover
        return (lambda X: model.predict(xgb.DMatrix(X))), "xgboost"
    if mod.startswith("lightgbm") and name == "Booster":
        if n_threads:
            return (lambda X: model.predict(X, num_threads=int(n_threads))), "lightgbm"
        return model.predict, "lightgbm"
    if mod.startswith("catboost"):
        if n_threads:
            return (lambda X: model.predict(X, thread_count=int(n_threads))), "catboost"
        return model.predict, "catboost"
    if mod.startswith("xgboost"):
        return model.predict, "xgboost"
    if mod.startswith("lightgbm"):
        return model.predict, "lightgbm"
    if mod.startswith("sklearn"):
        return model.predict, "sklearn"
    if hasattr(model, "predict"):
        return model.predict, mod.split(".")[0] or "unknown"
    if callable(model):
        return model, "callable"
    raise TypeError("Model has no predict method and is not callable. Pass predict_fn= explicitly.")


def model_info(model: Any) -> Dict[str, Any]:
    """Best-effort facts: library, number of trees, size in bytes when serialized."""
    info: Dict[str, Any] = {"class": f"{type(model).__module__}.{type(model).__name__}"}
    try:
        mod = type(model).__module__
        if mod.startswith("xgboost"):
            booster = model.get_booster() if hasattr(model, "get_booster") else model
            info["rounds"] = int(booster.num_boosted_rounds())
            # get_dump is slow on very large models; count trees from it only when it is cheap.
            info["trees"] = len(booster.get_dump()) if info["rounds"] <= 5000 else None
            try:
                raw = booster.save_raw(raw_format="ubj")
            except TypeError:  # older xgboost
                raw = booster.save_raw()
            info["size_bytes"] = len(raw)
        elif mod.startswith("lightgbm"):
            booster = model.booster_ if hasattr(model, "booster_") else model
            info["trees"] = booster.num_trees()
            info["size_bytes"] = len(booster.model_to_string().encode())
        elif mod.startswith("catboost"):
            info["trees"] = model.tree_count_
            info["size_bytes"] = len(pickle.dumps(model))
        else:
            if hasattr(model, "n_iter_"):
                info["iterations"] = int(model.n_iter_)
            if hasattr(model, "n_estimators"):
                info["trees"] = int(getattr(model, "n_estimators"))
            info["size_bytes"] = len(pickle.dumps(model))
    except Exception:  # noqa: BLE001 - facts are optional
        pass
    return info


def load_model(path: str, kind: str = "auto") -> Any:
    """Load a saved model. kind: auto, xgboost, lightgbm, catboost, joblib, pickle.

    Security note: joblib and pickle files can run code when loaded. Only load files you trust.
    """
    ext = os.path.splitext(path)[1].lower()
    if kind == "auto":
        kind = {".json": "xgboost", ".ubj": "xgboost", ".txt": "lightgbm", ".cbm": "catboost",
                ".joblib": "joblib", ".pkl": "pickle", ".pickle": "pickle"}.get(ext, "")
        if not kind:
            raise ValueError(f"Cannot guess model type from {ext!r}. Pass --kind.")
    if kind == "xgboost":
        import xgboost as xgb
        b = xgb.Booster()
        b.load_model(path)
        return b
    if kind == "lightgbm":
        import lightgbm as lgb
        return lgb.Booster(model_file=path)
    if kind == "catboost":
        from catboost import CatBoost
        m = CatBoost()
        m.load_model(path)
        return m
    if kind == "joblib":
        import joblib
        return joblib.load(path)
    if kind == "pickle":
        with open(path, "rb") as f:
            return pickle.load(f)
    raise ValueError(f"Unknown kind {kind!r}")
