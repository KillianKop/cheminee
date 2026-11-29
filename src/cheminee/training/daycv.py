"""Cross-validation by day: does an input help on days the network has never seen?

The weather of a day is the same for every pilot who flew it. A network trained on one flight of a day and
tested on another one of the same day knows that day already: the split must be by DAY. The flying days are
grouped in folds with about the same number of flights; for each fold, the networks are trained without any
flight of its days and scored on every flight of its days. The folds are pooled, and the confidence intervals
resample the days.

The thermal rank (evaluate.py) compares a thermal with the ground around it at the same time and under the same
weather: inputs that describe the weather of the day do not change it. They change how strong the lift is: the
scores here are the agreement of the predicted lift index with the measured one, on every measured sample, on
the thermals only (climb rates) and on the low glides only.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from ..domain import Terrain
from .dataset import GLIDE, THERMAL, DatasetConfig, ThermalDataset, build_dataset
from .evaluate import EvalConfig, evaluate
from .train import TrainConfig, train


@dataclass
class DayCVConfig:
    n_folds: int = 5
    n_boot: int = 1000
    seed: int = 0


def complete_weather(igc_paths: list, keys: tuple[str, ...]) -> list:
    """The flights whose weather file has every hourly series of `keys` at every one of its points."""
    keep = []
    for path in igc_paths:
        sidecar = Path(path).with_suffix(".weather.json")
        if not sidecar.exists():
            continue
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        points = data.get("points", []) if isinstance(data, dict) else []
        if points and all(all(k in p["weather"].get("hourly", {}) for k in keys) for p in points):
            keep.append(path)
    return keep


def assign_day_folds(days: np.ndarray, cfg: DayCVConfig) -> dict[int, int]:
    """Fold of each day (ordinal) from the day of each FLIGHT: days taken from the most to the least flown,
    each into the fold with the fewest flights so far (ties at random)."""
    keys, counts = np.unique(days, return_counts=True)
    rng = np.random.default_rng(cfg.seed)
    order = np.lexsort((rng.random(len(keys)), -counts))
    load, folds = np.zeros(cfg.n_folds), {}
    for i in order:
        fold = int(np.argmin(load + 1e-9 * rng.random(cfg.n_folds)))
        folds[int(keys[i])] = fold
        load[fold] += counts[i]
    return folds


def _pearson(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(p, y)[0, 1]) if len(p) > 2 and np.std(p) > 0 and np.std(y) > 0 else float("nan")


SCORES = ("pearson", "pearson_thermals", "pearson_glides", "mae")


def lift_scores(p: np.ndarray, y: np.ndarray, kind: np.ndarray) -> dict:
    """Agreement of predicted and measured lift: on every measured sample, on thermals, on low glides."""
    th, gl = kind == THERMAL, kind == GLIDE
    return dict(
        pearson=_pearson(p, y),
        pearson_thermals=_pearson(p[th], y[th]),
        pearson_glides=_pearson(p[gl], y[gl]),
        mae=float(np.mean(np.abs(p - y))),
    )


def day_cv(
    terrain: Terrain,
    igc_paths: list,
    variants: dict[str, tuple[str, ...]],
    data_cfg: DatasetConfig,
    train_cfg: TrainConfig,
    eval_cfg: EvalConfig,
    cfg: DayCVConfig | None = None,
    out_dir: str = os.path.join("models", "local", "day_cv"),
    workers: int = 1,
    cache_dir: str | None = None,
    archs: dict[str, str] | None = None,
) -> dict:
    """Train and score every variant (name -> feature names) on every fold of days; returns the pooled scores
    with 95 % intervals, and the paired differences with the first variant (bootstrap over the days)."""
    from ..lift import HeuristicLift
    from ..lift import features as ft
    from ..lift.neural import NeuralFactory

    cfg = cfg or DayCVConfig()
    t0 = time.perf_counter()
    names = tuple(n for n in ft.FEATURE_NAMES if any(n in v for v in variants.values()))
    ds = build_dataset(terrain, igc_paths, replace(data_cfg, features=names))
    flights = np.unique(ds.group)
    day_of = {int(g): int(ds.day[ds.group == g][0]) for g in flights}
    folds = assign_day_folds(np.array([day_of[int(g)] for g in flights]), cfg)
    fold_of_flight = {g: folds[d] for g, d in day_of.items()}
    sizes = [sum(f == k for f in fold_of_flight.values()) for k in range(cfg.n_folds)]
    print(f"[day-cv] {len(flights)} flights on {len(folds)} days in {cfg.n_folds} folds, flights per fold {sizes}")
    os.makedirs(out_dir, exist_ok=True)
    pooled = {"pred": {}, "target": [], "kind": [], "day": []}
    sample_fold = np.array([fold_of_flight[int(g)] for g in ds.group])
    for k in range(cfg.n_folds):
        held = sorted(g for g, f in fold_of_flight.items() if f == k)
        train_mask = sample_fold != k
        models = {"heuristic": HeuristicLift}
        for name, feats in variants.items():
            cols = [names.index(n) for n in feats]
            sub = ThermalDataset(
                ds.X[train_mask][:, cols], ds.y[train_mask], ds.w[train_mask], ds.group[train_mask],
                ds.kind[train_mask], tuple(feats), ds.x_m[train_mask], ds.y_m[train_mask], ds.day[train_mask],
            )  # fmt: skip
            path = os.path.join(out_dir, f"fold{k}_{name}.pt")
            meta = {"dataset": asdict(replace(data_cfg, features=tuple(feats))), "day_cv": asdict(cfg), "fold": k}
            print(f"[day-cv] fold {k + 1}/{cfg.n_folds} {name}: {len(np.unique(sub.group))} training flights")
            if (archs or {}).get(name, "mlp") == "context":
                from .train import train_context

                train_context(sub, terrain, replace(train_cfg, test_fraction=0.0), None, path, meta)
            else:
                train(sub, replace(train_cfg, test_fraction=0.0), path, extra_meta=meta)
            models[name] = NeuralFactory(path)
        res = evaluate(terrain, igc_paths, models, eval_cfg, data_cfg, workers, held, cache_dir=cache_dir)
        for name in models:
            pooled["pred"].setdefault(name, []).append(res["pred"][name])
        pooled["target"].append(res["target"])
        pooled["kind"].append(res["kind"])
        pooled["day"].append(np.repeat([day_of[g] for g in res["flights"]], res["sizes"]))
        print(f"[day-cv] fold {k + 1}/{cfg.n_folds}: {len(held)} flights scored")
    y, kind, day = (np.concatenate(pooled[key]) for key in ("target", "kind", "day"))
    pred = {name: np.concatenate(p) for name, p in pooled["pred"].items()}
    result = dict(scores={}, n_samples=int(len(y)), n_flights=len(flights), n_days=len(folds), reference=None)
    ok = np.all([np.isfinite(p) for p in pred.values()], axis=0)
    y, kind, day = y[ok], kind[ok], day[ok]
    pred = {name: p[ok] for name, p in pred.items()}
    days = np.unique(day)
    rows = [np.flatnonzero(day == d) for d in days]
    rng = np.random.default_rng(cfg.seed)
    boot = [np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))]) for _ in range(cfg.n_boot)]
    ref = next(iter(variants))
    result["reference"] = ref
    for name, p in pred.items():
        s = lift_scores(p, y, kind)
        draws = {key: [] for key in SCORES}
        diffs = {key: [] for key in SCORES}
        for idx in boot:
            a = lift_scores(p[idx], y[idx], kind[idx])
            b = lift_scores(pred[ref][idx], y[idx], kind[idx])
            for key in SCORES:
                draws[key].append(a[key])
                diffs[key].append(a[key] - b[key])
        for key in SCORES:
            s[f"{key}_ci"] = tuple(np.nanpercentile(draws[key], [2.5, 97.5]))
            s[f"{key}_diff_ci"] = tuple(np.nanpercentile(diffs[key], [2.5, 97.5]))
        result["scores"][name] = s
    print(f"[day-cv] done in {time.perf_counter() - t0:.0f} s")
    return result


def print_day_cv(result: dict) -> None:
    ref = result["reference"]
    print(
        f"[day-cv] pooled: {result['n_flights']} flights, {result['n_days']} days, {result['n_samples']} samples, "
        "each scored by networks that never saw its day (95 % intervals: bootstrap over the days)"
    )
    w = max([28] + [len(name) + 2 for name in result["scores"]])
    print(f"{'model':<{w}}{'Pearson r':>22}{'r thermals':>22}{'r glides':>22}{'MAE':>22}")
    for name, s in result["scores"].items():
        cells = "".join(f"{s[k]:>7.3f} [{s[k + '_ci'][0]:.3f},{s[k + '_ci'][1]:.3f}]" for k in SCORES)
        print(f"{name:<{w}}{cells}")
    print(f"paired differences with {ref} (MAE: lower is better):")
    for name, s in result["scores"].items():
        if name in (ref, "heuristic"):
            continue
        parts = []
        for k in SCORES:
            lo, hi = s[k + "_diff_ci"]
            sign = -1 if k == "mae" else 1
            verdict = (
                "better" if sign * lo > 0 and sign * hi > 0 else "worse" if sign * hi < 0 and sign * lo < 0 else "n.s."
            )
            parts.append(f"{k} {s[k] - result['scores'][ref][k]:+.3f} [{lo:+.3f}, {hi:+.3f}] {verdict}")
        print(f"  {name}: " + "; ".join(parts))
