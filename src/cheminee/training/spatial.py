"""Spatial cross-validation: how well a network does on ground it has never seen.

The map is cut in square blocks (30 km by default), grouped in folds with about the same number of thermals.
For each fold, the networks are trained without any sample inside its blocks or within `buffer_m` of them, then
scored on the thermals and low glides inside its blocks only. Thermals of nearby flights share their places
(spots, ridges): a random split of the flights puts the same spots in training and test, and scores the
memory of the spots as much as the understanding of the terrain. Holding out whole areas measures the second
one: what to expect over ground the network was not trained on (Roberts et al. 2017, Cross-validation
strategies for data with temporal, spatial, hierarchical, or phylogenetic structure, Ecography 40, 913-929).
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, replace

import numpy as np

from ..domain import Terrain
from .dataset import BACKGROUND, THERMAL, DatasetConfig, ThermalDataset, build_dataset
from .evaluate import EvalConfig, _bootstrap, _scores, evaluate, print_scores
from .train import TrainConfig, train


@dataclass
class SpatialConfig:
    block_m: float = 30000.0  # larger than a flying site: a held-out block holds out whole massifs
    n_folds: int = 5
    buffer_m: float = 3000.0  # no training sample this close to a held-out block (ranking disc radius)
    seed: int = 0


def blocks_of(x, y, block_m: float) -> np.ndarray:
    """(n, 2) integer block indices of metric positions."""
    return np.stack([np.floor(np.asarray(x) / block_m), np.floor(np.asarray(y) / block_m)], axis=1).astype(int)


def assign_folds(x_thermals, y_thermals, cfg: SpatialConfig) -> dict[tuple[int, int], int]:
    """Fold of each block holding thermals: blocks taken from the most to the least thermals, each into the fold
    with the fewest thermals so far (ties broken at random), so the folds hold about as many thermals."""
    keys, counts = np.unique(blocks_of(x_thermals, y_thermals, cfg.block_m), axis=0, return_counts=True)
    rng = np.random.default_rng(cfg.seed)
    order = np.lexsort((rng.random(len(counts)), -counts))
    load, folds = np.zeros(cfg.n_folds), {}
    for i in order:
        fold = int(np.argmin(load + 1e-9 * rng.random(cfg.n_folds)))
        folds[(int(keys[i, 0]), int(keys[i, 1]))] = fold
        load[fold] += counts[i]
    return folds


def in_fold(x, y, folds: dict, fold: int, block_m: float) -> np.ndarray:
    b = blocks_of(x, y, block_m)
    return np.array([folds.get((int(i), int(j)), -1) == fold for i, j in b], dtype=bool)


def near_fold(x, y, folds: dict, fold: int, cfg: SpatialConfig) -> np.ndarray:
    """Inside a block of the fold or within buffer_m of one (square buffer: it holds the round one)."""
    x, y, b = np.asarray(x), np.asarray(y), cfg.buffer_m
    near = np.zeros(len(x), dtype=bool)
    for dx in (-b, 0.0, b):
        for dy in (-b, 0.0, b):
            near |= in_fold(x + dx, y + dy, folds, fold, cfg.block_m)
    return near


def spatial_cv(
    terrain: Terrain,
    igc_paths: list,
    variants: dict[str, tuple[str, ...]],
    data_cfg: DatasetConfig,
    train_cfg: TrainConfig,
    eval_cfg: EvalConfig,
    cfg: SpatialConfig | None = None,
    out_dir: str = os.path.join("models", "local", "spatial_cv"),
    workers: int = 1,
    cache_dir: str | None = None,
    archs: dict[str, str] | None = None,
) -> dict:
    """Train and score every variant (name -> feature names; `archs`: name -> "mlp" or "context") on every fold;
    returns the scores of each fold and
    the scores pooled over the folds (every held-out sample once), with the analytical model as reference."""
    from ..lift import HeuristicLift
    from ..lift import features as ft
    from ..lift.neural import NeuralFactory

    cfg = cfg or SpatialConfig()
    t0 = time.perf_counter()
    names = tuple(n for n in ft.FEATURE_NAMES if any(n in v for v in variants.values()))
    ds = build_dataset(terrain, igc_paths, replace(data_cfg, features=names))
    thermal = ds.kind == THERMAL
    folds = assign_folds(ds.x_m[thermal], ds.y_m[thermal], cfg)
    per_fold = [
        int(np.sum(in_fold(ds.x_m[thermal], ds.y_m[thermal], folds, k, cfg.block_m))) for k in range(cfg.n_folds)
    ]
    print(
        f"[spatial] {len(folds)} blocks of {cfg.block_m / 1000:.0f} km with thermals in {cfg.n_folds} folds, "
        f"thermal samples per fold {per_fold}, buffer {cfg.buffer_m / 1000:.1f} km"
    )
    os.makedirs(out_dir, exist_ok=True)
    measured = ds.kind != BACKGROUND
    results, pooled = [], {"pred": {}, "ranks": {}, "target": [], "weight": []}
    for k in range(cfg.n_folds):
        train_mask = ~near_fold(ds.x_m, ds.y_m, folds, k, cfg)
        test_mask = in_fold(ds.x_m, ds.y_m, folds, k, cfg.block_m) & measured
        flights = sorted(int(g) for g in np.unique(ds.group[test_mask]))
        models = {"heuristic": HeuristicLift}
        for name, feats in variants.items():
            cols = [names.index(n) for n in feats]
            sub = ThermalDataset(
                ds.X[train_mask][:, cols], ds.y[train_mask], ds.w[train_mask], ds.group[train_mask],
                ds.kind[train_mask], tuple(feats), ds.x_m[train_mask], ds.y_m[train_mask],
            )  # fmt: skip
            path = os.path.join(out_dir, f"fold{k}_{name}.pt")
            meta = {"dataset": asdict(replace(data_cfg, features=tuple(feats))), "spatial_cv": asdict(cfg), "fold": k}
            print(f"[spatial] fold {k + 1}/{cfg.n_folds} {name}: {int(train_mask.sum())} training samples")
            if (archs or {}).get(name, "mlp") == "context":
                from .train import train_context

                train_context(sub, terrain, replace(train_cfg, test_fraction=0.0), None, path, meta)
            else:
                train(sub, replace(train_cfg, test_fraction=0.0), path, extra_meta=meta)
            models[name] = NeuralFactory(path)

        def keep(x, y, k=k):
            return in_fold(x, y, folds, k, cfg.block_m)

        res = evaluate(
            terrain, igc_paths, models, replace(eval_cfg, keep_xy=keep), data_cfg, workers, flights, cache_dir=cache_dir
        )
        print(f"[spatial] fold {k + 1}/{cfg.n_folds}: {len(flights)} flights cross its blocks")
        print_scores(res)
        results.append(res)
        for name in models:
            pooled["pred"].setdefault(name, []).append(res["pred"][name])
            pooled["ranks"].setdefault(name, []).extend(res["ranks"][name])
        pooled["target"].append(res["target"])
        pooled["weight"].append(res["weight"])
    y, w = np.concatenate(pooled["target"]), np.concatenate(pooled["weight"])
    scores = {}
    for name, preds in pooled["pred"].items():
        p = np.concatenate(preds)
        ok = np.isfinite(p)
        scores[name] = _scores(p[ok], y[ok], w[ok], np.concatenate(pooled["ranks"][name]), eval_cfg.top_fraction)
    _bootstrap(scores, pooled["ranks"], replace(eval_cfg, reference="heuristic"))
    print(f"[spatial] done in {time.perf_counter() - t0:.0f} s")
    return dict(
        folds=results,
        scores=scores,
        ranks=pooled["ranks"],
        n_samples=int(len(y)),
        n_flights=sum(r["n_flights"] for r in results),
        top_fraction=eval_cfg.top_fraction,
    )


def print_pooled(result: dict, eval_cfg: EvalConfig) -> None:
    """Pooled scores, and the paired differences with each network (is one variant better than another?)."""
    print("[spatial] pooled over the folds: every held-out sample once, each on the networks that did not see it")
    print_scores(result)
    names = [n for n in result["scores"] if n != "heuristic"]
    for ref in names[:1] if len(names) > 1 else []:
        scores = {n: dict(result["scores"][n]) for n in names}
        _bootstrap(scores, {n: result["ranks"][n] for n in names}, replace(eval_cfg, reference=ref))
        print(f"paired differences of thermal rank with {ref}:")
        for n in names[1:]:
            lo, hi = scores[n]["rank_diff_ci"]
            verdict = "better" if lo > 0 else "worse" if hi < 0 else "not significant"
            print(f"  {n}: {scores[n]['rank_diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] {verdict}")
