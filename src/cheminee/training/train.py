"""Training loop of the thermal network (weighted BCE with soft targets)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from ..lift.neural import ThermalNet, save_checkpoint
from .dataset import BACKGROUND, THERMAL, ThermalDataset


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 1024
    lr: float = 2e-3
    weight_decay: float = 1e-5
    hidden: tuple[int, ...] = (64, 64, 32)
    val_fraction: float = 0.15  # fraction of FLIGHTS held out for validation (early stopping, model choice)
    test_fraction: float = 0.15  # fraction of FLIGHTS never used: the unbiased score of the chosen model
    patience: int = 8  # early stopping (epochs without validation improvement)
    seed: int = 0
    device: str = "auto"  # "auto" (a CUDA GPU this build of torch supports, else the CPU), "cpu", "cuda", "cuda:1"


def validation_flights(flights, val_fraction: float, seed: int) -> np.ndarray:
    """Flight indices held out for validation, among the sorted indices `flights` of the usable flights."""
    rng = np.random.default_rng(seed)
    flights = np.unique(np.asarray(flights))
    return rng.choice(flights, max(1, int(round(val_fraction * len(flights)))), replace=False)


def thermal_auc(score: np.ndarray, kind: np.ndarray) -> float:
    """Probability that a thermal sample scores above a background sample (0.5 = chance, 1 = always): does the
    network tell where the thermals are from the ground the pilot did not climb over? nan without both kinds."""
    from scipy.stats import rankdata

    pos, neg = kind == THERMAL, kind == BACKGROUND
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if not n_pos or not n_neg:
        return float("nan")
    ranks = rankdata(score[pos | neg])[pos[pos | neg]]  # Mann-Whitney U, ties count half
    return float((ranks.sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def test_flights(flights, val_fraction: float, test_fraction: float, seed: int) -> np.ndarray:
    """Flight indices held out for the final test: drawn after the validation flights (which stay the ones of
    `validation_flights`), among the other usable flights. Empty if test_fraction is 0."""
    rng = np.random.default_rng(seed)
    flights = np.unique(np.asarray(flights))
    val = rng.choice(flights, max(1, int(round(val_fraction * len(flights)))), replace=False)
    if test_fraction <= 0:
        return np.empty(0, dtype=flights.dtype)
    rest = np.setdiff1d(flights, val)
    return rng.choice(rest, min(len(rest), max(1, int(round(test_fraction * len(flights))))), replace=False)


def resolve_device(spec: str = "auto") -> torch.device:
    """The torch device to train on. "auto": the first CUDA GPU if this build of torch runs on it (a CPU-only
    torch, no driver, or a GPU generation the build has no kernels for: the CPU), else the CPU. Prints why."""
    if spec == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if spec != "auto":
            raise SystemExit(
                f"--device {spec}: no usable CUDA GPU (torch {torch.__version__}, CUDA build {torch.version.cuda}): "
                "install the CUDA build of torch for your GPU (README, 'GPU') and an up-to-date NVIDIA driver"
            )
        return torch.device("cpu")
    device = torch.device("cuda" if spec == "auto" else spec)
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"sm_{major}{minor}"
    if arch not in torch.cuda.get_arch_list():  # e.g. a Pascal GPU with a torch built for Turing and newer
        message = (
            f"{torch.cuda.get_device_name(device)} ({arch}) is not in the GPUs of this torch build "
            f"({', '.join(torch.cuda.get_arch_list())}): see README, 'GPU'"
        )
        if spec != "auto":
            raise SystemExit(f"--device {spec}: {message}")
        print(f"[train] {message}; training on the CPU")
        return torch.device("cpu")
    torch.backends.cuda.matmul.allow_tf32 = True  # TF32 on Ampere and newer (RTX 30xx to 50xx); no effect before
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    return device


def describe(device: torch.device) -> str:
    if device.type != "cuda":
        return "cpu"
    major, minor = torch.cuda.get_device_capability(device)
    return f"{device} ({torch.cuda.get_device_name(device)}, sm_{major}{minor})"


def split_by_flight(ds: ThermalDataset, val_fraction: float, seed: int, test_fraction: float = 0.0):
    """Split samples so that a flight is entirely in train, in validation or in test (left out of both)."""
    val = np.isin(ds.group, validation_flights(ds.group, val_fraction, seed))
    test = np.isin(ds.group, test_flights(ds.group, val_fraction, test_fraction, seed))
    return ~val & ~test, val


def train(
    ds: ThermalDataset, cfg: TrainConfig | None = None, out_path: str | None = None, extra_meta: dict | None = None
):
    """Train a ThermalNet. Returns (model, history dict)."""
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)
    tr, va = split_by_flight(ds, cfg.val_fraction, cfg.seed, cfg.test_fraction)
    X, y, w = (torch.from_numpy(a).to(device) for a in (ds.X, ds.y, ds.w))

    model = ThermalNet(ds.X.shape[1], cfg.hidden, ds.feature_names).to(device)
    model.mean.copy_(X[tr].mean(dim=0))
    model.std.copy_(X[tr].std(dim=0).clamp_min(1e-6))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)

    def loss_fn(idx, logits=None):
        logits = model(X[idx]) if logits is None else logits
        per_sample = nn.functional.binary_cross_entropy_with_logits(logits, y[idx], reduction="none")
        return (per_sample * w[idx]).sum() / w[idx].sum()

    va_kind = ds.kind[va] if ds.kind is not None else np.full(int(va.sum()), -1)

    tr_idx, va_idx = (torch.from_numpy(np.flatnonzero(m)).to(device) for m in (tr, va))
    history = {"train_loss": [], "val_loss": [], "val_auc": []}
    best, best_state, stale = np.inf, None, 0
    print(
        f"[train] on {describe(device)}: {len(tr_idx)} train / {len(va_idx)} validation samples "
        f"({len(np.unique(ds.group[tr]))} / {len(np.unique(ds.group[va]))} flights, "
        f"{len(test_flights(ds.group, cfg.val_fraction, cfg.test_fraction, cfg.seed))} test flights left out), "
        f"{sum(p.numel() for p in model.parameters())} parameters"
    )
    for epoch in range(cfg.epochs):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=device)]
        total = torch.zeros((), device=device)  # summed on the device: no synchronisation per batch
        for batch in perm.split(cfg.batch_size):
            opt.zero_grad()
            loss = loss_fn(batch)
            loss.backward()
            opt.step()
            total += loss.detach() * len(batch)
        sched.step()
        model.eval()
        with torch.no_grad():
            logits = model(X[va_idx])
            val_loss = loss_fn(va_idx, logits).item()
        history["train_loss"].append(total.item() / len(tr_idx))
        history["val_loss"].append(val_loss)
        history["val_auc"].append(thermal_auc(logits.cpu().numpy(), va_kind))
        if epoch % 5 == 0 or epoch == cfg.epochs - 1:
            print(
                f"[train] epoch {epoch + 1:3d}  train {history['train_loss'][-1]:.4f}  val {val_loss:.4f}  "
                f"thermal AUC {history['val_auc'][-1]:.3f}"
            )
        if val_loss < best - 1e-5:
            best, stale = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                print(f"[train] early stopping at epoch {epoch + 1}")
                break
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        pred = torch.sigmoid(model(X[va_idx])).cpu().numpy()
    model.cpu()  # saved and used on the CPU: a network trained on a GPU runs anywhere
    y_val, w_val = ds.y[va], ds.w[va]
    history.update(
        val_pred=pred,
        val_target=y_val,
        val_weight=w_val,
        best_val_loss=float(best),
        val_pearson=float(np.corrcoef(pred, y_val)[0, 1]) if np.std(pred) > 0 and np.std(y_val) > 0 else float("nan"),
        val_mae=float(np.average(np.abs(pred - y_val), weights=w_val)),
        val_thermal_auc=thermal_auc(pred, va_kind),
    )
    print(
        f"[train] best val loss {best:.4f} | Pearson r {history['val_pearson']:.3f} | "
        f"weighted MAE {history['val_mae']:.3f} | thermal AUC {history['val_thermal_auc']:.3f}"
    )
    if out_path:
        meta = {
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
            "n_train": int(tr.sum()),
            "n_val": int(va.sum()),
            "best_val_loss": float(best),
            "val_pearson": history["val_pearson"],
            "val_thermal_auc": history["val_thermal_auc"],
            **(extra_meta or {}),
        }
        save_checkpoint(out_path, model, cfg.hidden, meta, ds.feature_names)
        print(f"[train] checkpoint saved to {out_path}")
    return model, history


def plot_report(history: dict, path: str) -> None:
    """Save a training report: loss curves and calibration of the validation predictions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.2))
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    a0.plot(epochs, history["train_loss"], label="train")
    a0.plot(epochs, history["val_loss"], label="validation (held-out flights)")
    a0.set(xlabel="epoch", ylabel="weighted BCE", title="Loss")
    a0.legend()
    a0.grid(alpha=0.3)

    pred, target, weight = history["val_pred"], history["val_target"], history["val_weight"]
    bins = np.linspace(0, 1, 11)
    which = np.clip(np.digitize(pred, bins) - 1, 0, 9)
    centres, means = [], []
    for b in range(10):
        m = which == b
        if weight[m].sum() > 0:
            centres.append(pred[m].mean())
            means.append(np.average(target[m], weights=weight[m]))
    a1.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect calibration")
    a1.plot(centres, means, "o-", label="validation")
    a1.set(
        xlabel="predicted lift index",
        ylabel="mean target lift index",
        title=f"Calibration (Pearson r = {history['val_pearson']:.2f})",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    a1.legend()
    a1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"[train] report saved to {path}")


@dataclass
class ContextConfig:
    """Training of a ContextNet: the context maps are recomputed over the whole DEM at every step, which costs
    the same whatever the number of samples of the step: large batches."""

    channels: int = 16
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    batch_size: int = 65536
    epochs: int = 60
    lr: float = 3e-3
    patience: int = 10


def train_context(
    ds: ThermalDataset,
    terrain,
    cfg: TrainConfig | None = None,
    ccfg: ContextConfig | None = None,
    out_path: str | None = None,
    extra_meta: dict | None = None,
):
    """Train a ContextNet on a dataset with the sample positions (ds.x_m, ds.y_m) over `terrain`. Same split,
    loss, early stopping and checkpoint meta as `train`. Returns (model, history)."""
    import time

    from ..lift import features as ft
    from ..lift.neural import ContextNet, sample_context

    cfg, ccfg = cfg or TrainConfig(), ccfg or ContextConfig()
    device = resolve_device(cfg.device)
    if ds.x_m is None:
        raise ValueError("train_context needs the positions of the samples (build_dataset keeps them)")
    torch.manual_seed(cfg.seed)
    t0 = time.perf_counter()
    factor = ft.context_factor(terrain)
    layers = ft.static_layers(ds.feature_names)
    ctx = ft.context_grid(ft.static_stack(terrain, ds.feature_names), layers, factor)
    rows, cols = terrain.xy_to_rowcol(ds.x_m, ds.y_m)
    coords = torch.from_numpy(ft.context_coords(rows, cols, factor, ctx.shape[1:])).to(device)
    ctx_t = torch.from_numpy(ctx).to(device)
    tr, va = split_by_flight(ds, cfg.val_fraction, cfg.seed, cfg.test_fraction)
    X, y, w = (torch.from_numpy(a).to(device) for a in (ds.X, ds.y, ds.w))
    model = ContextNet(ds.feature_names, cfg.hidden, ccfg.channels, ccfg.dilations, factor).to(device)
    model.mean.copy_(X[tr].mean(dim=0))
    model.std.copy_(X[tr].std(dim=0).clamp_min(1e-6))
    model.cmean.copy_(ctx_t.mean(dim=(1, 2)))
    model.cstd.copy_(ctx_t.std(dim=(1, 2)).clamp_min(1e-6))
    opt = torch.optim.AdamW(model.parameters(), lr=ccfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ccfg.epochs)
    tr_idx, va_idx = (torch.from_numpy(np.flatnonzero(m)).to(device) for m in (tr, va))
    va_kind = ds.kind[va] if ds.kind is not None else np.full(int(va.sum()), -1)

    def logits_of(idx, maps):
        return torch.cat([model(X[b], sample_context(maps, coords[b])) for b in idx.split(65536)])

    def loss_of(idx, logits):
        per = nn.functional.binary_cross_entropy_with_logits(logits, y[idx], reduction="none")
        return (per * w[idx]).sum() / w[idx].sum()

    history = {"train_loss": [], "val_loss": [], "val_auc": []}
    best, best_state, stale = np.inf, None, 0
    print(
        f"[train] context network on {describe(device)}: {len(tr_idx)} train / {len(va_idx)} validation samples, "
        f"context "
        f"{ctx.shape[1]}x{ctx.shape[2]} blocks of {factor} cells, reach {model.reach_cells()} cells, "
        f"{sum(p.numel() for p in model.parameters())} parameters"
    )
    for epoch in range(ccfg.epochs):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=device)]
        total = 0.0
        for batch in perm.split(ccfg.batch_size):
            opt.zero_grad()
            maps = model.embed(ctx_t)
            loss = loss_of(batch, model(X[batch], sample_context(maps, coords[batch])))
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)  # one synchronisation per step: the steps are few and large
        sched.step()
        model.eval()
        with torch.no_grad():
            maps = model.embed(ctx_t)
            logits = logits_of(va_idx, maps)
            val_loss = loss_of(va_idx, logits).item()
        history["train_loss"].append(total / len(tr_idx))
        history["val_loss"].append(val_loss)
        history["val_auc"].append(thermal_auc(logits.cpu().numpy(), va_kind))
        if epoch % 5 == 0 or epoch == ccfg.epochs - 1:
            print(
                f"[train] epoch {epoch + 1:3d}  train {history['train_loss'][-1]:.4f}  val {val_loss:.4f}  "
                f"thermal AUC {history['val_auc'][-1]:.3f}  ({time.perf_counter() - t0:.0f} s)"
            )
        if val_loss < best - 1e-5:
            best, stale = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= ccfg.patience:
                print(f"[train] early stopping at epoch {epoch + 1}")
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = torch.sigmoid(logits_of(va_idx, model.embed(ctx_t))).cpu().numpy()
    model.cpu()  # saved and used on the CPU: a network trained on a GPU runs anywhere
    y_val, w_val = ds.y[va], ds.w[va]
    history.update(
        val_pred=pred,
        val_target=y_val,
        val_weight=w_val,
        best_val_loss=float(best),
        val_pearson=float(np.corrcoef(pred, y_val)[0, 1]) if np.std(pred) > 0 and np.std(y_val) > 0 else float("nan"),
        val_mae=float(np.average(np.abs(pred - y_val), weights=w_val)),
        val_thermal_auc=thermal_auc(pred, va_kind),
    )
    print(
        f"[train] best val loss {best:.4f} | Pearson r {history['val_pearson']:.3f} | "
        f"weighted MAE {history['val_mae']:.3f} | thermal AUC {history['val_thermal_auc']:.3f} "
        f"({time.perf_counter() - t0:.0f} s)"
    )
    if out_path:
        meta = {
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
            "context": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(ccfg).items()},
            "n_train": int(tr.sum()),
            "n_val": int(va.sum()),
            "best_val_loss": float(best),
            "val_pearson": history["val_pearson"],
            "val_thermal_auc": history["val_thermal_auc"],
            **(extra_meta or {}),
        }
        save_checkpoint(out_path, model, cfg.hidden, meta, ds.feature_names)
        print(f"[train] checkpoint saved to {out_path}")
    return model, history
