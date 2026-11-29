"""Convolutional context network: context grid, sampling at the cells, training, inference, evaluation."""

import numpy as np
import pytest
import torch

from cheminee.config import Params
from cheminee.lift import features as ft
from cheminee.lift.neural import ContextNet, NeuralFactory, NeuralLift, load_checkpoint, sample_context


def test_context_grid_is_a_block_mean():
    layers = ft.CONTEXT_LAYERS
    stack = np.zeros((len(layers), 5, 7), np.float32)
    stack[0] = np.arange(35).reshape(5, 7)
    grid = ft.context_grid(stack, layers, 2)
    assert grid.shape == (len(layers), 3, 4)
    assert grid[0, 0, 0] == pytest.approx(np.mean([0, 1, 7, 8]))
    assert grid[0, 2, 3] == pytest.approx(34.0)  # last block: padded with the edge value
    with pytest.raises(ValueError, match="context needs"):
        ft.context_grid(stack[:3], layers[:3], 2)


@pytest.mark.parametrize("factor", [1, 3])
def test_context_sampled_at_cell_centres(factor):
    """A context map that is linear in the block position is read exactly at every cell (bilinear)."""
    ny, nx = 12, 15
    hc, wc = -(-ny // factor), -(-nx // factor)
    jj, ii = np.meshgrid(np.arange(wc), np.arange(hc))
    maps = torch.from_numpy((2.0 * ii + 0.5 * jj).astype(np.float32))[None, None]
    rows, cols = np.mgrid[0:ny, 0:nx]
    rows, cols = rows.ravel(), cols.ravel()
    got = sample_context(maps, torch.from_numpy(ft.context_coords(rows, cols, factor, (hc, wc))))[:, 0].numpy()
    bi = np.clip((rows + 0.5) / factor - 0.5, 0, hc - 1)  # fractional block position of the cell centre
    bj = np.clip((cols + 0.5) / factor - 0.5, 0, wc - 1)
    assert np.allclose(got, 2.0 * bi + 0.5 * bj, atol=1e-5)


def test_context_field_on_a_mask(terrain):
    torch.manual_seed(0)
    net = ContextNet(ft.DEFAULT_FEATURES, factor=4).eval()
    lift = NeuralLift(terrain, Params(), net)
    full = lift.field(14.0)
    assert full.shape == terrain.z.shape and np.isfinite(full).all()
    mask = np.zeros(terrain.z.shape, dtype=bool)
    mask[50:60, 30:200] = True
    assert np.allclose(lift.field(14.0, mask=mask)[mask], full[mask], atol=1e-6)
    with pytest.raises(ValueError, match="context layers"):
        ContextNet(ft.BASE_FEATURES)  # no landform layers: no context


def test_train_context_end_to_end(terrain, igc_dir, tmp_path):
    """Train a few epochs, save, reload: the reloaded network gives the same field; evaluate takes it, with a
    window margin that covers its reach."""
    from cheminee.lift import HeuristicLift
    from cheminee.training import TrainConfig, build_dataset
    from cheminee.training.evaluate import EvalConfig, evaluate
    from cheminee.training.train import ContextConfig, train_context

    paths = sorted(igc_dir.glob("*.igc"))
    ds = build_dataset(terrain, paths)
    path = str(tmp_path / "ctx.pt")
    model, history = train_context(
        ds, terrain, TrainConfig(), ContextConfig(epochs=2, batch_size=4096), path, {"note": 1}
    )
    assert len(history["train_loss"]) == 2 and np.isfinite(history["best_val_loss"])
    again, meta = load_checkpoint(path)
    assert isinstance(again, ContextNet) and meta["note"] == 1 and meta["context"]["epochs"] == 2
    a = NeuralLift(terrain, Params(), model).field(13.0)
    b = NeuralLift(terrain, Params(), again).field(13.0)
    assert np.allclose(a, b, atol=1e-6)
    factory = NeuralFactory(path)
    assert factory.context_reach_m(terrain) == pytest.approx(again.reach_cells() * max(terrain.dx, terrain.dy))
    res = evaluate(terrain, paths, {"h": HeuristicLift, "ctx": factory}, EvalConfig(val_fraction=0.5, tile_m=3000.0))
    assert res["scores"]["ctx"]["n_thermals"] == res["scores"]["h"]["n_thermals"] > 0


def test_device_choice(monkeypatch, capsys):
    """auto: the GPU only when this torch build has kernels for it, else the CPU; an explicit GPU that cannot
    run stops with the reason."""
    from cheminee.training.train import resolve_device

    assert resolve_device("cpu").type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu"
    with pytest.raises(SystemExit, match="no usable CUDA GPU"):
        resolve_device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (12, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d=None: "RTX 5090")
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_61", "sm_86"])
    assert resolve_device("auto").type == "cpu"  # a build without Blackwell kernels
    assert "sm_120" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="sm_120"):
        resolve_device("cuda")
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_61", "sm_120"])
    assert resolve_device("auto") == torch.device("cuda")
