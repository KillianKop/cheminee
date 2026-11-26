"""Neural lift model: a small MLP predicting the lift index from terrain, sun and weather."""

from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage
from torch import nn

from ..config import Params
from ..domain import Terrain
from . import features as ft


class ThermalNet(nn.Module):
    """MLP: standardised features -> lift index in [0, 1] (sigmoid output)."""

    def __init__(self, n_features: int, hidden: tuple[int, ...] = (64, 64, 32), feature_names=None):
        super().__init__()
        if feature_names is None:  # every feature, the default ones, or the 21 features of the first networks
            known = {len(names): names for names in (ft.FEATURE_NAMES, ft.DEFAULT_FEATURES, ft.BASE_FEATURES)}
            feature_names = known.get(n_features)
        if feature_names is None or len(feature_names) != n_features:
            raise ValueError(f"ThermalNet: give the {n_features} feature names of its inputs")
        self.feature_names = ft.check_names(feature_names)
        layers, n_in = [], n_features
        for n_out in hidden:
            layers += [nn.Linear(n_in, n_out), nn.SiLU()]
            n_in = n_out
        layers.append(nn.Linear(n_in, 1))
        self.body = nn.Sequential(*layers)
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("std", torch.ones(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits (apply a sigmoid to get the lift index)."""
        return self.body((x - self.mean) / self.std).squeeze(-1)


def save_checkpoint(path: str, model: ThermalNet, hidden: tuple[int, ...], meta: dict, feature_names=None) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hidden": list(hidden),
            "feature_names": list(feature_names or model.feature_names),
            "meta": meta,
        },
        path,
    )


def load_checkpoint(path: str) -> tuple[ThermalNet, dict]:
    """The network and the meta of a checkpoint; `model.feature_names` are its inputs, in order. A checkpoint
    trained on features that are still computed (older networks included) loads; unknown names are refused."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    try:
        names = ft.check_names(ckpt["feature_names"])
    except ValueError as exc:
        raise ValueError(f"Checkpoint {path} was trained with another feature set: {exc}") from None
    model = ThermalNet(len(names), tuple(ckpt["hidden"]), names)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["meta"]


class NeuralLift:
    """Lift model backed by a trained ThermalNet (same interface as HeuristicLift)."""

    name = "neural"

    def __init__(self, terrain: Terrain, params: Params, model: ThermalNet, smooth_m: float = 150.0, static=None):
        self.t, self.p, self.model = terrain, params, model
        self.names = model.feature_names
        if static is None:  # (n_cells, n_layers): terrain layers of the features of this network
            static = ft.static_stack(terrain, self.names).reshape(len(ft.static_layers(self.names)), -1).T
        self.static = static
        self.sigma = smooth_m / terrain.dy

    @classmethod
    def from_checkpoint(cls, terrain: Terrain, params: Params, path: str) -> NeuralLift:
        return cls(terrain, params, load_checkpoint(path)[0])

    supports_mask = True  # field(hour, mask): only the cells of the mask are exact, the others are not computed

    @torch.no_grad()
    def field(self, hour_local: float, mask: np.ndarray | None = None) -> np.ndarray:
        """Lift index of the grid. With a boolean `mask` (ny, nx), the network runs only on the mask and the cells
        within reach of the smoothing kernel: the values on the mask are the ones of the full field, the others
        are meaningless (an evaluation that reads a few places does not pay for the whole grid)."""
        p, t = self.p, self.t
        cells = slice(None)
        if mask is not None:
            reach = int(4.0 * self.sigma + 0.5)  # radius of gaussian_filter (truncate = 4)
            cells = np.flatnonzero(ndimage.maximum_filter(mask, size=2 * reach + 1))
        x = ft.assemble(
            self.static[cells], p.day_of_year, p.to_utc(hour_local), t.lat_mid, t.lon_mid, p.weather, self.names
        )
        out = torch.cat([torch.sigmoid(self.model(chunk)) for chunk in torch.from_numpy(x).split(8192)])
        lift = np.zeros(t.ny * t.nx, dtype=np.float32)
        lift[cells] = out.numpy()
        return np.clip(ndimage.gaussian_filter(lift.reshape(t.ny, t.nx), self.sigma), 0, 1).astype(np.float32)


class NeuralFactory:
    """Lift factory `(terrain, params) -> NeuralLift` from a checkpoint path, picklable (parallel workers); the
    checkpoint is loaded once per process, and the terrain layers of the last DEM window are kept (the
    evaluation asks for several weathers on the same window)."""

    _nets: dict = {}
    _static: dict = {}
    _shared: dict = {}  # path of a shared stack -> memory map

    def __init__(self, path: str):
        self.path = path
        self.shared = None  # (stack path, layer names, lon0, lat0, cell_deg, ny) of the whole DEM

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._net().feature_names

    def _net(self) -> ThermalNet:
        if self.path not in self._nets:
            self._nets[self.path] = load_checkpoint(self.path)[0]
        return self._nets[self.path]

    def share_static(self, stack_path: str, layers: tuple[str, ...], terrain: Terrain) -> None:
        """Read the terrain layers of the DEM windows from the stack of the whole DEM (`ft.write_static`)
        instead of computing them on each window: faster, and exact up to the edge of a window."""
        self.shared = (stack_path, tuple(layers), terrain.lon0, terrain.lat0, terrain.cell_deg, terrain.ny)

    def _shared_static(self, terrain: Terrain, names) -> np.ndarray:
        stack_path, layers, lon0, lat0, cell, ny = self.shared
        if stack_path not in self._shared:
            self._shared[stack_path] = np.load(stack_path, mmap_mode="r")
        if not np.isclose(terrain.cell_deg, cell, rtol=1e-9, atol=0.0):
            raise ValueError("share_static: the window has another cell size than the shared DEM")
        c0 = int(round((terrain.lon0 - lon0) / cell))
        r0 = ny - int(round((terrain.lat0 - lat0) / cell)) - terrain.ny
        idx = [layers.index(name) for name in ft.static_layers(names)]
        block = self._shared[stack_path][idx, r0 : r0 + terrain.ny, c0 : c0 + terrain.nx]
        if block.shape[1:] != terrain.z.shape:
            raise ValueError("share_static: the window is not inside the shared DEM")
        return np.ascontiguousarray(block.reshape(len(idx), -1).T)

    def __call__(self, terrain: Terrain, params: Params) -> NeuralLift:
        net = self._net()
        key = (terrain.lon0, terrain.lat0, terrain.cell_deg, terrain.z.shape, net.feature_names, self.shared)
        if key not in self._static:
            while len(self._static) >= 4:  # a few windows x feature sets (shared by the networks of the process)
                self._static.pop(next(iter(self._static)))
            if self.shared is not None:
                self._static[key] = self._shared_static(terrain, net.feature_names)
            else:
                self._static[key] = NeuralLift(terrain, params, net).static
        return NeuralLift(terrain, params, net, static=self._static[key])
