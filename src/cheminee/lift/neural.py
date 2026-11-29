"""Neural lift models: an MLP on the features of a cell (ThermalNet), and the same with the terrain around it
(ContextNet)."""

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


class ContextNet(nn.Module):
    """The point features of a cell, plus what a small convolutional network makes of the terrain around it.

    The context is the terrain layers ft.CONTEXT_LAYERS averaged over blocks of about 150 m; dilated 3 x 3
    convolutions (dilations 1, 2, 4, 8: a reach of 15 blocks, about 2.3 km) turn it into `channels` maps, sampled
    bilinearly at the cell and given to the MLP with the point features. The context depends on the terrain
    only, so its maps are computed once per DEM; sun, weather and time stay in the point features."""

    arch = "context"

    def __init__(
        self,
        feature_names,
        hidden: tuple[int, ...] = (64, 64, 32),
        channels: int = 16,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        factor: int = 5,
    ):
        super().__init__()
        self.feature_names = ft.check_names(feature_names)
        missing = [n for n in ft.CONTEXT_LAYERS if n not in ft.static_layers(self.feature_names)]
        if missing:
            raise ValueError(f"ContextNet: the point features must hold the context layers {missing}")
        self.hidden, self.channels, self.dilations, self.factor = tuple(hidden), channels, tuple(dilations), factor
        convs, c_in = [], len(ft.CONTEXT_LAYERS)
        for d in self.dilations:
            convs += [nn.Conv2d(c_in, channels, 3, padding=d, dilation=d), nn.SiLU()]
            c_in = channels
        self.context = nn.Sequential(*convs)
        layers, n_in = [], len(self.feature_names) + channels
        for n_out in self.hidden:
            layers += [nn.Linear(n_in, n_out), nn.SiLU()]
            n_in = n_out
        layers.append(nn.Linear(n_in, 1))
        self.body = nn.Sequential(*layers)
        n = len(self.feature_names)
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("std", torch.ones(n))
        self.register_buffer("cmean", torch.zeros(len(ft.CONTEXT_LAYERS)))
        self.register_buffer("cstd", torch.ones(len(ft.CONTEXT_LAYERS)))

    def reach_cells(self) -> int:
        """Farthest DEM cell, along a row or a column, a context map looks at."""
        return (sum(self.dilations) + 1) * self.factor

    def embed(self, ctx: torch.Tensor) -> torch.Tensor:
        """(1, channels, hc, wc) context maps of a (n_context_layers, hc, wc) context grid."""
        return self.context(((ctx - self.cmean[:, None, None]) / self.cstd[:, None, None])[None])

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Logits from point features (n, n_features) and the context maps sampled at the points (n, channels)."""
        return self.body(torch.cat([(x - self.mean) / self.std, context], dim=1)).squeeze(-1)


def sample_context(maps: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """(n, channels) bilinear samples of context maps (1, channels, hc, wc) at ft.context_coords (n, 2)."""
    grid = coords.view(1, -1, 1, 2)
    return nn.functional.grid_sample(maps, grid, mode="bilinear", padding_mode="border", align_corners=False)[
        0, :, :, 0
    ].T


def save_checkpoint(path: str, model: nn.Module, hidden: tuple[int, ...], meta: dict, feature_names=None) -> None:
    ckpt = {
        "state_dict": model.state_dict(),
        "hidden": list(hidden),
        "feature_names": list(feature_names or model.feature_names),
        "meta": meta,
    }
    if isinstance(model, ContextNet):
        ckpt.update(arch="context", channels=model.channels, dilations=list(model.dilations), factor=model.factor)
    torch.save(ckpt, path)


def load_checkpoint(path: str) -> tuple[ThermalNet, dict]:
    """The network and the meta of a checkpoint; `model.feature_names` are its inputs, in order. A checkpoint
    trained on features that are still computed (older networks included) loads; unknown names are refused."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    try:
        names = ft.check_names(ckpt["feature_names"])
    except ValueError as exc:
        raise ValueError(f"Checkpoint {path} was trained with another feature set: {exc}") from None
    if ckpt.get("arch") == "context":
        model = ContextNet(names, tuple(ckpt["hidden"]), ckpt["channels"], tuple(ckpt["dilations"]), ckpt["factor"])
    else:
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
        self.maps = None
        if isinstance(model, ContextNet):  # context maps of this DEM (window), once
            layers = ft.static_layers(self.names)
            grid = static.T.reshape(len(layers), terrain.ny, terrain.nx)
            ctx = ft.context_grid(grid, layers, model.factor)
            with torch.no_grad():
                self.maps = model.embed(torch.from_numpy(ctx))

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
        if self.maps is None:
            out = torch.cat([torch.sigmoid(self.model(chunk)) for chunk in torch.from_numpy(x).split(8192)])
        else:
            idx = np.arange(t.ny * t.nx)[cells]
            coords = ft.context_coords(idx // t.nx, idx % t.nx, self.model.factor, self.maps.shape[2:])
            parts = []
            for a in range(0, len(idx), 8192):
                ctx = sample_context(self.maps, torch.from_numpy(coords[a : a + 8192]))
                parts.append(torch.sigmoid(self.model(torch.from_numpy(x[a : a + 8192]), ctx)))
            out = torch.cat(parts)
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

    def context_reach_m(self, terrain: Terrain) -> float:
        """How far the network looks around a cell (0 for a point network): margin of an evaluation window."""
        net = self._net()
        return net.reach_cells() * max(terrain.dx, terrain.dy) if isinstance(net, ContextNet) else 0.0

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
