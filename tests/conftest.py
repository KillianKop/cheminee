import numpy as np
import pytest

from cheminee.config import Params
from cheminee.domain import Terrain
from cheminee.weather import Weather


@pytest.fixture(scope="session")
def terrain() -> Terrain:
    """Small analytic DEM (~7.5 x 7.5 km): two ridges and a valley, 600-1900 m."""
    n = 240
    j, i = np.meshgrid(np.arange(n), np.arange(n))
    z = (
        700.0
        + 1100.0 * np.exp(-(((j - 70) / 28.0) ** 2)) * (0.75 + 0.25 * np.cos(i / 25.0))
        + 900.0 * np.exp(-(((j - 170) / 30.0) ** 2 + ((i - 120) / 90.0) ** 2))
        + 60.0 * np.sin(i / 9.0) * np.cos(j / 11.0)
    )
    return Terrain(z, lon0=6.2, lat0=44.0, cellsize_deg=1.0 / 3600.0, landcover=synthetic_landcover(z))


def synthetic_landcover(z: np.ndarray) -> dict:
    """Land cover layers shaped like `landcover.load_landcover`: forest below 1100 m, low vegetation up to
    1500 m, bare rock above, with smooth transitions (shares sum to 1); forest edge where forest is mixed."""
    forest = np.clip((1200.0 - z) / 200.0, 0, 1)
    bare = np.clip((z - 1400.0) / 200.0, 0, 1)
    open_ = 1.0 - forest - bare
    zero = np.zeros_like(z, dtype=np.float32)
    layers = dict(forest=forest, open=open_, bare=bare, crop=zero, built=zero, water=zero, snow=zero)
    layers = {k: np.asarray(v, dtype=np.float32) for k, v in layers.items()}
    layers["forest_edge_m_per_ha"] = (400.0 * forest * (1.0 - forest)).astype(np.float32)
    return layers


@pytest.fixture
def params() -> Params:
    return Params(n_nodes=30, node_spacing_m=600.0, weather=Weather(breeze_kmh=0.0))


@pytest.fixture(scope="session")
def igc_dir(terrain, tmp_path_factory):
    """Eight synthetic IGC flights over the analytic terrain (shared by the training and evaluation tests)."""
    from cheminee.igc import synthetic

    out = tmp_path_factory.mktemp("igc")
    cfg = synthetic.SyntheticConfig(n_nodes=30, node_spacing_m=600.0, vary_weather=False)
    paths = synthetic.generate(terrain, str(out), 8, seed=3, cfg=cfg)
    assert len(paths) == 8
    return out
