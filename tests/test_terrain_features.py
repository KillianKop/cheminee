"""Terrain features checked against analytical solutions (docs/model.md, section 4.3)."""

import numpy as np
import pytest

from cheminee.domain import Terrain, sun_position
from cheminee.lift import features as ft
from cheminee.weather import Weather

CELL = 1.0 / 3600.0  # about 31 m north-south, 22 m east-west at 44 deg N


def grid(func, n=201):
    """Terrain whose altitude is func(x, y), x east and y north in metres from the centre of the grid."""
    t = Terrain(np.zeros((n, n)), lon0=6.0, lat0=44.0, cellsize_deg=CELL)
    rows, cols = np.mgrid[0:n, 0:n]
    x, y = t.rowcol_to_xy(rows, cols)
    return Terrain(func(x - t.width / 2, y - t.height / 2), lon0=6.0, lat0=44.0, cellsize_deg=CELL)


def centre_value(t: Terrain, layer: np.ndarray, x: float = 0.0, y: float = 0.0) -> float:
    return float(t.sample(layer, t.width / 2 + x, t.height / 2 + y))


@pytest.mark.parametrize("smooth_m", [0.0, 90.0])
def test_curvatures_of_a_dome_and_a_saddle(smooth_m):
    """Paraboloids have known derivatives (a gaussian smoothing only shifts them by a constant):
    dome z = -(x^2 + y^2) / 2R at (x0, 0): k_v = (1/R) / (1 + p^2)^1.5 and k_h = (1/R) / (1 + p^2)^0.5, p = x0 / R;
    saddle z = (x^2 - y^2) / 2R at (0, y0): convex along the slope (k_v > 0), concave along the contour."""
    R, x0 = 2000.0, 800.0
    dome = grid(lambda x, y: 1000.0 - (x**2 + y**2) / (2 * R))
    k_v, k_h = dome.curvatures(smooth_m)
    p2 = (x0 / R) ** 2
    assert centre_value(dome, k_v, x0) == pytest.approx(1 / R / (1 + p2) ** 1.5, rel=0.02)
    assert centre_value(dome, k_h, x0) == pytest.approx(1 / R / (1 + p2) ** 0.5, rel=0.02)
    saddle = grid(lambda x, y: 1000.0 + (x**2 - y**2) / (2 * R))
    k_v, k_h = saddle.curvatures(smooth_m)
    q2 = (x0 / R) ** 2
    assert centre_value(saddle, k_v, 0.0, x0) == pytest.approx(1 / R / (1 + q2) ** 1.5, rel=0.02)
    assert centre_value(saddle, k_h, 0.0, x0) == pytest.approx(-1 / R / (1 + q2) ** 0.5, rel=0.02)
    flat = grid(lambda x, y: 0.0 * x + 500.0)
    assert not np.any(flat.curvatures(smooth_m)[0])  # undefined on flat ground: 0


def test_disc_tpi():
    """Zero on a plane (the mean of a disc is its centre), positive at the top of a cone."""
    plane = grid(lambda x, y: 500.0 + 0.1 * x - 0.05 * y)
    assert abs(centre_value(plane, plane.tpi_disc(300.0))) < 1e-3
    cone = grid(lambda x, y: 2000.0 - 0.2 * np.hypot(x, y))
    # mean of a cone of slope a over a disc of radius r around its top: z0 - 2 a r / 3
    assert centre_value(cone, cone.tpi_disc(900.0)) == pytest.approx(0.2 * 2 * 900.0 / 3, rel=0.03)


def wall_north(height=300.0, dist=1000.0):
    """A plain with a long east-west wall `dist` north of the centre."""
    return grid(lambda x, y: np.where(y >= dist, height, 0.0) + 0.0 * x)


def test_horizon_and_sky_view_factor():
    t = wall_north()
    hz = t.horizon(16, 3000.0)
    north, south = centre_value(t, hz[0]), centre_value(t, hz[8])
    assert north == pytest.approx(np.arctan(300.0 / 1000.0), abs=np.radians(1.0))  # the wall
    assert south == pytest.approx(0.0, abs=1e-6)  # flat
    plain = grid(lambda x, y: 0.0 * x + 100.0)
    assert np.allclose(plain.sky_view_factor(16, 3000.0), 1.0)
    svf = centre_value(t, t.sky_view_factor(16, 3000.0, hz))
    assert 0.9 < svf < 1.0


def test_sunlit_agrees_with_the_shadow_mask():
    """Sunlit cells of the horizon test (Dozier & Frew) and of the ray-marching shadow mask agree."""
    t = grid(lambda x, y: 800.0 * np.exp(-((x / 900.0) ** 2 + (y / 1500.0) ** 2)))
    names = ft.BASE_FEATURES + ("sunlit_now",)
    stack = ft.static_stack(t, names).reshape(len(ft.static_layers(names)), -1).T
    day, hour_utc = 172, 6.0
    az, el = sun_position(day, hour_utc, t.lat_mid, t.lon_mid)
    lit = ft.assemble(stack, day, hour_utc, t.lat_mid, t.lon_mid, Weather(), names)[:, -1].reshape(t.z.shape)
    mask = t.shadow_mask(float(az), float(el), 3000.0)
    inner = (slice(20, -20), slice(20, -20))
    assert (~mask[inner]).mean() > 0.05  # there are shadows
    assert (lit[inner] == mask[inner]).mean() > 0.98


def test_insolation_since_sunrise_on_a_plain():
    """On a horizontal plain it is the integral of sin(elevation) from sunrise (fine reference integral)."""
    t = grid(lambda x, y: 0.0 * x + 300.0)
    names = ft.BASE_FEATURES + ("insolation_since_sunrise_h",)
    stack = ft.static_stack(t, names).reshape(len(ft.static_layers(names)), -1).T[:1]
    day, hour_utc = 172, 12.0
    value = ft.assemble(stack, day, hour_utc, t.lat_mid, t.lon_mid, Weather(), names)[0, -1]
    tau = np.arange(0.0, hour_utc, 1.0 / 600.0) + 1.0 / 1200.0
    _, el = sun_position(day, tau, t.lat_mid, t.lon_mid)
    reference = np.sum(np.clip(np.sin(np.radians(el)), 0, None)) / 600.0
    assert value == pytest.approx(reference, rel=0.01)


def test_wind_shelter_behind_a_wall():
    """Sx (Winstral et al. 2002): the angle of the upwind horizon; a north wind behind a wall to the north is
    sheltered, a south wind is not, no wind gives 0."""
    t = wall_north()
    names = ft.BASE_FEATURES + ("wind_shelter_rad",)
    stack = ft.static_stack(t, names).reshape(len(ft.static_layers(names)), -1).T
    centre = np.ravel_multi_index((t.ny // 2, t.nx // 2), t.z.shape)
    shelter = {}
    for name, wind in (("north", (0.0, 20.0)), ("south", (180.0, 20.0)), ("calm", (0.0, 0.0))):
        w = Weather(wind_dir_deg=wind[0], wind_speed_kmh=wind[1], breeze_kmh=0.0)
        shelter[name] = ft.assemble(stack[centre : centre + 1], 172, 12.0, t.lat_mid, t.lon_mid, w, names)[0, -1]
    assert shelter["north"] == pytest.approx(np.arctan(0.3), abs=np.radians(1.5))
    assert shelter["south"] == pytest.approx(0.0, abs=1e-6)
    assert shelter["calm"] == 0.0


def test_old_feature_sets_are_unchanged(terrain):
    """A network trained on the 21 first features gets exactly the values it was trained with."""
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, terrain.width, 50), rng.uniform(0, terrain.height, 50)
    hours = rng.uniform(6, 18, 50)
    old = ft.assemble(
        ft.sample_static(terrain, ft.static_stack(terrain, ft.BASE_FEATURES), x, y),
        200, hours, terrain.lat_mid, terrain.lon_mid, Weather(), ft.BASE_FEATURES,
    )  # fmt: skip
    full = ft.assemble(
        ft.sample_static(terrain, ft.static_stack(terrain), x, y),
        200,
        hours,
        terrain.lat_mid,
        terrain.lon_mid,
        Weather(),
    )
    assert ft.static_layers(ft.BASE_FEATURES) == ft.BASE_STATIC  # no horizon computed for them
    assert np.array_equal(old, full[:, [ft.FEATURE_NAMES.index(n) for n in ft.BASE_FEATURES]])
    with pytest.raises(ValueError, match="unknown features"):
        ft.check_names(["z_km", "no_such_feature"])


def test_insolation_once_per_hour_is_exact(terrain):
    """The sun is computed once per distinct hour: a field (one hour) and samples at mixed hours give the values
    of a point-by-point computation."""
    names = ft.BASE_FEATURES + ("insolation_since_sunrise_h", "sunlit_now")
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, terrain.width, 40), rng.uniform(0, terrain.height, 40)
    static = ft.sample_static(terrain, ft.static_stack(terrain, names), x, y)
    args = (terrain.lat_mid, terrain.lon_mid, Weather(), names)
    field = ft.assemble(static, 190, 11.0, *args)
    assert np.array_equal(field, ft.assemble(static, 190, np.full(40, 11.0), *args))
    hours = rng.choice([8.0, 11.0, 15.5], 40)
    mixed = ft.assemble(static, 190, hours, *args)
    for i in range(40):
        assert np.array_equal(mixed[i], ft.assemble(static[i : i + 1], 190, hours[i], *args)[0])


def test_shared_terrain_layers_are_the_whole_dem_ones(terrain, tmp_path):
    """A NeuralFactory reading a window from the stack of the whole DEM gets exactly those cells."""
    import torch

    from cheminee.config import Params
    from cheminee.lift.neural import NeuralFactory, ThermalNet, save_checkpoint
    from cheminee.training.evaluate import crop

    torch.manual_seed(0)
    ckpt = str(tmp_path / "net.pt")
    save_checkpoint(ckpt, ThermalNet(len(ft.FEATURE_NAMES)).eval(), (64, 64, 32), {})
    stack_path = str(tmp_path / "stack.npy")
    layers = ft.write_static(terrain, ft.FEATURE_NAMES, stack_path)
    factory = NeuralFactory(ckpt)
    factory.share_static(stack_path, layers, terrain)
    win = crop(terrain, 1000.0, 1500.0, 4000.0, 5200.0)
    lift = factory(win, Params())
    full = ft.static_stack(terrain)
    lon, lat = win.xy_to_lonlat(*win.rowcol_to_xy(0, 0))  # centre of the north-west cell of the window
    r0, c0 = (int(round(float(v))) for v in terrain.xy_to_rowcol(*terrain.lonlat_to_xy(lon, lat)))
    expected = full[:, r0 : r0 + win.ny, c0 : c0 + win.nx].reshape(len(layers), -1).T
    assert np.array_equal(lift.static, expected)
    assert np.isfinite(lift.field(13.0)).all()


def test_default_features_leave_out_the_absolute_altitude():
    """Spatial cross-validation: networks transfer better to unknown ground without z_km (docs/model.md 4.6)."""
    assert "z_km" not in ft.DEFAULT_FEATURES and len(ft.DEFAULT_FEATURES) == 24
    assert set(ft.GEOMORPH) <= set(ft.DEFAULT_FEATURES)
    assert "z_km" in ft.static_layers(ft.DEFAULT_FEATURES)  # still computed: ceiling, snow and wind use it
