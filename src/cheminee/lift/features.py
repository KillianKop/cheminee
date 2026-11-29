"""Input features of the thermal network, shared by training and inference.

A sample is a (ground point, instant, weather) triple. Features are split in:
- static features, depending on the terrain only (pre-computed once per DEM);
- dynamic features, depending on the sun position (day, hour) and on the weather.

A network is trained on a list of feature names (saved in its checkpoint) and only those are computed for it:
adding a feature here keeps the older checkpoints usable. Never change the meaning of an existing name.

Terrain features and their references (see docs/model.md, section 4.3):
- tpi_*: topographic position index, Weiss (2001); multi-scale use, De Reu et al. (2013);
- *_curvature_km: profile and plan curvature, Shary (1995) and Florinsky (1998), on the derivatives of the
  Zevenbergen & Thorne (1987) polynomial;
- horizon angles, cast shadows: Dozier & Frew (1990); sky view factor: Zakšek, Oštir & Kokalj (2011);
- insolation_since_sunrise_h: direct-beam insolation on the slope with shadows, integrated in time (the
  geometric part of the model of Kumar, Skidmore & Knowles 1997: no atmosphere, clouds are in cloud_shading);
- wind_shelter_rad: maximum upwind slope Sx of Winstral, Elder & Davis (2002).
"""

from __future__ import annotations

import numpy as np

from ..domain import Terrain, sun_position, sun_vector
from ..weather import Weather

BASE_STATIC = ("z_km", "slope_rad", "normal_east", "normal_north", "tpi_100m", "uphill_east", "uphill_north")
TERRAIN_STATIC = (
    "tpi_300m_radius",  # disc TPI, units of 100 m
    "tpi_2000m_radius",
    "profile_curvature_km",  # 1/km, > 0 convex along the slope (slope break, top of a face)
    "plan_curvature_km",  # 1/km, > 0 convex along the contour (spur, ridge)
    "sky_view_factor",
)
# Land cover (ESA WorldCover 2021, landcover/worldcover.py): share of the cell, or of a 300 m disc, covered by a
# group of classes (PLAND of FRAGSTATS, McGarigal & Marks 1995), and forest edge density (ED, hm per hectare)
LANDCOVER_STATIC = (
    "lc_forest_cell",
    "lc_bare_cell",
    "lc_forest_300m",
    "lc_open_300m",
    "lc_bare_300m",
    "lc_crop_300m",
    "lc_built_300m",
    "lc_water_300m",
    "lc_forest_edge_300m",
)
LANDCOVER_RADIUS_M = 300.0
STATIC_NAMES = BASE_STATIC + TERRAIN_STATIC + LANDCOVER_STATIC
BASE_DYNAMIC = (
    "insolation_now",
    "insolation_1h_ago",
    "insolation_2h_ago",
    "sin_sun_elevation",
    "wind_exposure",
    "wind_speed",
    "cloud_shading",
    "thermal_strength",
    "ceiling_above_ground_km",
    "snow_covered",
    "sin_day",
    "cos_day",
    "sin_solar_hour",
    "cos_solar_hour",
)
HORIZON_DYNAMIC = ("sunlit_now", "insolation_since_sunrise_h", "wind_shelter_rad")
# Weather of the day from the model fields (weather/openmeteo.py), with a neutral value when a weather has none
# (manual weather, older weather files): see WEATHER_DEFAULTS
WEATHER_DYNAMIC = ("cloud_low", "cloud_mid", "cloud_high", "clear_sky_index", "cape_log", "lapse_rate_kkm")
DYNAMIC_NAMES = BASE_DYNAMIC + HORIZON_DYNAMIC + WEATHER_DYNAMIC
WEATHER_HOURLY = {  # the Weather.hourly series each weather feature reads
    "cloud_low": "cloud_low",
    "cloud_mid": "cloud_mid",
    "cloud_high": "cloud_high",
    "clear_sky_index": "shortwave_wm2",
    "cape_log": "cape_jkg",
    "lapse_rate_kkm": "lapse_rate_kkm",
}
FEATURE_NAMES = STATIC_NAMES + DYNAMIC_NAMES
BASE_FEATURES = BASE_STATIC + BASE_DYNAMIC  # the 21 features of the first networks
GEOMORPH = ("tpi_300m_radius", "tpi_2000m_radius", "profile_curvature_km", "plan_curvature_km")
# Features of a new network. On 177 held-out flights the landform ones (GEOMORPH) raised the thermal rank by
# +0.013 [+0.009, +0.017] (95 % CI, paired bootstrap over the flights); the horizon ones (sky view factor,
# shadows, insolation since sunrise, wind shelter) by +0.002 [-0.001, +0.004], not significant: they stay
# available (DatasetConfig.features) but are left out, as they cost 16 more terrain layers.
# The absolute altitude z_km is left out too: over ground held out of training (spatial cross-validation, 5
# folds of 30 km squares) the network without it ranks thermals +0.005 [+0.004, +0.007] better and puts 3.5 %
# more of them in its top 10 %: with it, the network learns the altitude of the thermals of its training area.
# The altitude still enters through physical, relative inputs (ceiling above ground, snow, wind at altitude).
REGIONAL = ("z_km",)
DEFAULT_FEATURES = tuple(n for n in FEATURE_NAMES if (n in BASE_FEATURES or n in GEOMORPH) and n not in REGIONAL)

SUN_LAGS_H = (0.0, 1.0, 2.0)  # the network learns the heating delay from these
WIND_REF_MS = 5.0  # wind normalisation
N_AZIMUTHS = 16  # horizon directions, every 22.5 degrees
HORIZON_M = 3000.0  # horizon search distance (evaluation windows need this margin)
CURVATURE_SMOOTH_M = 90.0  # gaussian pre-smoothing of the DEM for the curvatures (3 cells of COP30)
INSOLATION_STEP_H = 0.25
CALM_MS = 0.5  # below: no wind direction, no shelter
HORIZON_LAYERS = tuple(f"horizon_{k:02d}" for k in range(N_AZIMUTHS))  # internal static layers (not inputs)
TERRAIN_REACH_M = HORIZON_M  # farthest terrain a static feature of a cell looks at
HAURWITZ_WM2, HAURWITZ_K = 1098.0, 0.059  # clear-sky GHI = 1098 cos z exp(-0.059 / cos z) (Haurwitz 1945)
CLEAR_SKY_MIN_WM2 = 50.0  # below (sun within a few degrees of the horizon) the clear-sky index is not defined: 0
ISA_LAPSE_KKM = 6.5  # lapse rate of the ICAO standard atmosphere, when a weather has no sounding


# Context of a cell for the convolutional network (lift/neural.py ContextNet): the terrain layers below, averaged
# over blocks of about CONTEXT_RES_M (no absolute altitude: it does not transfer to other areas)
CONTEXT_LAYERS = (
    "slope_rad",
    "normal_east",
    "normal_north",
    "tpi_100m",
    "uphill_east",
    "uphill_north",
    "tpi_300m_radius",
    "tpi_2000m_radius",
    "profile_curvature_km",
    "plan_curvature_km",
)
CONTEXT_RES_M = 150.0


def context_factor(terrain: Terrain) -> int:
    """DEM cells per side of a context block (about CONTEXT_RES_M)."""
    return max(1, int(round(CONTEXT_RES_M / terrain.dy)))


def context_grid(stack: np.ndarray, layers: tuple[str, ...], factor: int) -> np.ndarray:
    """(len(CONTEXT_LAYERS), ceil(ny / factor), ceil(nx / factor)) block means of the context layers of a static
    stack (n_layers, ny, nx); the last blocks are padded with the edge values."""
    missing = [n for n in CONTEXT_LAYERS if n not in layers]
    if missing:
        raise ValueError(f"the context needs the terrain layers {missing}")
    grids = stack[[layers.index(n) for n in CONTEXT_LAYERS]]
    _, ny, nx = grids.shape
    hc, wc = -(-ny // factor), -(-nx // factor)
    padded = np.pad(grids, ((0, 0), (0, hc * factor - ny), (0, wc * factor - nx)), mode="edge")
    return padded.reshape(len(CONTEXT_LAYERS), hc, factor, wc, factor).mean(axis=(2, 4)).astype(np.float32)


def context_coords(rows, cols, factor: int, shape: tuple[int, int]) -> np.ndarray:
    """(n, 2) coordinates of DEM cells (fractional row, col; integers are cell centres) in the context grid of
    `shape` (hc, wc), normalised to [-1, 1] as torch grid_sample(align_corners=False) wants them: (x, y)."""
    hc, wc = shape
    u = (np.asarray(cols, dtype=np.float64) + 0.5) / factor / wc * 2.0 - 1.0
    v = (np.asarray(rows, dtype=np.float64) + 0.5) / factor / hc * 2.0 - 1.0
    return np.stack([u, v], axis=1).astype(np.float32)


def check_names(names) -> tuple[str, ...]:
    names = tuple(names)
    unknown = [n for n in names if n not in FEATURE_NAMES]
    if unknown:
        raise ValueError(f"unknown features {unknown}: this version of cheminee knows {list(FEATURE_NAMES)}")
    return names


def static_layers(names=FEATURE_NAMES) -> tuple[str, ...]:
    """Layers of the static stack for these features: the base terrain layers (the dynamic features use them),
    the new terrain features asked for, and the horizon angles if a feature needs them."""
    names = check_names(names)
    layers = BASE_STATIC + tuple(n for n in TERRAIN_STATIC + LANDCOVER_STATIC if n in names)
    if any(n in names for n in HORIZON_DYNAMIC):
        layers += HORIZON_LAYERS
    return layers


def static_stack(terrain: Terrain, names=FEATURE_NAMES) -> np.ndarray:
    """(n_layers, ny, nx) stack of the terrain-only layers of `static_layers(names)`."""
    layers = static_layers(names)
    out = np.empty((len(layers), terrain.ny, terrain.nx), dtype=np.float32)
    _fill_layers(terrain, layers, out)
    return out


def write_static(terrain: Terrain, names, path: str) -> tuple[str, ...]:
    """Write the static stack of `static_layers(names)` to a .npy file, layer by layer (a large DEM does not need
    the whole stack in memory). Read it back with np.load(path, mmap_mode="r"): parallel processes then share
    one copy through the page cache. Returns the layer names."""
    layers = static_layers(names)
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(layers), terrain.ny, terrain.nx))
    _fill_layers(terrain, layers, out)
    out.flush()
    del out
    return layers


def _fill_layers(terrain: Terrain, layers: tuple[str, ...], out: np.ndarray) -> None:
    up_x, up_y = terrain.uphill()
    grids = {
        "z_km": terrain.z / 1000.0,
        "slope_rad": terrain.slope,
        "normal_east": terrain.normal[0],
        "normal_north": terrain.normal[1],
        "tpi_100m": terrain.tpi() / 100.0,
        "uphill_east": up_x,
        "uphill_north": up_y,
    }
    horizon = None
    if "sky_view_factor" in layers or HORIZON_LAYERS[0] in layers:
        horizon = terrain.horizon(N_AZIMUTHS, HORIZON_M)
    for k, name in enumerate(layers):
        if name in grids:
            out[k] = grids[name]
        elif name == "tpi_300m_radius":
            out[k] = terrain.tpi_disc(300.0) / 100.0
        elif name == "tpi_2000m_radius":
            out[k] = terrain.tpi_disc(2000.0) / 100.0
        elif name == "profile_curvature_km":
            out[k] = terrain.curvatures(CURVATURE_SMOOTH_M)[0] * 1000.0
        elif name == "plan_curvature_km":
            out[k] = terrain.curvatures(CURVATURE_SMOOTH_M)[1] * 1000.0
        elif name in LANDCOVER_STATIC:
            out[k] = _landcover_layer(terrain, name)
        elif name == "sky_view_factor":
            out[k] = terrain.sky_view_factor(N_AZIMUTHS, HORIZON_M, horizon)
        else:  # horizon_kk
            out[k] = horizon[int(name[-2:])]


def _landcover_layer(terrain: Terrain, name: str) -> np.ndarray:
    lc = terrain.landcover
    if lc is None:
        raise ValueError(f"feature {name} needs the land cover of the DEM: pass --landcover (data/landcover)")
    group, scale = name[3:].rsplit("_", 1)  # lc_<group>_<cell|300m>
    if group == "forest_edge":
        return terrain.disc_mean(lc["forest_edge_m_per_ha"], LANDCOVER_RADIUS_M) / 100.0
    return lc[group] if scale == "cell" else terrain.disc_mean(lc[group], LANDCOVER_RADIUS_M)


def sample_static(terrain: Terrain, stack: np.ndarray, x, y) -> np.ndarray:
    """(n_points, n_layers) static layers at metric coordinates (bilinear)."""
    return np.stack([terrain.sample(layer, x, y) for layer in stack], axis=1)


def horizon_at(horizon: np.ndarray, az_deg) -> np.ndarray:
    """Horizon angle (rad) of each point in the azimuth az_deg (scalar or per point), linearly interpolated
    between the two nearest of the N_AZIMUTHS directions. `horizon` is (n_points, N_AZIMUTHS)."""
    n_az = horizon.shape[1]
    if np.ndim(az_deg) == 0:  # one azimuth for every point: two columns
        pos = float(np.mod(az_deg, 360.0)) / 360.0 * n_az
        i0, f = int(np.floor(pos)) % n_az, pos - np.floor(pos)
        return horizon[:, i0] * (1.0 - f) + horizon[:, (i0 + 1) % n_az] * f
    pos = np.broadcast_to(np.mod(np.asarray(az_deg, dtype=float), 360.0) / 360.0 * n_az, (len(horizon),))
    i0 = np.floor(pos).astype(int) % n_az
    f = pos - np.floor(pos)
    rows = np.arange(len(horizon))
    return horizon[rows, i0] * (1.0 - f) + horizon[rows, (i0 + 1) % n_az] * f


def _incidence(nx, ny, nz, az_deg, el_deg) -> np.ndarray:
    s = sun_vector(az_deg, el_deg)
    return np.clip(nx * s[..., 0] + ny * s[..., 1] + nz * s[..., 2], 0, 1)


def insolation_since_sunrise(nx, ny, nz, horizon, day_of_year, hour_utc, lat_deg, lon_deg) -> np.ndarray:
    """Direct-beam insolation received by each point since sunrise, in hours of sun at normal incidence:
    the integral of cos(incidence) while the sun is above the local horizon (midpoint rule, steps of
    INSOLATION_STEP_H, going back from hour_utc until the sun is below the astronomical horizon)."""
    n = len(nx)
    hours, inverse = np.unique(np.broadcast_to(np.asarray(hour_utc, dtype=float), (n,)), return_inverse=True)
    total, alive_h = np.zeros(n), np.ones(len(hours), dtype=bool)
    dt = INSOLATION_STEP_H
    for k in range(int(24 / dt)):
        az, el = sun_position(day_of_year, hours - (k + 0.5) * dt, lat_deg, lon_deg)  # once per distinct hour
        alive_h &= el > 0
        if not alive_h.any():
            break
        if len(hours) == 1:  # a field: one sun position for every cell
            az, el, alive = float(az[0]), float(el[0]), bool(alive_h[0])
        else:
            az, el, alive = az[inverse], el[inverse], alive_h[inverse]
        lit = np.radians(el) > horizon_at(horizon, az)
        total += dt * alive * lit * _incidence(nx, ny, nz, az, el)
    return total


def clear_sky_ghi(sin_elevation) -> np.ndarray:
    """Global horizontal irradiance under a clear sky (W/m2), Haurwitz (1945) as given by Reno, Hansen & Stein
    (2012): 1098 cos z exp(-0.059 / cos z), cos z = sin(sun elevation); 0 when the sun is down."""
    cz = np.asarray(sin_elevation, dtype=float)
    with np.errstate(divide="ignore", over="ignore"):
        return np.where(cz > 0, HAURWITZ_WM2 * cz * np.exp(-HAURWITZ_K / np.maximum(cz, 1e-6)), 0.0)


def _weather_features(weather: Weather, h: float, sin_el: np.ndarray) -> dict:
    """WEATHER_DYNAMIC values at solar hour h (scalars, but the clear-sky index per point: its sun elevation)."""
    total = float(np.clip(weather._value("cloud_cover", h), 0, 1))
    has_layers = "cloud_low" in weather.hourly
    out = {
        # without layers, the whole cover is taken as low cloud (the one that shades the ground most)
        "cloud_low": float(weather._value("cloud_low", h)) if has_layers else total,
        "cloud_mid": float(weather._value("cloud_mid", h)) if "cloud_mid" in weather.hourly else 0.0,
        "cloud_high": float(weather._value("cloud_high", h)) if "cloud_high" in weather.hourly else 0.0,
        "cape_log": float(np.log1p(max(float(weather._value("cape_jkg", h, 0.0)), 0.0))),
        "lapse_rate_kkm": float(weather._value("lapse_rate_kkm", h, ISA_LAPSE_KKM)),
    }
    if "shortwave_wm2" in weather.hourly:
        clear = clear_sky_ghi(sin_el)
        ghi = float(weather._value("shortwave_wm2", h))
        out["clear_sky_index"] = np.where(
            clear >= CLEAR_SKY_MIN_WM2, np.clip(ghi / np.maximum(clear, 1.0), 0, 1.5), 0.0
        )
    else:  # the cloud-cover relation of the analytical model (Kasten & Czeplak), the same for every point
        out["clear_sky_index"] = np.full(len(sin_el), float(weather.sun_factor(h)))
    return out


def assemble(
    static: np.ndarray, day_of_year, hour_utc, lat_deg: float, lon_deg: float, weather: Weather, names=FEATURE_NAMES
) -> np.ndarray:
    """Build the (n_points, len(names)) matrix for ONE weather situation.

    `static` is (n_points, n_layers) with the layers of `static_layers(names)`; `day_of_year` is a scalar;
    `hour_utc` is a scalar or an (n_points,) array. Weather quantities are evaluated hour by hour.
    """
    names = check_names(names)
    layers = static_layers(names)
    n = len(static)
    col = {name: static[:, k] for k, name in enumerate(layers)}
    hour = np.broadcast_to(np.asarray(hour_utc, dtype=float), (n,))
    solar = hour + lon_deg / 15.0
    z_m, slope, nx, ny = col["z_km"] * 1000.0, col["slope_rad"], col["normal_east"], col["normal_north"]
    nz = np.cos(slope)
    out = dict(col)

    hours, inverse = np.unique(hour, return_inverse=True)  # the sun depends on time only: once per distinct hour
    for lag, name in zip(SUN_LAGS_H, ("insolation_now", "insolation_1h_ago", "insolation_2h_ago")):
        az, el = sun_position(day_of_year, hours - lag, lat_deg, lon_deg)
        s, el = sun_vector(az, el)[inverse], el[inverse]
        out[name] = np.clip(nx * s[:, 0] + ny * s[:, 1] + nz * s[:, 2], 0, 1) * (el > 0)
        if lag == 0.0:
            out["sin_sun_elevation"] = np.clip(np.sin(np.radians(el)), 0, 1)
            az_now, el_now = az[inverse], el

    # Weather is piecewise evaluated on the distinct (rounded) hours of the samples.
    exposure, speed, cover, strength, ceiling, up_az, synoptic = (np.zeros(n) for _ in range(7))
    slots = np.round(solar * 4) / 4
    for h in np.unique(slots):
        m = slots == h
        wx, wy = weather.surface_wind(z_m[m], col["uphill_east"][m], col["uphill_north"][m], float(h))
        exposure[m] = -(nx[m] * wx + ny[m] * wy) / WIND_REF_MS
        speed[m] = np.hypot(wx, wy) / WIND_REF_MS
        cover[m] = 1.0 - weather.sun_factor(float(h))  # radiation lost to clouds
        strength[m] = weather.strength(float(h))
        ceiling[m] = np.clip((weather.ceiling(float(h)) - z_m[m]) / 1000.0, 0, 3)
        if any(name in names for name in WEATHER_DYNAMIC):
            for name, value in _weather_features(weather, float(h), out["sin_sun_elevation"][m]).items():
                out.setdefault(name, np.zeros(n))[m] = value
        if "wind_shelter_rad" in names:  # shelter from the synoptic wind (no breeze), where it comes from
            w = weather.wind_vec(z_m[m], float(h))
            up_az[m] = np.degrees(np.arctan2(-w[0], -w[1]))
            synoptic[m] = np.hypot(w[0], w[1])
    year, day_angle = 2 * np.pi * day_of_year / 365.0, 2 * np.pi * solar / 24.0
    out.update(
        wind_exposure=exposure,
        wind_speed=speed,
        cloud_shading=cover,
        thermal_strength=strength,
        ceiling_above_ground_km=ceiling,
        snow_covered=(z_m > weather.snow_line_m).astype(float),
        sin_day=np.full(n, np.sin(year)),
        cos_day=np.full(n, np.cos(year)),
        sin_solar_hour=np.sin(day_angle),
        cos_solar_hour=np.cos(day_angle),
    )
    if any(name in names for name in HORIZON_DYNAMIC):
        horizon = np.stack([col[h] for h in HORIZON_LAYERS], axis=1)
        if "sunlit_now" in names:
            out["sunlit_now"] = ((el_now > 0) & (np.radians(el_now) > horizon_at(horizon, az_now))).astype(float)
        if "insolation_since_sunrise_h" in names:
            out["insolation_since_sunrise_h"] = insolation_since_sunrise(
                nx, ny, nz, horizon, day_of_year, hour, lat_deg, lon_deg
            )
        if "wind_shelter_rad" in names:
            out["wind_shelter_rad"] = np.where(synoptic >= CALM_MS, horizon_at(horizon, up_az), 0.0)
    return np.stack([out[name] for name in names], axis=1).astype(np.float32)
