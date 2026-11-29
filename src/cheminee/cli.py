"""Command line entry point: `cheminee <command> ...` (see README)."""

from __future__ import annotations

import argparse
import datetime as dt
import os

from .config import OBJECTIVES, Params
from .weather import PRESETS, Weather

# CLI option -> Weather attribute
WEATHER_OPTIONS = {
    "wind_dir": ("wind_dir_deg", "low-level wind: direction it comes from (deg)"),
    "wind_speed": ("wind_speed_kmh", "low-level wind speed (km/h)"),
    "wind_aloft_dir": ("wind_aloft_dir_deg", "wind direction at 3000 m (deg)"),
    "wind_aloft_speed": ("wind_aloft_speed_kmh", "wind speed at 3000 m (km/h)"),
    "temp": ("temp_c", "afternoon temperature at the reference station (C)"),
    "dewpoint": ("dewpoint_c", "dew point at the reference station (C)"),
    "station_alt": ("station_alt_m", "altitude of the reference station (m)"),
    "inversion": ("inversion_alt_m", "top of the convective layer (m AMSL)"),
    "cloud_cover": ("cloud_cover", "cloud cover fraction (0-1)"),
    "strength": ("thermal_strength", "instability multiplier (about 0.5-1.4)"),
    "breeze": ("breeze_kmh", "peak up-slope / valley breeze (km/h)"),
    "snow_line": ("snow_line_m", "snow line (m AMSL)"),
    "overdev": ("overdev_hour", "solar hour after which flying stops (storms)"),
}


def _add_flight_args(sp: argparse.ArgumentParser) -> None:
    d = Params()
    sp.add_argument("dem", help="ESRI ASCII grid (.asc), WGS84 lon/lat")
    sp.add_argument("--model", help="ThermalNet checkpoint; without it the heuristic lift model is used")
    sp.add_argument("--takeoff", nargs=2, type=float, metavar=("LON", "LAT"))
    _add_landcover_arg(sp)
    sp.add_argument(
        "--goal",
        nargs=2,
        type=float,
        metavar=("LON", "LAT"),
        help="compute the fastest route to this point instead of optimising a score",
    )
    sp.add_argument("--objective", choices=OBJECTIVES, default=d.objective)
    sp.add_argument(
        "--glide-lift",
        type=float,
        default=d.glide_lift_efficiency,
        help="share of the thermal core speed met gliding straight through lift zones (0: still air on glides)",
    )
    sp.add_argument("--date", help="YYYY-MM-DD (sets the day of year; needed by --forecast)")
    sp.add_argument("--day", type=int, default=d.day_of_year, help="day of year (1-365)")
    sp.add_argument("--utc-offset", type=float, default=d.utc_offset)
    sp.add_argument("--t-start", type=float, default=d.t_start, help="takeoff time, local hours")
    sp.add_argument("--t-end", type=float, default=d.t_end, help="latest landing time, local hours")
    g = sp.add_argument_group("weather")
    g.add_argument(
        "--weather", default="good_day", help=f"preset ({', '.join(PRESETS)}) or path of a weather JSON file"
    )
    g.add_argument(
        "--forecast", action="store_true", help="download the forecast of --date from Open-Meteo (needs network)"
    )
    g.add_argument("--forecast-json", metavar="FILE", help="use a saved Open-Meteo answer instead of downloading it")
    g.add_argument(
        "--weather-points",
        type=int,
        choices=range(1, 11),
        default=3,
        metavar="N",
        help="with --forecast: forecast at the takeoff and N - 1 points around it (1 to 10, default 3), "
        "blended in between",
    )
    g.add_argument(
        "--weather-point",
        nargs=2,
        type=float,
        action="append",
        metavar=("LON", "LAT"),
        help="place weather point 2, then 3... yourself (repeat the option); the others are placed automatically",
    )
    g.add_argument(
        "--forecast-model",
        default="meteofrance_seamless",
        help="Open-Meteo `models` value (default: Meteo-France AROME / ARPEGE); "
        "the web interface lists tested ones (weather.openmeteo.FORECAST_MODELS)",
    )
    for opt, (_, text) in WEATHER_OPTIONS.items():
        g.add_argument(f"--{opt.replace('_', '-')}", type=float, help=text)
    g.add_argument("--shadows", action="store_true", help="account for terrain cast shadows (slower)")


def _forecast_payload(args, lat: float, lon: float) -> dict | None:
    """Open-Meteo answer from a saved file (--forecast-json) or from the network (--forecast)."""
    if args.forecast_json:
        import json

        with open(args.forecast_json) as f:
            return json.load(f)
    if args.forecast:
        if not args.date:
            raise SystemExit("--forecast needs --date YYYY-MM-DD")
        from .weather import openmeteo

        return openmeteo.fetch_payload(lat, lon, dt.date.fromisoformat(args.date), args.forecast_model)
    return None


def build_weather(args, lat: float, lon: float) -> Weather:
    """Preset or file, then forecast, then explicit command line overrides."""
    if args.weather in PRESETS:
        weather = Weather.from_dict(PRESETS[args.weather].to_dict())
    elif os.path.exists(args.weather):
        weather = Weather.load(args.weather)
    else:
        raise SystemExit(f"Unknown weather preset or file: {args.weather}")
    payload = _forecast_payload(args, lat, lon)
    if payload is not None:
        from .weather import openmeteo

        try:
            weather = openmeteo.weather_from_payload(payload, lon, weather)
        except openmeteo.ForecastUnavailable as exc:
            raise SystemExit(f"{args.forecast_model}: {exc}. Choose a model with a longer range.") from None
    for opt, (attr, _) in WEATHER_OPTIONS.items():
        value = getattr(args, opt)
        if value is not None:
            weather.override(attr, value)  # an explicit value replaces the hourly series
    weather.cast_shadows = weather.cast_shadows or args.shadows
    return weather


def lift_factory(model_path: str | None):
    """Lift model factory `(terrain, params) -> LiftModel`: ThermalNet with a checkpoint, else the heuristic;
    with several weather points (`Params.weather_points`), one field per point weather, blended."""
    from .lift.points import with_weather_points

    if model_path:
        from .lift.neural import NeuralLift, load_checkpoint

        net, _ = load_checkpoint(model_path)
        return with_weather_points(lambda t, p: NeuralLift(t, p, net))
    from .lift import HeuristicLift

    return with_weather_points(lambda t, p: HeuristicLift(t, p))


def build_weather_points(args, terrain, takeoff_xy) -> tuple:
    """Weather at the takeoff and `--weather-points` - 1 points around it (with `--forecast`)."""
    from .planning.sites import weather_sites
    from .weather import WeatherPoint

    if not args.forecast or args.forecast_json or args.weather_points == 1:
        return ()
    anchor = takeoff_xy or (0.5 * terrain.width, 0.5 * terrain.height)
    manual = [terrain.lonlat_to_xy(lon, lat) for lon, lat in (args.weather_point or [])]
    if len(manual) > args.weather_points - 1:
        raise SystemExit(f"--weather-point given {len(manual)} times for --weather-points {args.weather_points}")
    points = []
    role0 = "takeoff" if takeoff_xy else "map centre"
    for x, y, role in weather_sites(terrain, anchor, manual, role0, args.weather_points):
        lon, lat = (float(v) for v in terrain.xy_to_lonlat(x, y))
        points.append(WeatherPoint(round(lon, 5), round(lat, 5), build_weather(args, lat, lon), role))
    ceilings = ", ".join(f"{q.role} {q.weather.ceiling(14.0):.0f} m" for q in points)
    print(f"[weather] {len(points)} weather points, ceiling at 14 h solar: {ceilings}")
    return tuple(points)


def _load_terrain(args):
    """The DEM, with its land cover when `--landcover DIR` is given (ESA WorldCover tiles)."""
    from .domain import Terrain

    terrain = Terrain.from_asc(args.dem)
    if getattr(args, "landcover", None):
        from .landcover import load_landcover

        terrain.landcover = load_landcover(terrain, args.landcover)
    return terrain


def _add_landcover_arg(sp: argparse.ArgumentParser) -> None:
    sp.add_argument(
        "--landcover",
        help="directory of the ESA WorldCover 2021 tiles over the DEM (data/landcover): needed by networks with "
        "land cover features",
    )


def _flight_setup(args):
    """Common wiring (composition root): terrain, params, lift factory, takeoff, goal."""

    terrain = _load_terrain(args)
    day = dt.date.fromisoformat(args.date).timetuple().tm_yday if args.date else args.day
    to_xy = lambda lonlat: tuple(float(v) for v in terrain.lonlat_to_xy(*lonlat))  # noqa: E731
    takeoff = to_xy(args.takeoff) if args.takeoff else None
    points = build_weather_points(args, terrain, takeoff)
    lat, lon = (args.takeoff[1], args.takeoff[0]) if args.takeoff else (terrain.lat_mid, terrain.lon_mid)
    params = Params(
        day_of_year=day,
        utc_offset=args.utc_offset,
        t_start=args.t_start,
        t_end=args.t_end,
        weather=points[0].weather if points else build_weather(args, lat, lon),
        weather_points=points,
        objective=args.objective,
        glide_lift_efficiency=args.glide_lift,
    )
    factory = lift_factory(args.model)
    return terrain, params, factory, takeoff, to_xy(args.goal) if args.goal else None


def _plan(args):
    from .planning import Planner, RouteOptimizer, default_takeoff
    from .viz.scene3d import fmt_hour

    terrain, params, factory, takeoff, goal = _flight_setup(args)
    lift = factory(terrain, params)
    planner = Planner(terrain, params, takeoff or default_takeoff(terrain, params, lift), lift)
    optimizer = RouteOptimizer(planner)
    routes = optimizer.to_goal(goal) if goal else optimizer.optimise()
    if not routes:
        print("[plan] no flight found with this weather")
    for k, r in enumerate(routes):
        print(
            f"[route {k + 1}] {r.label:<13} {r.distance_km:6.1f} km {r.points:6.1f} pts  "
            f"{r.duration_h:4.1f} h  {r.speed_kmh:5.1f} km/h  {fmt_hour(r.times[0])}-{fmt_hour(r.times[-1])}"
        )
    return terrain, params, planner, routes


def cmd_plan(args) -> None:
    _plan(args)


def cmd_gui(args) -> None:
    import matplotlib

    if args.save:
        matplotlib.use("Agg")
    from .viz.gui import App

    terrain, params, factory, takeoff, goal = _flight_setup(args)
    if params.weather_points:  # the sliders change one weather: the GUI uses the one of the takeoff
        print("[gui] weather of the takeoff only (the sliders change a single weather)")
        params.weather_points = ()
    app = App(terrain, params, factory, takeoff)
    if goal:
        app.goal = goal
        app.compute()
    if args.save:
        app.fig.savefig(args.save, dpi=110)
        print(f"[gui] saved {args.save}")
    else:
        app.plt.show()


def cmd_view3d(args) -> None:
    from .viz.scene3d import build_scene, write_html

    terrain, params, planner, routes = _plan(args)
    write_html(build_scene(terrain, planner, routes, params, stride=args.stride), args.out, offline=not args.cdn)


def cmd_weather(args) -> None:
    """Print the resolved weather and optionally save it as a JSON file."""
    from .domain import Terrain

    terrain = Terrain.from_asc(args.dem)
    weather = build_weather(args, terrain.lat_mid, terrain.lon_mid)
    p = Params(utc_offset=args.utc_offset)
    for key, value in weather.to_dict().items():
        if key != "hourly":
            print(f"  {key:<24} {value}")
    print(f"  hourly series            {sorted(weather.hourly) or 'none'}")
    print("  local hour  ceiling [m]  wind low / aloft [km/h]  cloud shading  breeze [km/h]")
    for hour in range(9, 20):
        s = p.to_solar(hour, terrain.lon_mid)
        low = float((weather.wind_vec(weather.wind_alt_m, s) ** 2).sum() ** 0.5) * 3.6
        high = float((weather.wind_vec(weather.wind_aloft_alt_m, s) ** 2).sum() ** 0.5) * 3.6
        print(
            f"  {hour:>10}  {weather.ceiling(s):>11.0f}  {low:>10.0f} / {high:<10.0f}  "
            f"{1 - weather.sun_factor(s):>13.2f}  {weather.breeze_ms(s) * 3.6:>13.1f}"
        )
    if args.out:
        weather.save(args.out)
        print(f"[weather] saved to {args.out}")


def cmd_sounding(args) -> None:
    """Analyse the model sounding of the day and draw its emagram."""
    from .domain import Terrain
    from .viz.emagram import plot_emagram
    from .weather import openmeteo

    terrain = Terrain.from_asc(args.dem)
    lon, lat = args.takeoff if args.takeoff else (terrain.lon_mid, terrain.lat_mid)
    payload = _forecast_payload(args, lat, lon)
    if payload is None:
        raise SystemExit("sounding needs --forecast (with --date) or --forecast-json FILE")
    sounding = openmeteo.sounding_from_payload(payload)
    if sounding is None:
        raise SystemExit("The forecast answer has no pressure-level data")
    if args.save_json:
        import json

        with open(args.save_json, "w") as f:
            json.dump(payload, f)
        print(f"[sounding] raw answer saved to {args.save_json}")
    print(f"[sounding] ground {sounding.elevation_m:.0f} m, levels {sounding.p_hpa.astype(int).tolist()} hPa")
    print("  UTC  cloud base  thermal top  ceiling  strength  wind by level [km/h @ m]")
    for k, hour in enumerate(sounding.hours_utc):
        if 7 <= hour <= 18:
            alt, speed, _ = sounding.wind_levels(k)
            winds = "  ".join(f"{s:.0f}@{a:.0f}" for a, s in zip(alt, speed))
            print(
                f"  {hour:>3.0f}  {sounding.cloud_base(k):>10.0f}  {sounding.thermal_top(k):>11.0f}  "
                f"{sounding.ceiling(k):>7.0f}  {sounding.strength(k):>8.2f}  {winds}"
            )
    plot_emagram(sounding, args.hour_utc, args.out)


SITE_ROUND_DEG = 0.02  # positions sent to Open-Meteo are rounded (~2 km): the route of a flight stays private


def _payload_path(cache_dir: str | None, key: tuple) -> str | None:
    """Cache file of an Open-Meteo answer: (date, model, lat, lon) and the variables asked for (a new variable
    makes a new request)."""
    if not cache_dir:
        return None
    import datetime as dt
    import hashlib

    from .weather import openmeteo

    date, model, lat, lon = key
    url = openmeteo.build_url(lat, lon, date, model, today=date + dt.timedelta(days=30))
    return os.path.join(cache_dir, f"{date.isoformat()}_{hashlib.sha256(url.encode()).hexdigest()[:16]}.json")


def _cached_payload(cache_dir: str | None, key: tuple) -> dict | None:
    import json

    path = _payload_path(cache_dir, key)
    if path is None or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _cache_payload(cache_dir: str | None, key: tuple, payload: dict) -> None:
    import json

    path = _payload_path(cache_dir, key)
    if path is not None:
        os.makedirs(cache_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)


def cmd_fetch_weather(args) -> None:
    """Download the archived weather of each IGC flight at three points of it (`igc.sites.flight_sites`: the
    turnpoints of a triangle, or start / middle / far point of a straight cross) and write its `.weather.json`."""
    import time

    from .igc import find_igc, read_igc
    from .igc.sites import flight_sites
    from .weather import WeatherPoint, openmeteo, save_points

    paths = find_igc(args.igc_dir)
    payloads: dict[tuple, dict] = {}  # flights of the same day and place share their requests
    done = requests = 0
    for path in paths:
        sidecar = path.with_suffix(".weather.json")
        if sidecar.exists() and not args.overwrite:
            continue
        try:
            track = read_igc(str(path))
            points = []
            for idx, role in flight_sites(track):
                lat = round(round(float(track.lat[idx]) / SITE_ROUND_DEG) * SITE_ROUND_DEG, 4)
                lon = round(round(float(track.lon[idx]) / SITE_ROUND_DEG) * SITE_ROUND_DEG, 4)
                key = (track.date, args.forecast_model, lat, lon)
                if key not in payloads:
                    cached = _cached_payload(args.payload_cache, key)
                    if cached is not None:
                        payloads[key] = cached
                    else:
                        if requests:
                            time.sleep(args.pause)
                        payloads[key] = openmeteo.fetch_payload(lat, lon, track.date, args.forecast_model)
                        requests += 1
                        _cache_payload(args.payload_cache, key, payloads[key])
                try:
                    weather = openmeteo.weather_from_payload(payloads[key], lon, Weather(breeze_kmh=0.0))
                except openmeteo.ForecastUnavailable as exc:
                    print(f"[fetch-weather] {path.name} {role}: {exc}")
                    continue
                hour = round(float(track.t[idx]) / 3600.0, 3)
                points.append(WeatherPoint(lon, lat, weather, role, hour_utc=hour))
            if not points:
                continue
            url = openmeteo.build_url(points[0].lat, points[0].lon, track.date, args.forecast_model)
            meta = dict(
                source="Open-Meteo " + ("historical forecast" if url.startswith(openmeteo.ARCHIVE_URL) else "forecast"),
                model=args.forecast_model,
                date=track.date.isoformat(),
                position_rounding_deg=SITE_ROUND_DEG,
            )
            save_points(str(sidecar), points, meta)
            done += 1
        except Exception as exc:  # one failing flight must not stop the batch
            print(f"[fetch-weather] {path.name}: {exc}")
    print(f"[fetch-weather] {done} weather files written for {len(paths)} flights, {requests} Open-Meteo requests")


def package_attribution(terrain, dem_notice: str | None, forecast: bool) -> list[str]:
    """Notices the data licences require in a flight package: the DEM, the land cover when it was loaded (CC BY
    4.0: it shaped the lift), the forecast when one was used."""
    from .export.flight_package import COPERNICUS_DEM_NOTICE, OPEN_METEO_NOTICE

    notices = [dem_notice or COPERNICUS_DEM_NOTICE]
    if terrain.landcover is not None:
        from .landcover import NOTICE as WORLDCOVER_NOTICE

        notices.append(WORLDCOVER_NOTICE)
    if forecast:
        notices.append(OPEN_METEO_NOTICE)
    return notices


def cmd_export(args) -> None:
    """Compute flights and write the flight package read by the vautour app."""
    from .export import build_flight_package, candidate_routes, write_flight_package
    from .planning import Planner, default_takeoff

    terrain, params, factory, takeoff, _ = _flight_setup(args)
    lift = factory(terrain, params)
    planner = Planner(terrain, params, takeoff or default_takeoff(terrain, params, lift), lift)
    routes = candidate_routes(planner, args.triangles, args.free)
    if not routes:
        raise SystemExit("No flight found with this weather: nothing to export")
    attribution = package_attribution(terrain, args.dem_attribution, bool(args.forecast or args.forecast_json))
    date = dt.date.fromisoformat(args.date) if args.date else None
    package = build_flight_package(terrain, params, planner, routes, attribution, date, with_graph=not args.no_graph)
    write_flight_package(package, args.out)


def cmd_serve(args) -> None:
    """Local web interface: 3D map, takeoff by click, weather, flights."""
    from .web import WebApp, serve

    terrain = _load_terrain(args)
    fetch_payload = None
    if not args.no_forecast:
        from .weather import openmeteo

        fetch_payload = openmeteo.fetch_payload
    app = WebApp(terrain, lift_factory(args.model), fetch_payload=fetch_payload, dem_name=os.path.basename(args.dem))
    serve(app, args.port, args.open)


def cmd_synth(args) -> None:
    from .domain import Terrain
    from .igc import synthetic

    synthetic.generate(Terrain.from_asc(args.dem), args.out, args.n, seed=args.seed)


def evaluate_setup(args):
    """(terrain, IGC paths, models, EvalConfig, validation flights) of `cheminee evaluate` (add-ons reuse it)."""
    from .igc import find_igc
    from .lift import HeuristicLift
    from .training.evaluate import EvalConfig

    paths = find_igc(args.igc_dir)
    if not paths:
        raise SystemExit(f"No IGC file found in {args.igc_dir}")
    models = {"heuristic": HeuristicLift}  # classes and NeuralFactory: picklable for the parallel workers
    split, validation, key = {}, None, "test_flights" if args.split == "test" else "flights"
    if args.model:
        from .lift.neural import NeuralFactory, load_checkpoint
        from .training.dataset import flights_fingerprint

        for path in args.model:
            meta = load_checkpoint(path)[1]
            models[path] = NeuralFactory(path)
            val = meta.get("validation") or {}
            same_files = val.get("paths_sha256") == flights_fingerprint(paths)
            if args.split == "test":  # every network must have left the same test flights out of its training
                if not same_files or not val.get("test_flights"):
                    raise SystemExit(
                        f"[evaluate] {path} has no test flights of these IGC files: train it again (cheminee train "
                        "leaves 15 % of the flights out for the test)"
                    )
                if validation is not None and sorted(val["test_flights"]) != sorted(validation):
                    raise SystemExit(f"[evaluate] {path} was trained with other test flights than the first model")
            if not split:  # the split of the (first) network: same validation flights
                split = meta.get("config", {})
                if same_files:
                    validation = val[key]
                elif val:
                    print("[evaluate] the IGC files differ from the training ones: rebuilding the split")
    if args.split == "test" and validation is None:
        raise SystemExit("[evaluate] --split test needs a network trained with the test split (--model)")
    cfg = EvalConfig(
        val_fraction=split.get("val_fraction", EvalConfig.val_fraction),
        seed=split.get("seed", EvalConfig.seed),
        max_flights=args.max_flights,
        radius_m=args.radius_m,
        reference=args.reference or "heuristic",
        thermals_per_flight=args.thermals_per_flight,
        glides_per_flight=args.glides_per_flight,
    )
    return _load_terrain(args), paths, models, cfg, validation


def cmd_evaluate(args) -> None:
    """Compare the analytical lift model and trained networks on the validation flights of `train`."""
    from .training.evaluate import evaluate, print_scores

    terrain, paths, models, cfg, validation = evaluate_setup(args)
    print_scores(
        evaluate(terrain, paths, models, cfg, workers=args.workers, validation=validation, cache_dir=args.cache_dir)
    )


def add_evaluate_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("dem", help="the DEM the networks were trained on")
    _add_landcover_arg(sp)
    sp.add_argument("igc_dir", help="the IGC directory they were trained on (same flights, same split)")
    sp.add_argument("--model", action="append", help="ThermalNet checkpoint to compare (repeat for several)")
    sp.add_argument("--max-flights", type=int, help="evaluate only the first N validation flights (quicker)")
    sp.add_argument("--radius-m", type=float, default=3000.0, help="ranking of a thermal among the ground around")
    sp.add_argument(
        "--reference", help="model the others are compared with, with confidence intervals (default: heuristic)"
    )
    sp.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="flights to score: validation (to compare variants) or test (once, for the final score of the chosen "
        "network: left out of training and of the model choice)",
    )
    sp.add_argument(
        "--thermals-per-flight",
        type=int,
        help="quick evaluation: score N thermals drawn at random in each flight (default: all)",
    )
    sp.add_argument(
        "--glides-per-flight",
        type=int,
        help="quick evaluation: score the samples of N low glides drawn at random in each flight (default: all)",
    )
    sp.add_argument(
        "--cache-dir",
        default=os.path.join("data", "cache"),
        help="where the terrain layers of the whole DEM are kept between evaluations (git-ignored)",
    )
    sp.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 4) // 4),
        help="parallel processes (default: a quarter of the logical CPUs; the network fields are limited by "
        "memory bandwidth, more processes do not go faster: 3 and 6 take the same time on a 6-core laptop)",
    )


def _feature_list(spec: str) -> tuple[str, ...]:
    """Feature names from `default`, `base` (the 21 first features), `all` or names, separated by commas;
    `-name` removes one: `default,-z_km`."""
    from .lift import features as ft

    named = {"default": ft.DEFAULT_FEATURES, "base": ft.BASE_FEATURES, "all": ft.FEATURE_NAMES}
    names: list[str] = []
    for token in (t.strip() for t in spec.split(",") if t.strip()):
        if token.startswith("-"):
            ft.check_names([token[1:]])
            names = [n for n in names if n != token[1:]]
        else:
            names += [n for n in (named[token] if token in named else ft.check_names([token])) if n not in names]
    if not names:
        raise SystemExit(f"--features {spec!r}: no feature left")
    return tuple(names)


def _dataset_config(args):
    from .training import DatasetConfig

    return DatasetConfig(
        background=args.background.replace("-", "_"),
        bg_radius_m=args.background_radius_m,
        bg_weight=args.background_weight,
        bg_ratio=args.background_ratio,
        glide_weight=args.glide_weight,
        features=_feature_list(args.features) if isinstance(args.features, str) else None,
    )


def _variants(specs) -> tuple[dict, dict]:
    """Variants of spatial-cv / day-cv: `[context:]features` (see train --features) -> (name -> feature names,
    name -> architecture)."""
    variants, archs = {}, {}
    for spec in specs or ["default"]:
        arch, _, features = spec.rpartition(":")
        arch = arch or "mlp"
        if arch not in ("mlp", "context"):
            raise SystemExit(f"--features {spec!r}: architecture 'mlp' or 'context'")
        name = (f"{arch}_" if arch != "mlp" else "") + features.replace(",", "_").replace("-", "no_")
        variants[name], archs[name] = _feature_list(features), arch
    return variants, archs


def cmd_day_cv(args) -> None:
    """Cross-validation by day of networks: trained without the flights of some days, scored on them."""
    from .igc import find_igc
    from .lift import features as ft
    from .training import TrainConfig
    from .training.daycv import DayCVConfig, complete_weather, day_cv, print_day_cv
    from .training.evaluate import EvalConfig

    paths = find_igc(args.igc_dir)
    variants, archs = _variants(args.features)
    if args.complete_weather:  # the flights whose weather file has every model field the variants read
        keys = tuple(
            dict.fromkeys(ft.WEATHER_HOURLY[n] for v in variants.values() for n in v if n in ft.WEATHER_HOURLY)
        )
        before = len(paths)
        paths = complete_weather(paths, keys)
        print(f"[day-cv] {len(paths)} of {before} flights have {list(keys)} in their weather file")
    if not paths:
        raise SystemExit(f"No usable IGC file in {args.igc_dir}")
    eval_cfg = EvalConfig(
        radius_m=args.radius_m, thermals_per_flight=args.thermals_per_flight, glides_per_flight=args.glides_per_flight
    )
    result = day_cv(
        _load_terrain(args), paths, variants, _dataset_config(args),
        TrainConfig(epochs=args.epochs, lr=args.lr, seed=args.seed, device=args.device), eval_cfg,
        DayCVConfig(n_folds=args.folds, seed=args.seed), args.out_dir, args.workers, args.cache_dir, archs,
    )  # fmt: skip
    print_day_cv(result)


def cmd_spatial_cv(args) -> None:
    """Spatial cross-validation of networks: trained without whole areas of the map, scored on them."""
    from .igc import find_igc
    from .training import TrainConfig
    from .training.evaluate import EvalConfig
    from .training.spatial import SpatialConfig, print_pooled, spatial_cv

    paths = find_igc(args.igc_dir)
    if not paths:
        raise SystemExit(f"No IGC file found in {args.igc_dir}")
    variants, archs = _variants(args.features)
    eval_cfg = EvalConfig(
        radius_m=args.radius_m, thermals_per_flight=args.thermals_per_flight, glides_per_flight=args.glides_per_flight
    )
    cfg = SpatialConfig(
        block_m=args.block_km * 1000, n_folds=args.folds, buffer_m=args.buffer_km * 1000, seed=args.seed
    )
    result = spatial_cv(
        _load_terrain(args), paths, variants, _dataset_config(args),
        TrainConfig(epochs=args.epochs, lr=args.lr, seed=args.seed, device=args.device), eval_cfg, cfg,
        args.out_dir, args.workers, args.cache_dir, archs,
    )  # fmt: skip
    print_pooled(result, eval_cfg)


def cmd_train(args) -> None:
    from dataclasses import asdict

    from .igc import find_igc
    from .training import TrainConfig, build_dataset, train
    from .training.dataset import flights_fingerprint
    from .training.train import plot_report, test_flights, validation_flights

    paths = find_igc(args.igc_dir)
    if not paths:
        raise SystemExit(f"No IGC file found in {args.igc_dir}")
    data_cfg = _dataset_config(args)
    terrain = _load_terrain(args)
    dataset = build_dataset(terrain, paths, data_cfg)
    cfg = TrainConfig(epochs=args.epochs, lr=args.lr, seed=args.seed, device=args.device)
    validation = dict(  # lets `evaluate` read the validation flights only (indices and a fingerprint, no names)
        flights=sorted(int(k) for k in validation_flights(dataset.group, cfg.val_fraction, cfg.seed)),
        test_flights=sorted(int(k) for k in test_flights(dataset.group, cfg.val_fraction, cfg.test_fraction, cfg.seed)),
        n_paths=len(paths),
        paths_sha256=flights_fingerprint(paths),
    )
    extra = {"dataset": asdict(data_cfg), "validation": validation}
    if args.arch == "context":
        from .training.train import train_context

        _, history = train_context(dataset, terrain, cfg, None, args.out, extra)
    else:
        _, history = train(dataset, cfg, args.out, extra_meta=extra)
    if args.report:
        plot_report(history, args.report)


def _add_device_arg(sp: argparse.ArgumentParser) -> None:
    sp.add_argument(
        "--device",
        default="auto",
        help="where to train: auto (a CUDA GPU if the installed torch runs on it, else the CPU), cpu, cuda, cuda:1",
    )


def _add_dataset_args(sp: argparse.ArgumentParser) -> None:
    """Options of the training samples and device, shared by `train`, `spatial-cv` and `day-cv`."""
    _add_landcover_arg(sp)
    _add_device_arg(sp)
    sp.add_argument(
        "--background",
        choices=("map", "near-track"),
        default="near-track",
        help="where the 'no thermal here' samples are drawn: anywhere on the DEM (map), or around the pilot, away "
        "from the thermals of the flight (near-track: learns to tell a thermal from the ground around it)",
    )
    sp.add_argument("--background-radius-m", type=float, default=3000.0, help="radius of the near-track samples")
    sp.add_argument(
        "--background-weight", type=float, default=1.0, help="weight of a background sample (a thermal sample: 1)"
    )
    sp.add_argument("--background-ratio", type=float, default=2.0, help="background samples drawn per thermal sample")
    sp.add_argument(
        "--glide-weight",
        type=float,
        default=0.3,
        help="weight of a low glide sample (a thermal sample: 1); glides outnumber thermals ~15 to 1",
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="cheminee", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("gui", help="2D interactive interface")
    _add_flight_args(sp)
    sp.add_argument("--save", help="render to an image file instead of opening a window")
    sp.set_defaults(func=cmd_gui)

    sp = sub.add_parser("plan", help="compute flights and print them (no graphics)")
    _add_flight_args(sp)
    sp.set_defaults(func=cmd_plan)

    sp = sub.add_parser("view3d", help="compute flights and export an interactive 3D HTML scene")
    _add_flight_args(sp)
    sp.add_argument("--out", default="xc_flights_3d.html")
    sp.add_argument("--stride", type=int, default=3, help="DEM decimation factor of the 3D surface")
    sp.add_argument("--cdn", action="store_true", help="load plotly.js from a CDN (smaller file, needs network)")
    sp.set_defaults(func=cmd_view3d)

    sp = sub.add_parser("weather", help="show (and save) the weather resulting from the options")
    _add_flight_args(sp)
    sp.add_argument("--out", help="save the weather as a JSON file usable with --weather")
    sp.set_defaults(func=cmd_weather)

    sp = sub.add_parser("sounding", help="analyse the model sounding of the day and draw its emagram")
    _add_flight_args(sp)
    sp.add_argument("--hour-utc", type=float, default=13.0, help="hour of the emagram (UTC)")
    sp.add_argument("--out", default="emagram.png")
    sp.add_argument("--save-json", help="also save the raw Open-Meteo answer (reusable with --forecast-json)")
    sp.set_defaults(func=cmd_sounding)

    sp = sub.add_parser("fetch-weather", help="download the archived weather of every IGC flight of a directory")
    sp.add_argument("igc_dir")
    sp.add_argument("--forecast-model", default="meteofrance_seamless")
    sp.add_argument("--overwrite", action="store_true", help="replace existing .weather.json files")
    sp.add_argument("--pause", type=float, default=0.5, help="seconds between two requests")
    sp.add_argument(
        "--payload-cache",
        default=os.path.join("data", "cache", "openmeteo"),
        help="keep the raw Open-Meteo answers there: a later --overwrite converts them again without a request, "
        "as long as the variables asked for are the same (empty string: no cache)",
    )
    sp.set_defaults(func=cmd_fetch_weather)

    sp = sub.add_parser("export", help="write the flight package (JSON) read by the vautour navigation app")
    _add_flight_args(sp)
    sp.add_argument("--out", default="flight.json", help="output file")
    sp.add_argument("--triangles", type=int, default=3, help="number of triangles in the package")
    sp.add_argument("--free", type=int, default=1, help="number of free-distance flights in the package")
    sp.add_argument("--dem-attribution", help="attribution notice of the DEM (default: Copernicus DEM notice)")
    sp.add_argument("--no-graph", action="store_true", help="leave out the routing graph (smaller file)")
    sp.set_defaults(func=cmd_export)

    sp = sub.add_parser("serve", help="local web interface: 3D map, takeoff by click, weather, flights")
    sp.add_argument("dem", help="ESRI ASCII grid (.asc), WGS84 lon/lat")
    sp.add_argument("--model", help="ThermalNet checkpoint; without it the heuristic lift model is used")
    sp.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1")
    sp.add_argument("--open", action="store_true", help="open the page in the default browser")
    sp.add_argument("--no-forecast", action="store_true", help="disable Open-Meteo forecasts (no network at all)")
    _add_landcover_arg(sp)
    sp.set_defaults(func=cmd_serve)

    sp = sub.add_parser("synth-igc", help="generate synthetic IGC files (pipeline testing)")
    sp.add_argument("dem")
    sp.add_argument("--out", default="data/igc_synthetic")
    sp.add_argument("-n", type=int, default=300, help="number of flights")
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=cmd_synth)

    sp = sub.add_parser("train", help="train the thermal network from a directory of IGC files")
    sp.add_argument("dem")
    sp.add_argument("igc_dir")
    sp.add_argument("--out", default="models/thermal_net.pt")
    sp.add_argument("--epochs", type=int, default=40)
    sp.add_argument("--lr", type=float, default=2e-3)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--report", help="save a training report figure (PNG)")
    sp.add_argument(
        "--arch",
        choices=("mlp", "context"),
        default="mlp",
        help="mlp: the features of the cell; context: plus a convolutional network over the terrain around it",
    )
    _add_dataset_args(sp)
    sp.add_argument(
        "--features",
        default="default",
        help="network inputs: default (base without z_km + 4 landform features), base, all, names separated by "
        "commas, "
        "and -name to remove one (default,-z_km)",
    )
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser(
        "spatial-cv", help="train networks without whole areas of the map and score them there (unknown ground)"
    )
    sp.add_argument("dem")
    sp.add_argument("igc_dir")
    sp.add_argument("--block-km", type=float, default=30.0, help="side of the held-out squares")
    sp.add_argument("--folds", type=int, default=5)
    sp.add_argument("--buffer-km", type=float, default=3.0, help="no training sample this close to a held-out block")
    sp.add_argument(
        "--features", action="append", help="feature set of a variant, as for train (repeat to compare several)"
    )
    sp.add_argument("--epochs", type=int, default=40)
    sp.add_argument("--lr", type=float, default=2e-3)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out-dir", default=os.path.join("models", "local", "spatial_cv"))
    sp.add_argument("--radius-m", type=float, default=3000.0, help="ranking of a thermal among the ground around")
    sp.add_argument("--thermals-per-flight", type=int, help="quick: N thermals drawn per flight in each fold")
    sp.add_argument("--glides-per-flight", type=int, help="quick: N low glides drawn per flight in each fold")
    sp.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    sp.add_argument("--cache-dir", default=os.path.join("data", "cache"))
    _add_dataset_args(sp)
    sp.set_defaults(func=cmd_spatial_cv)

    sp = sub.add_parser(
        "day-cv", help="train networks without the flights of some days and score them on those days (weather inputs)"
    )
    sp.add_argument("dem")
    sp.add_argument("igc_dir")
    sp.add_argument("--folds", type=int, default=5)
    sp.add_argument(
        "--features",
        action="append",
        help="feature set of a variant, as for train (repeat; the first is the reference)",
    )
    sp.add_argument(
        "--complete-weather",
        action="store_true",
        help="only the flights whose weather file has every model field the variants read (cloud layers, ...)",
    )
    sp.add_argument("--epochs", type=int, default=40)
    sp.add_argument("--lr", type=float, default=2e-3)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out-dir", default=os.path.join("models", "local", "day_cv"))
    sp.add_argument("--radius-m", type=float, default=3000.0)
    sp.add_argument("--thermals-per-flight", type=int, help="quick: N thermals drawn per flight")
    sp.add_argument("--glides-per-flight", type=int, help="quick: N low glides drawn per flight")
    sp.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    sp.add_argument("--cache-dir", default=os.path.join("data", "cache"))
    _add_dataset_args(sp)
    sp.set_defaults(func=cmd_day_cv)

    sp = sub.add_parser(
        "evaluate", help="compare the analytical lift model and trained networks on the validation flights"
    )
    add_evaluate_args(sp)
    sp.set_defaults(func=cmd_evaluate)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
