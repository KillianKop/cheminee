import json

import numpy as np
import pytest

from cheminee.config import Params
from cheminee.igc import detect_thermals, estimate_wind, find_igc, read_igc, synthetic, write_igc
from cheminee.lift import features as ft
from cheminee.lift.neural import NeuralLift, load_checkpoint
from cheminee.training import TrainConfig, build_dataset, train
from cheminee.training.dataset import weather_from_track
from cheminee.weather import Weather


def same_scores(a: dict, b: dict, abs_tol: float | None = None) -> bool:
    """Scores of `evaluate` equal key by key (numbers and intervals approximately, names exactly)."""
    assert a.keys() == b.keys()
    for key, value in a.items():
        expected = value if isinstance(value, str) else pytest.approx(value, abs=abs_tol, nan_ok=True)
        assert b[key] == expected, key
    return True


@pytest.fixture(scope="module")
def igc_dir(terrain, tmp_path_factory):
    out = tmp_path_factory.mktemp("igc")
    cfg = synthetic.SyntheticConfig(n_nodes=30, node_spacing_m=600.0, vary_weather=False)
    paths = synthetic.generate(terrain, str(out), 8, seed=3, cfg=cfg)
    assert len(paths) == 8
    return out


def test_igc_roundtrip(igc_dir, tmp_path):
    track = read_igc(str(igc_dir / "synthetic_0000.igc"))
    copy = tmp_path / "copy.igc"
    write_igc(str(copy), track)
    again = read_igc(str(copy))
    assert again.date == track.date and len(again) == len(track)
    assert np.allclose(again.lat, track.lat, atol=2e-5) and np.allclose(again.alt, track.alt, atol=1.0)


def test_thermals_and_wind_are_recovered(terrain, igc_dir):
    manifest = np.loadtxt(igc_dir / "manifest.csv", delimiter=",", skiprows=1, usecols=(2, 3))
    checked = 0
    for k, (wind_dir, wind_kmh) in enumerate(manifest):
        track = read_igc(str(igc_dir / f"synthetic_{k:04d}.igc"))
        x, y = terrain.lonlat_to_xy(track.lon, track.lat)
        thermals = detect_thermals(track.t, x, y, track.alt)
        if len(thermals) >= 3 and wind_kmh > 5:
            est_dir, est_ms = estimate_wind(thermals)
            assert abs((est_dir - wind_dir + 180) % 360 - 180) < 20
            assert abs(est_ms * 3.6 - wind_kmh) < 4
            checked += 1
    assert checked >= 1


def test_weather_sidecar_is_used(terrain, igc_dir):
    path = igc_dir / "synthetic_0000.igc"
    assert Weather.load(str(path.with_suffix(".weather.json"))).breeze_kmh == 0.0
    track = read_igc(str(path))
    x, y = terrain.lonlat_to_xy(track.lon, track.lat)
    fallback = weather_from_track(track, detect_thermals(track.t, x, y, track.alt))
    assert fallback.ceiling(14.0) == pytest.approx(np.percentile(track.alt, 99))


def test_feature_matrix_shape(terrain):
    stack = ft.static_stack(terrain)
    static = ft.sample_static(terrain, stack, np.array([1000.0, 2000.0]), np.array([1500.0, 3000.0]))
    X = ft.assemble(static, 180, np.array([9.0, 14.0]), terrain.lat_mid, terrain.lon_mid, Weather())
    assert X.shape == (2, len(ft.FEATURE_NAMES)) and np.isfinite(X).all()


def test_training_pipeline_end_to_end(terrain, igc_dir, tmp_path):
    ds = build_dataset(terrain, list(igc_dir.glob("*.igc")))
    assert len(ds) > 200 and ds.X.shape[1] == len(ft.DEFAULT_FEATURES)
    assert 0.0 <= ds.y.min() and ds.y.max() <= 1.0
    ckpt = tmp_path / "net.pt"
    _, history = train(ds, TrainConfig(epochs=8), str(ckpt))
    assert history["train_loss"][-1] < history["train_loss"][0] and np.isfinite(history["best_val_loss"])
    net, meta = load_checkpoint(str(ckpt))
    field = NeuralLift(terrain, Params(), net).field(14.0)
    assert field.shape == terrain.z.shape and 0.0 <= field.min() and field.max() <= 1.0


def test_find_igc_lists_each_file_once(tmp_path):
    # *.igc and *.IGC match the same files on Windows / macOS: each flight must still be listed once
    (tmp_path / "2024").mkdir()
    for name in ("a.igc", "2024/b.IGC", "2024/c.Igc"):
        (tmp_path / name).write_text("")
    (tmp_path / "a.weather.json").write_text("{}")
    found = find_igc(tmp_path)
    assert [p.name for p in found] == ["b.IGC", "c.Igc", "a.igc"]
    assert find_igc(tmp_path / "missing") == []


def test_evaluate_ranks_models_on_the_validation_flights(terrain, igc_dir):
    """`evaluate` scores every model on the same held-out flights; a model that knows the true lift (the
    heuristic that generated the synthetic tracks) must rank the real thermals well above chance, and a flat
    field must not."""
    import numpy as np

    from cheminee.lift import HeuristicLift
    from cheminee.training.evaluate import EvalConfig, crop, evaluate
    from cheminee.training.train import validation_flights

    class Flat:
        name = "flat"

        def __init__(self, t, p):
            self.shape = t.z.shape

        def field(self, hour):
            return np.full(self.shape, 0.3, dtype=np.float32)

    paths = sorted(igc_dir.glob("*.igc"))
    models = {"heuristic": lambda t, p: HeuristicLift(t, p), "flat": Flat}
    res = evaluate(terrain, paths, models, EvalConfig(val_fraction=0.5, tile_m=3000.0, margin_m=1000.0))
    s = res["scores"]
    assert res["n_flights"] == len(validation_flights(range(8), 0.5, 0)) and res["n_samples"] > 50
    assert s["heuristic"]["n_thermals"] > 0 and s["heuristic"]["rank_percentile"] > 0.6
    assert s["flat"]["rank_percentile"] == 0.5 and np.isnan(s["flat"]["pearson"])
    assert set(s) == {"heuristic", "flat", "constant (mean target)"}
    # parallel workers (picklable factories) give the same scores
    two = evaluate(terrain, paths, {"heuristic": HeuristicLift}, EvalConfig(0.5, 0, 3000.0, 1000.0), workers=2)
    one = s["heuristic"]
    assert same_scores(one, two["scores"]["heuristic"]) and one["reference"] == "heuristic"
    # bootstrap over the flights: the interval holds the mean, the reference differs from itself by 0
    assert one["rank_ci"][0] <= one["rank_percentile"] <= one["rank_ci"][1]
    assert one["rank_diff"] == 0.0 and s["flat"]["rank_diff_ci"][1] < 0  # flat is significantly worse
    win = crop(terrain, 1000.0, 2000.0, 3000.0, 5000.0)  # a window keeps the geographic position of the cells
    lon, lat = terrain.xy_to_lonlat(2000.0, 3500.0)
    assert np.isclose(win.sample(win.z, *win.lonlat_to_xy(lon, lat)), terrain.sample(terrain.z, 2000.0, 3500.0), atol=1)


def test_near_track_background_samples(terrain, igc_dir):
    """`background="near_track"`: the pseudo-absences lie within the radius of where the pilot was at their time,
    away from the thermals; the default draws them anywhere on the DEM, as before."""
    import dataclasses

    import numpy as np

    from cheminee.training.dataset import BACKGROUND, THERMAL, DatasetConfig, flight_samples

    track = read_igc(str(igc_dir / "synthetic_0000.igc"))
    x, y = terrain.lonlat_to_xy(track.lon, track.lat)
    cfg = DatasetConfig(background="near_track", bg_radius_m=1500.0, bg_min_dist_m=300.0)
    near = flight_samples(track, terrain, cfg, np.random.default_rng(0))
    bg = near.kind == BACKGROUND
    assert bg.sum() > 0 and np.all(near.weight[bg] == cfg.bg_weight) and np.all(near.target[bg] == 0)
    for bx, by, bt in zip(near.x[bg], near.y[bg], near.t_s[bg]):
        i = int(np.argmin(np.abs(track.t - bt)))
        assert np.hypot(bx - x[i], by - y[i]) <= 1500.0 + 1e-6
    th = near.kind == THERMAL
    d = np.hypot(near.x[bg][:, None] - near.x[th][None], near.y[bg][:, None] - near.y[th][None])
    assert d.min() >= 300.0 - 1e-6
    default = flight_samples(track, terrain, DatasetConfig(), np.random.default_rng(0))
    assert np.ptp(default.x[default.kind == BACKGROUND]) > np.ptp(near.x[bg])  # anywhere on the map
    with pytest.raises(ValueError):
        flight_samples(track, terrain, dataclasses.replace(cfg, background="nope"), np.random.default_rng(0))


def test_neural_field_on_a_mask_and_masked_evaluation(terrain, igc_dir, tmp_path):
    """A neural field computed on a mask has the values of the full field there, and `evaluate` (which computes
    the network on the cells it reads only) gives the same scores as with full fields."""
    import numpy as np
    import torch

    from cheminee.lift.neural import NeuralFactory, NeuralLift, ThermalNet, save_checkpoint
    from cheminee.training.evaluate import EvalConfig, evaluate

    torch.manual_seed(0)
    net = ThermalNet(len(ft.FEATURE_NAMES)).eval()
    lift = NeuralLift(terrain, Params(), net)
    mask = np.zeros(terrain.z.shape, dtype=bool)
    mask[50:60, 30:200] = True
    mask[180, 100] = True
    assert np.allclose(lift.field(14.0, mask=mask)[mask], lift.field(14.0)[mask], atol=1e-6)

    ckpt = str(tmp_path / "net.pt")
    save_checkpoint(ckpt, net, (64, 64, 32), {})

    class Full:  # the same network, always on the whole grid
        def __init__(self, t, p):
            self.lift = NeuralFactory(ckpt)(t, p)

        def field(self, hour):
            return self.lift.field(hour)

    cfg = EvalConfig(val_fraction=0.5, tile_m=3000.0, margin_m=1000.0)
    paths = sorted(igc_dir.glob("*.igc"))
    s = evaluate(terrain, paths, {"masked": NeuralFactory(ckpt), "full": Full}, cfg)["scores"]
    assert same_scores(s["full"], s["masked"], abs_tol=1e-6)


def test_validation_flights_recorded_by_train(terrain, igc_dir, tmp_path):
    """`train` records the validation flights (indices and a fingerprint of the file names, not the names);
    `evaluate` then reads only those flights and gets the same scores as when it rebuilds the split."""
    import torch

    from cheminee.cli import main
    from cheminee.lift import HeuristicLift
    from cheminee.lift.neural import load_checkpoint
    from cheminee.training.dataset import flights_fingerprint
    from cheminee.training.evaluate import EvalConfig, evaluate

    dem = tmp_path / "dem.asc"
    with open(dem, "w") as f:
        f.write(f"ncols {terrain.nx}\nnrows {terrain.ny}\nxllcorner {terrain.lon0}\nyllcorner {terrain.lat0}\n")
        f.write(f"cellsize {terrain.cell_deg}\n")
        np.savetxt(f, terrain.z, fmt="%.2f")
    ckpt = tmp_path / "net.pt"
    torch.manual_seed(0)
    main(["train", str(dem), str(igc_dir), "--out", str(ckpt), "--epochs", "2"])
    val = load_checkpoint(str(ckpt))[1]["validation"]
    paths = sorted(igc_dir.glob("*.igc"))
    assert val["paths_sha256"] == flights_fingerprint(paths) and val["n_paths"] == len(paths)
    assert all(p.stem not in json.dumps(val) for p in paths)  # no file name stored
    cfg = EvalConfig(tile_m=3000.0, margin_m=1000.0)
    rebuilt = evaluate(terrain, paths, {"h": HeuristicLift}, cfg)
    recorded = evaluate(terrain, paths, {"h": HeuristicLift}, cfg, validation=val["flights"])
    assert recorded["n_flights"] == rebuilt["n_flights"] == len(val["flights"])
    assert same_scores(rebuilt["scores"]["h"], recorded["scores"]["h"])


def test_sample_weights_by_kind_and_thermal_auc(terrain, igc_dir):
    """`glide_weight` / `bg_weight` set the weight of each kind of sample; the thermal AUC is 1 when every
    thermal scores above every background sample, 0.5 for a constant score."""
    from cheminee.training import DatasetConfig
    from cheminee.training.dataset import BACKGROUND, GLIDE, THERMAL
    from cheminee.training.train import thermal_auc

    paths = sorted(igc_dir.glob("*.igc"))
    ds = build_dataset(terrain, paths, DatasetConfig(glide_weight=0.2, bg_weight=0.7))
    assert ds.kind is not None and len(ds.kind) == len(ds.y)
    assert set(np.unique(ds.w[ds.kind == GLIDE])) == {np.float32(0.2)}
    assert set(np.unique(ds.w[ds.kind == BACKGROUND])) == {np.float32(0.7)}
    assert set(np.unique(ds.w[ds.kind == THERMAL])) == {np.float32(1.0)}
    kind = np.array([THERMAL, THERMAL, BACKGROUND, BACKGROUND, GLIDE])
    assert thermal_auc(np.array([0.9, 0.8, 0.1, 0.2, 5.0]), kind) == 1.0
    assert thermal_auc(np.zeros(5), kind) == 0.5
    assert np.isnan(thermal_auc(np.zeros(2), kind[:2]))


def test_evaluate_prepare_gets_every_window(terrain, igc_dir):
    """`prepare` is called once, before scoring, with boxes that contain every scored sample."""
    from cheminee.lift import HeuristicLift
    from cheminee.training.evaluate import EvalConfig, evaluate

    seen = []
    paths = sorted(igc_dir.glob("*.igc"))
    cfg = EvalConfig(val_fraction=0.5, tile_m=3000.0, margin_m=1000.0)
    evaluate(terrain, paths, {"heuristic": HeuristicLift}, cfg, prepare=seen.append)
    assert len(seen) == 1 and seen[0]
    lon_lo, lat_lo, lon_hi, lat_hi = terrain.xy_to_lonlat(0.0, 0.0) + terrain.xy_to_lonlat(
        terrain.width, terrain.height
    )
    for lon0, lat0, lon1, lat1, day in seen[0]:
        assert lon_lo - 1e-9 <= lon0 < lon1 <= lon_hi + 1e-9 and lat_lo - 1e-9 <= lat0 < lat1 <= lat_hi + 1e-9
        assert 1 <= day <= 366


def test_evaluate_shares_the_terrain_layers(terrain, igc_dir, tmp_path, capsys):
    """With a cache directory the layers are written once and reused by the next evaluation."""
    import torch

    from cheminee.lift.neural import NeuralFactory, ThermalNet, save_checkpoint
    from cheminee.training.evaluate import EvalConfig, evaluate

    torch.manual_seed(0)
    ckpt = str(tmp_path / "net.pt")
    save_checkpoint(ckpt, ThermalNet(len(ft.FEATURE_NAMES)).eval(), (64, 64, 32), {})
    paths = sorted(igc_dir.glob("*.igc"))
    cfg = EvalConfig(val_fraction=0.5, tile_m=3000.0)
    cache = str(tmp_path / "cache")
    first = evaluate(terrain, paths, {"net": NeuralFactory(ckpt)}, cfg, cache_dir=cache)["scores"]["net"]
    assert "terrain layers over the DEM" in capsys.readouterr().out
    again = evaluate(terrain, paths, {"net": NeuralFactory(ckpt)}, cfg, cache_dir=cache, workers=2)["scores"]["net"]
    assert "terrain layers read from" in capsys.readouterr().out
    assert same_scores(first, again)


def test_three_way_split_by_flight():
    """Validation flights stay those of `validation_flights`; the test flights are other flights; training
    uses neither."""
    from cheminee.training.dataset import ThermalDataset
    from cheminee.training.train import split_by_flight, test_flights, validation_flights

    flights = np.arange(100)
    val = set(validation_flights(flights, 0.15, 0).tolist())
    test = set(test_flights(flights, 0.15, 0.15, 0).tolist())
    assert len(val) == 15 and len(test) == 15 and not val & test
    assert len(test_flights(flights, 0.15, 0.0, 0)) == 0
    group = np.repeat(flights, 3)
    ds = ThermalDataset(np.zeros((300, 1), np.float32), np.zeros(300), np.ones(300), group)
    tr, va = split_by_flight(ds, 0.15, 0, 0.15)
    assert set(group[va]) == val and not set(group[tr]) & (val | test) and len(set(group[tr])) == 70


def test_quick_evaluation_draws_thermals_and_glides(terrain, igc_dir):
    """`thermals_per_flight` / `glides_per_flight` score whole thermals and whole low glides drawn at random,
    the same for every call."""
    from cheminee.training.dataset import GLIDE, THERMAL, DatasetConfig, iter_flights
    from cheminee.training.evaluate import EvalConfig, measured

    flights = list(iter_flights(terrain, sorted(igc_dir.glob("*.igc")), DatasetConfig()))
    cfg = EvalConfig(thermals_per_flight=2, glides_per_flight=1)
    for k, _, _, fs in flights:
        keep = measured(fs, cfg, k)
        assert np.array_equal(keep, measured(fs, cfg, k))
        thermals = np.unique(fs.thermal[keep][fs.kind[keep] == THERMAL])
        assert len(thermals) == min(2, len(np.unique(fs.thermal[fs.kind == THERMAL])))
        for t in thermals:  # every sample of a drawn thermal is kept
            assert np.sum(fs.thermal[keep] == t) == np.sum(fs.thermal == t)
        glide_t = np.sort(fs.t_s[keep][fs.kind[keep] == GLIDE])
        assert np.all(np.diff(glide_t) <= cfg.glide_gap_s)  # one low glide, without a pause
    full = measured(flights[0][3], EvalConfig(), flights[0][0])
    assert len(full) == np.sum(flights[0][3].kind != 2)


def test_test_split_needs_networks_trained_with_it(igc_dir, tmp_path):
    import argparse

    from cheminee.cli import evaluate_setup
    from cheminee.lift.neural import ThermalNet, save_checkpoint

    ckpt = str(tmp_path / "old.pt")
    save_checkpoint(ckpt, ThermalNet(len(ft.BASE_FEATURES)), (64, 64, 32), {"validation": {"flights": [1]}})
    args = argparse.Namespace(
        igc_dir=str(igc_dir), model=[ckpt], split="test", max_flights=None, radius_m=3000.0, reference=None,
        thermals_per_flight=None, glides_per_flight=None, dem="unused.asc",
    )  # fmt: skip
    with pytest.raises(SystemExit, match="no test flights"):
        evaluate_setup(args)


def test_spatial_folds_and_buffer():
    """Folds hold about as many thermals; the buffer keeps out of training every point within buffer_m of a
    held-out block (a square buffer, so a little more than the round one)."""
    from cheminee.training.spatial import SpatialConfig, assign_folds, in_fold, near_fold

    cfg = SpatialConfig(block_m=10000.0, n_folds=2, buffer_m=1000.0)
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 40000, 2000), rng.uniform(0, 20000, 2000)  # 4 x 2 blocks
    folds = assign_folds(x, y, cfg)
    assert len(folds) == 8 and set(folds.values()) == {0, 1}
    counts = [int(in_fold(x, y, folds, k, cfg.block_m).sum()) for k in (0, 1)]
    assert abs(counts[0] - counts[1]) < 0.2 * len(x)

    hand = {(0, 0): 0, (1, 0): 1, (0, 1): 1, (1, 1): 1}  # fold 0 = the south-west block only
    px = np.array([5000.0, 10500.0, 11500.0, 10700.0, 12000.0])
    py = np.array([5000.0, 5000.0, 5000.0, 10700.0, 15000.0])
    assert in_fold(px, py, hand, 0, cfg.block_m).tolist() == [True, False, False, False, False]
    # inside; 500 m east of the block; 1500 m east; 990 m from its corner; far away
    assert near_fold(px, py, hand, 0, cfg).tolist() == [True, True, False, True, False]


def test_feature_spec_adds_and_removes():
    from cheminee.cli import _feature_list

    assert _feature_list("default,-z_km") == tuple(n for n in ft.DEFAULT_FEATURES if n != "z_km")
    assert _feature_list("base,sunlit_now") == ft.BASE_FEATURES + ("sunlit_now",)
    with pytest.raises(ValueError, match="unknown features"):
        _feature_list("default,-nope")


def test_spatial_cross_validation_scores_each_held_out_sample_once(terrain, igc_dir, tmp_path):
    from cheminee.lift import features as feats
    from cheminee.training import DatasetConfig, TrainConfig
    from cheminee.training.evaluate import EvalConfig
    from cheminee.training.spatial import SpatialConfig, in_fold, spatial_cv

    paths = sorted(igc_dir.glob("*.igc"))
    cfg = SpatialConfig(block_m=2500.0, n_folds=2, buffer_m=300.0)
    res = spatial_cv(
        terrain, paths, {"net": feats.BASE_FEATURES}, DatasetConfig(), TrainConfig(epochs=2),
        EvalConfig(tile_m=3000.0, margin_m=1000.0), cfg, str(tmp_path / "cv"),
    )  # fmt: skip
    assert len(res["folds"]) == 2 and set(res["scores"]) == {"heuristic", "net"}
    ds = build_dataset(terrain, paths)
    measured = ds.kind != 2
    from cheminee.training.spatial import assign_folds

    folds = assign_folds(ds.x_m[ds.kind == 0], ds.y_m[ds.kind == 0], cfg)
    held = sum(int((in_fold(ds.x_m, ds.y_m, folds, k, cfg.block_m) & measured).sum()) for k in range(2))
    assert res["n_samples"] == held  # every held-out measured sample scored once
    assert res["scores"]["heuristic"]["rank_ci"][0] <= res["scores"]["heuristic"]["rank_percentile"]
    assert (tmp_path / "cv" / "fold0_net.pt").exists() and (tmp_path / "cv" / "fold1_net.pt").exists()


def test_best_weights_by_default_and_unweighted_scores(terrain, igc_dir):
    """Training defaults: the weights measured best; `evaluate` counts every measured sample once."""
    from cheminee.lift import HeuristicLift
    from cheminee.training import DatasetConfig
    from cheminee.training.evaluate import EvalConfig, evaluate

    d = DatasetConfig()
    assert (d.background, d.bg_ratio, d.bg_weight, d.glide_weight) == ("near_track", 2.0, 1.0, 0.3)
    res = evaluate(terrain, sorted(igc_dir.glob("*.igc")), {"h": HeuristicLift}, EvalConfig(val_fraction=0.5), d)
    assert np.all(res["weight"] == 1.0)


def test_day_folds_keep_each_day_whole():
    from cheminee.training.daycv import DayCVConfig, assign_day_folds

    days = np.array([1, 1, 1, 2, 3, 3, 4, 5, 5, 5, 6, 7])  # the day of each flight
    folds = assign_day_folds(days, DayCVConfig(n_folds=3))
    assert set(folds) == set(days.tolist()) and set(folds.values()) == {0, 1, 2}
    per_fold = [sum(int(np.sum(days == d)) for d, f in folds.items() if f == k) for k in range(3)]
    assert max(per_fold) - min(per_fold) <= 1  # 12 flights, about 4 per fold


def test_day_cross_validation_scores_held_out_days(terrain, igc_dir, tmp_path):
    """Every flight is scored once, by networks trained without its day."""
    from cheminee.lift import features as feats
    from cheminee.training import DatasetConfig, TrainConfig
    from cheminee.training.daycv import complete_weather, day_cv
    from cheminee.training.evaluate import EvalConfig

    paths = sorted(igc_dir.glob("*.igc"))
    assert complete_weather(paths, ("cloud_low",)) == []  # no weather file has the model fields
    variants = {"base": feats.BASE_FEATURES, "weather": feats.BASE_FEATURES + feats.WEATHER_DYNAMIC}
    res = day_cv(
        terrain, paths, variants, DatasetConfig(), TrainConfig(epochs=2),
        EvalConfig(tile_m=3000.0, margin_m=1000.0), out_dir=str(tmp_path / "cv"),
    )  # fmt: skip
    assert res["reference"] == "base" and set(res["scores"]) == {"heuristic", "base", "weather"}
    ds = build_dataset(terrain, paths)
    assert res["n_samples"] == int(np.sum(ds.kind != 2)) and res["n_flights"] == len(np.unique(ds.group))
    s = res["scores"]["weather"]
    assert s["pearson_ci"][0] <= s["pearson"] <= s["pearson_ci"][1]
    assert res["scores"]["base"]["mae_diff_ci"] == (0.0, 0.0)
    trained = __import__("torch").load(str(tmp_path / "cv" / "fold0_base.pt"), weights_only=True)
    assert trained["meta"]["fold"] == 0 and trained["feature_names"] == list(feats.BASE_FEATURES)
