# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [semantic versioning](https://semver.org/).
The flight package has its own version number (`version` in the JSON, see [docs/flight-package.md](docs/flight-package.md)).

## [Unreleased]

### Added

- Training on an NVIDIA GPU: `--device auto|cpu|cuda|cuda:N` (`TrainConfig.device`) for `train`, `spatial-cv`
  and `day-cv`; `auto` checks that the installed torch has kernels for the GPU (Pascal needs the CUDA 12.6
  build, README 'Training on a GPU'). Networks are saved on the CPU.
- Context network (`cheminee train --arch context`, `ContextNet`): dilated convolutions over the terrain
  layers averaged to ~150 m see about 2.3 km around each cell; their maps, computed once per DEM, are fed
  to the MLP with the point features. `spatial-cv` / `day-cv` compare it with `--features context:...`.
- Land cover: `--landcover DIR` reads the ESA WorldCover 2021 tiles over the DEM (no new dependency: the
  GeoTIFF blocks are decoded with zlib) and resamples the classes onto the cells by area
  (`landcover/worldcover.py`, `Terrain.landcover`). Network features, opt-in until evaluated: shares of
  forest, low vegetation, bare ground, crops, built-up and water in the cell and within 300 m, and forest
  edge density (PLAND and ED of FRAGSTATS). The ESA notice is added to the flight package and the web page.
- Weather inputs from the model fields, opt-in: `cloud_low`, `cloud_mid`, `cloud_high`, `clear_sky_index`
  (Haurwitz 1945), `cape_log` and `lapse_rate_kkm` (docs/model.md 4.3); `fetch-weather` and the forecasts
  ask for the cloud layers and the global radiation, and keep the raw answers (`--payload-cache`).
- `cheminee day-cv`: cross-validation by day, for the inputs that describe the weather of the day (Pearson r
  on all samples, on climbs, on glides, MAE; intervals by bootstrap over the days; `--complete-weather`).
- `cheminee spatial-cv`: spatial cross-validation (Roberts et al. 2017). Networks are trained without whole
  30 km squares of the map (and a 3 km buffer) and scored on them, against the analytical model on the same
  samples; several feature sets on the same folds (`--features`, `-name` removes one). Samples keep their
  position (`ThermalDataset.x_m`, `y_m`); `EvalConfig.keep_xy` scores an area only; `evaluate` returns the
  raw predictions and ranks.
- Test flights: `train` leaves 15 % of the flights out of training and validation (`TrainConfig.test_fraction`,
  `meta.validation.test_flights`); `evaluate --split test` scores them, and refuses networks trained without
  the same test flights. The validation flights are unchanged.
- Quick evaluation: `evaluate --thermals-per-flight N --glides-per-flight N` scores whole thermals and whole low
  glides drawn at random in each flight, the same for every model (`training.evaluate.measured`).
- Eight terrain features with a published definition (`lift/features.py`, references in docs/model.md 4.3):
  disc TPI at 300 m and 2 km (Weiss 2001; De Reu et al. 2013), profile and plan curvature (Shary 1995;
  Florinsky 1998), sky view factor (Zakšek et al. 2011), cast shadows from horizon angles (Dozier & Frew 1990),
  direct insolation since sunrise (Kumar et al. 1997) and maximum upwind slope (Winstral et al. 2002); new
  `Terrain.tpi_disc`, `curvatures`, `horizon` and `sky_view_factor`, checked against analytical solutions.
- Checkpoints list their features and only those are computed: the networks trained on the 21 first features
  keep loading. New networks take the 21 first features and the 4 landform ones (`DEFAULT_FEATURES`, thermal
  rank +0.013 [+0.009, +0.017] on held-out flights); the horizon features, not significant, are opt-in
  (`cheminee train --features all`, `DatasetConfig.features`).
- `evaluate`: 95 % confidence intervals by bootstrap over the flights, and the paired difference of thermal rank
  with a reference model (`--reference`, the analytical model by default), marked significant or not. The terrain layers
  of the networks are computed once over the whole DEM and shared by the workers through a file in
  `data/cache/` (`--cache-dir`, reused by the next evaluations), so the features are exact up to the edge of a
  window; the sun of `insolation_since_sunrise_h` is computed once per distinct hour.
- Training weights per kind of sample: `cheminee train --glide-weight W --background-weight W
  --background-ratio R` (`DatasetConfig.glide_weight`, `bg_weight`, `bg_ratio`). Low glides outnumber the
  thermal samples about 15 to 1 and drove the loss; the background samples weighed about 1.5 % of it. `train`
  also reports the *thermal AUC* of the validation flights (does a thermal sample score above a background
  sample?), recorded in the checkpoint (`meta.val_thermal_auc`).
- `cheminee-kk7 evaluate` (contrib add-on): `cheminee evaluate` with the kk7 climatology alone and blended into
  the analytical model as extra models. It downloads once, before scoring, only the kk7 tiles over the evaluated
  windows (`evaluate(prepare=...)` hands them over; `--kk7-max-tiles` caps the download); the workers read the
  cache (`Kk7Factory`, picklable).
- `evaluate` is about 3.5 times faster: `NeuralLift.field(hour, mask)` runs the network on the cells of a mask
  (and those within reach of the smoothing) only, with the values of the full field there, and the evaluation
  asks for the cells it reads; `train` records the validation flights in the checkpoint (`meta.validation`:
  indices, count and SHA-256 of the file names, no names), so `evaluate` no longer reads every flight to rebuild
  the split.
- `cheminee train --background near-track`: the background pseudo-absences are drawn within 3 km of the pilot,
  away from the thermals of the flight, instead of anywhere on the DEM (`DatasetConfig.background`); the
  checkpoint records the dataset options (`meta.dataset`).
- `cheminee evaluate DEM IGC_DIR --model CKPT`: scores the analytical lift model and trained networks on the
  flights held out by `train` (same flights and split, shared through `training.dataset.iter_flights`), with the
  fields the planner sees: Pearson r, MAE and cross-entropy on the measured samples, and the rank of the real
  thermals among the ground around them (`training/evaluate.py`). Flights are scored in parallel processes
  (`--workers`, a quarter of the logical CPUs by default) on small DEM windows, so memory stays low.
- Lift features: the sun position is computed once per distinct hour instead of once per cell (identical
  values); a field of the neural lift model is about 30 % faster, in the planner too.
- Weather points. With a forecast, the planner takes the weather at 1 to 10 points: the takeoff and points
  placed by the user, or around the takeoff (3 by default: a triangle; `--weather-points N`,
  `--weather-point LON LAT` repeated). Web: *Click adds a weather point* places numbered blue points on the map
  like the takeoff, draggable, removed by a right click; automatic ones are dashed; each shows its ceiling. The
  forecasts of the points are downloaded a few at once. Between the points the weather is blended
  (`weather/points.py`): the lift field of each point weather (`lift/points.py`, for any lift model), a ceiling
  per thermal node, a wind per glide; the leg cost climbs back to the ceiling of the arrival node. A single
  weather gives exactly the former results.
- `fetch-weather` takes the weather of each IGC flight at three points of it (`igc/sites.py`: turnpoints of a
  triangle, or start / middle / farthest point), positions rounded to 0.02° and requests shared by the flights
  of the same day and place; the `.weather.json` file then holds the points and the source (`save_points`;
  files with one `Weather` are still read). Training gives each sample the weather of the nearest point.
- Flight package (still version 1): optional `graph.slots[].ceilings_m`, the ceiling of every node when the
  weather points give different ceilings; `ceiling_m` is the one of the takeoff. Readers that ignore it get leg
  durations off by the difference of ceilings divided by the climb rate.
- `data/dem/cop30/` for your own larger Copernicus DEM extracts (ignored by git, see `data/dem/README.md`).
- `data/igc/` for your own IGC tracks and `models/local/` for the networks trained on them, both ignored by
  git (only `data/igc/README.md` is versioned); `*.igc` is now ignored everywhere in the repository.
- Web interface: replay timeline under the map (play / pause, speed, follow): flown part bright, glider with a
  line to the ground, altitude, height above ground, climb rate and distance flown; lift overlay and ceiling
  follow the replay time. The 3D track carries the hour of every point.
- Web interface: extra lift models plugged in by the caller (`web.LiftChoice`), offered in a "Lift model"
  menu with their options, licence note and map attribution. `cheminee-kk7 serve` (contrib) offers the kk7
  climatology this way; cheminee itself does not depend on it.

- Weather models: tested Open-Meteo models listed in `weather.openmeteo.FORECAST_MODELS` (grid, approximate
  range, vertical profile); the web interface offers them in a menu, warns when the date is beyond the range
  and compares them all for a date (`POST /api/weather/compare`, one cached request per model).

- Planner: rising air on glides. In the lift zones met along a glide (working ridge, line of thermals) the
  pilot slows down to minimum sink and the air lifts the glider (`Params.glide_lift_efficiency`, option
  `--glide-lift`, web *Lift on glides*; 0.5 by default): glides lose less height and can gain some, never above
  the ceiling. Terrain clearance is checked on the real altitude curve, which the 3D track now shows. Sample
  DEM, June: free distance 87 -> 90 km, 13.2 -> 14.6 km/h, 25 -> 21 climbs.
- Flight package (still version 1): a glide segment can gain height, its `sink_ms` is then negative and
  `a1 > a0` (schema description and doc updated; readers must not assume that glides go down). Heights lost
  in the routing graph stay `>= 0`.
- Planner: climbs shared out like a pilot (`Params.partial_climbs`): climb only what is needed to reach a
  stronger thermal or the goal, cross weak thermals without circling, wait for a thermal (or a cloud base)
  that is not ready yet, final glide at the safety margin. The search
  keeps 3 neighbours per sector instead of 2 (`neighbours_per_sector`) to skip weak thermals. Sample DEM: June
  triangle 3.9 -> 3.3 h (14.9 -> 17.5 km/h), June free distance 80 -> 87 km, 27 November triangle 17 -> 24 km.

### Changed

- `cheminee train` defaults to the sample weights that placed the thermals best on held-out flights:
  `--background near-track --background-ratio 2 --background-weight 1 --glide-weight 0.3` (it was `map`, 0.5,
  0.03 and 1). `evaluate` counts every measured sample once, whatever the training weights.
- The default network inputs leave out the absolute altitude `z_km` (24 features): over ground held out of
  training it ranks thermals better without it (+0.005 [+0.004, +0.007], spatial cross-validation). Networks
  trained with it keep loading; `--features default,z_km` puts it back.
- `cheminee plan / export --forecast` takes the forecast at the takeoff when one is given (it was the centre of
  the map), and at three points by default.
- The sample DEM moved to `data/dem/sample/`: extract it with
  `tar -xzf data/dem/sample/rasters_COP30_sample.tar.gz -C data/dem/sample/`, then use
  `data/dem/sample/output_hh.asc`.

### Fixed

- `train` and `fetch-weather` listed every IGC file twice on case-insensitive file systems (Windows, macOS:
  `*.igc` and `*.IGC` match the same files), so each flight was trained on twice and could fall in both the
  training and validation sets. New `igc.find_igc` lists each file once.
- The final glide added earlier in this release checked the terrain under the glide with the height lost
  from the end instead of from the start: a ridge near the goal could be passed below the clearance. Fixed in
  the shared-out climbs, with a test of the clearance along every glide.
- Final glide: the last thermal was climbed to the ceiling and routes ended far above the goal (640 m above
  ground on the sample triangle), with one more climb counted after arrival in their duration and speed. Routes
  now end on arrival, after a final glide at the safety margin (see the shared-out climbs above).
- Forecast not covering the flying day (date beyond the model range, e.g. AROME two days ahead) was converted
  into a ceiling at the station altitude all afternoon. It is now refused (`ForecastUnavailable`), with a clear
  message on the command line and in the web interface.

- Triangle search: the takeoff was only left at the first possible time, so a slow morning (no thermal reachable
  yet) gave no triangle at all. Later departures are now tried every `Params.triangle_departure_step_h` (30 min)
  when they reach new thermals, and the results are merged. Example: forecast of 27 November 2026 near Digne,
  0 -> 1 triangle (17 km); unchanged results on the `good_day` preset (search time 0.3 -> 0.7 s).

### Added

- Local web interface (`cheminee serve DEM`): 3D terrain, takeoff picked by click, presets, Open-Meteo forecast
  and hand-set weather values, hourly weather preview, flight computation with live log, routes and lift field
  in 3D. Standard library HTTP server bound to 127.0.0.1, plotly.js served from the plotly package.
- Web map: ceiling of the selected hour drawn as a translucent plane over the computed area, hourly ceiling in
  the altitude profile, relief at true scale by default (x1.5 made heights look 1.5 times bigger), day of year
  and UTC offset hint under the date.
- Web map: flights drawn in 3D at their altitude by a WebGL custom layer (`static/track3d.js`): smooth line of
  constant screen width, spirals in the thermals, translucent curtain to the ground, aligned with the relief
  through MapLibre's terrain matrix and scaled with the relief exaggeration (flat on the map in 2D mode); the API
  gives each route a `track` densified every 60 m with the ground altitude.
- Web map with MapLibre GL JS 4.7.1 (vendored, BSD-3) instead of plotly: background map (OpenTopoMap, OpenStreetMap
  or none), 3D relief and hillshade from elevation tiles cut on the fly from the planner's DEM (Terrain-RGB,
  `/tiles/dem/{z}/{x}/{y}.png`), computed area outlined and its surroundings darkened, lift overlay per hour,
  thermal nodes coloured by climb rate, altitude profile of each route, `/api/elevation`. Page 1.6 MB -> 235 kB.
- Web interface speed: lift fields computed in parallel and cached per weather / day, identical requests answered
  from memory, gzip, ETag / browser cache for plotly.js and the DEM grid (5.1 MB -> 1.6 MB for a first load, 0 for
  a reload), long polling instead of a 600 ms poll.
- `Weather.override(name, value)`: an explicit value replaces the hourly series of that quantity (used by the
  command line and the web interface).

## [0.1.0] - 2026-11-24

First public version.

### Added

- Terrain from ESRI ASCII DEMs, sun geometry, glider polar, 3-point CFD scoring.
- Weather of the day: two-level or full-profile wind, breezes, cloud base, inversion, cloud cover, instability,
  snow line, cast shadows, overdevelopment, hourly series, presets and JSON files.
- Open-Meteo / Météo-France forecasts (`--forecast`, `--forecast-json`), sounding analysis by the parcel method
  and emagram (`cheminee sounding`), archived weather for IGC flights (`cheminee fetch-weather`).
- Analytical lift model and ThermalNet, a neural lift model trained on IGC tracks (`cheminee train`), with a
  synthetic track generator (`cheminee synth-igc`) and a self-consistency benchmark.
- Planner with hourly slots and MacCready speed to fly; optimiser for free distance, flat and FAI triangles and
  flight to a goal.
- matplotlib GUI, plotly 3D scene.
- Flight package format v1 (`cheminee export`) with its JSON schema, for the vautour navigation app.
