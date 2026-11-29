# Model

This document describes what the code computes: the weather of the day, the lift index (analytical or learnt
from IGC tracks), then route optimisation. Every symbol is defined before it is used.

## 1. Frame and notation

| Symbol | Meaning | Unit |
|---|---|---|
| $x, y$ | position in the local frame of the DEM ($x$ east, $y$ north, origin at the south-west corner) | m |
| $z(x, y)$ | terrain altitude | m |
| $t$ | time; local time for the user, solar time ($\text{UTC} + \text{longitude}/15$) inside the weather model | h |
| $j$ | day of year (1 to 365) | – |
| $\mathbf{n}$ | unit normal of the terrain, components (east, north, up) | – |
| $\mathbf{s}(j, t)$ | unit vector pointing at the sun | – |
| $L(x, y, t)$ | **lift index**, dimensionless, in $[0, 1]$ | – |
| $w_{ref}$ | vertical air speed that corresponds to $L = 1$ (5 m/s, `Params.w_ref_ms`) | m/s |
| $H(t)$ | usable ceiling: the highest altitude a climb can reach | m |
| $\mathbf{W}(a, t)$ | synoptic wind at altitude $a$ (horizontal vector, pointing where the air goes) | m/s |

The lift index is the central quantity. Every lift model in the repository produces it, with the same physical
meaning: the vertical speed of the air in the thermal is $w_{ref} \cdot L$.

## 2. Weather (`weather/model.py`)

A `Weather` object describes the day. Scalar values describe the heart of the afternoon; hourly series
(`hourly`) can replace them.

**Wind.** Two levels are given: a low-level wind at altitude $a_1$ (1000 m by default) and a wind aloft at $a_2$
(3000 m). The wind $\mathbf{W}(a, t)$ is the linear interpolation of the two vectors between $a_1$ and $a_2$, and
constant outside.

**Breeze.** Let $\mathbf{u}(x, y)$ be the "uphill direction" field: gradient of the terrain smoothed over 500 m,
normalised, of length 0 on flat ground and 1 as soon as the slope exceeds 10 %. Let $b(t)$ be the breeze
strength, zero at night and maximal around 14:00 solar time (`breeze_kmh`). The local wind near the ground,
written $\mathbf{W}_{gnd}$, is:

$$\mathbf{W}_{gnd}(x, y, t) = \mathbf{W}(z(x, y), t) + b(t)\,\mathbf{u}(x, y)$$

**Cloud base and ceiling.** Let $T$ be the afternoon temperature and $T_d$ the dew point at the reference station
of altitude $z_s$. The cloud base, written $B(t)$, follows the 125 m per degree of spread rule, with a growth
factor $g(t)$ equal to 0.75 at 09:00 solar time and 1 from 15:00:

$$B(t) = z_s + 125\,(T - T_d)\,g(t)$$

The usable ceiling is capped by the cloud base (minus a 100 m margin) and by the inversion altitude
$z_{inv}$, top of the convective layer:

$$H(t) = \min\big(B(t) - 100,\ z_{inv}\big)$$

**Cloud cover.** Let $N \in [0, 1]$ be the fraction of covered sky. The share of clear-sky radiation that reaches
the ground, written $r$, follows the Kasten and Czeplak formula: $r = 1 - 0.75\,N^{3.4}$.

**Other parameters.** `thermal_strength` (written $\sigma$) multiplies the lift index; `snow_line_m` almost
cancels thermals above the snow line; `cast_shadows` turns on shadows cast by the terrain; `overdev_hour` brings
the end of flying forward (overdevelopment).

### 2.1 Vertical profile and emagram (`weather/sounding.py`)

A forecast model such as AROME gives, hour by hour and above one point, the temperature $T_e(a)$ and the dew
point of the ambient air at several altitudes $a$, plus the wind. The ceiling follows from the parcel method,
the one applied by hand on an emagram:

1. A parcel of air leaves the ground (altitude $z_s$) at the 2 m temperature plus an excess $\delta = 2$ °C,
   which stands for the overheating in contact with sunny ground.
2. It rises and cools by 9.8 °C per km (dry adiabat) up to the cloud base $B = z_s + 125\,(T - T_d)$, then more
   slowly above it (moist adiabat, about 5 to 6 °C per km). Its temperature at altitude $a$ is written $T_p(a)$.
3. The top of the thermals, written $a_{top}$, is the first altitude where the parcel is no longer warmer than
   the ambient air: $T_p(a_{top}) \le T_e(a_{top})$.

The usable ceiling and the instability are then:

$$H = \min(a_{top},\ B - 100), \qquad \sigma = \mathrm{clip}\Big(\big(\tfrac{\min(a_{top},\,B) - z_s}{1500}\big)^{1/3},\ 0.3,\ 1.3\Big)$$

The formula for $\sigma$ reflects that thermal strength grows like the cube root of the depth of the dry
convective layer; the scale (1500 m for $\sigma = 1$) is a choice to be calibrated. The wind of the profile
replaces the two levels of § 2: $\mathbf{W}(a, t)$ is interpolated between all available levels.

![Emagram](img/emagram_digne_2026-11-15.png)

How to read the figure (real forecast, Digne-les-Bains, 15 November 2026, 13:00 UTC): temperature in red, dew
point in blue, parcel dotted. The temperature / dew point spread at the ground is small (2 °C): the cloud base
is at 870 m, 270 m above the model ground. The yellow band is the only usable layer.

**Forecast.** `weather/openmeteo.py` queries Open-Meteo (Météo-France models) and converts the answer into a
`Sounding`, then a `Weather`: hourly ceiling and instability from the method above, wind profile, cloud cover.
Without pressure levels in the answer, the ceiling falls back on the temperature / dew point spread capped by
the boundary layer height, and the instability on CAPE (a rough mapping).

## 3. Analytical lift model (`lift/heuristic.py`)

With $\tau$ the ground heating delay (1 h by default):

$$L = \mathrm{clip}\Big(\sigma \cdot \mathrm{smooth}\big[\, I(t - \tau)\cdot r \cdot o \cdot f_s \cdot f_r \cdot f_w \cdot f_n \,\big],\ 0,\ 1\Big)$$

- $I(t) = \max(0, \mathbf{n}\cdot\mathbf{s}(j, t))$: sunshine on the slope (east faces in the morning, west faces
  in the afternoon).
- $r$: attenuation by clouds; $o \in \{0, 1\}$: cast shadow (1 when the cell sees the sun).
- $f_s$: slope factor, highest between 15° and 45°.
- $f_r$: relief factor, close to 1 on ridges and upper slopes, close to 0 at the bottom of valleys.
- $f_w$: wind factor, computed with the local wind $\mathbf{W}_{gnd}$: a bonus when it blows onto the slope
  ($-\mathbf{n}\cdot\mathbf{W}_{gnd} > 0$), a penalty in the lee, and an overall degradation as its speed nears
  35 km/h.
- $f_n$: 0.15 above the snow line, 1 elsewhere.

## 4. Learnt model (`lift/neural.py`, `training/`)

### 4.1 Target

An IGC flight gives the position and altitude of the pilot. The vertical speed **of the air** follows:
$w_{air} = w_{pilot} + w_{sink}$, where $w_{pilot}$ is the measured vertical speed of the glider (averaged over
20 s) and $w_{sink}$ its sink rate in still air (1.25 m/s). The training target, written $y$, is:

$$y = \mathrm{clip}\!\left(\frac{w_{air}}{w_{ref}},\ 0,\ 1\right)$$

that is, directly a lift index.

### 4.2 Samples taken from a flight (`training/dataset.py`)

| Kind | Where | Target $y$ | Weight |
|---|---|---|---|
| Thermal | **entry** point of the thermal, once per minute of climb | mean climb rate + $w_{sink}$ | 1 |
| Low glide | under the pilot, when 30 to 400 m above the ground | instantaneous $w_{air}$ | 0.3 (`--glide-weight`) |
| Background | within 3 km of the pilot at a random time, at least 400 m from the thermals of the flight (`--background near-track`, default), or a random point of the DEM (`--background map`); 2 per thermal sample (`--background-ratio`) | 0 | 1 (`--background-weight`) |

These weights are the best of the variants measured on the validation flights: thermal rank 0.850, against
0.699 with the options of the first networks (backgrounds anywhere on the DEM, 0.5 per thermal sample at weight
0.03, glides at weight 1). The scores of `evaluate` count every measured sample once, whatever the training
weights.

Low glides are about 15 times more numerous than thermal samples: at equal weights they make most of the loss,
and a vario on a glide says more about the hour and the luck of the pilot than about where the thermals are.
The *thermal AUC* printed by `train` (probability that a thermal sample scores above a background sample of the
validation flights) measures the part that matters to the planner.

- A **thermal** is a phase where the smoothed vertical speed exceeds 0.5 m/s for at least 60 s, with at least
  50 m of gain and a ground track that turns (at least 3°/s on average). A straight climb in rising air is not
  a thermal: it counts as a low glide.
- The thermal is attributed to its entry point, because the column drifts with the wind during the climb.
- **Flight weather**: read from `flight.weather.json` when it exists; otherwise the wind is estimated from the
  drift of the thermals, the ceiling from the highest altitude reached, and the rest is left at defaults.
  `cheminee fetch-weather` creates the file from forecast archives, at three points of the flight
  (`igc/sites.py`): the three fixes forming the largest triangle (the turnpoints of a triangle flight), or, when
  that triangle is flat (area below 10 % of the equilateral triangle of the same perimeter), the takeoff, the
  farthest fix and the fix closest to the middle of the two. Each sample takes the weather of the **nearest**
  point. Positions are rounded to 0.02° before the request.

### 4.3 Input features (`lift/features.py`)

Up to 29 features per sample, computed the same way for training and inference. The 21 first ones:

| Group | Features |
|---|---|
| Terrain (7) | altitude, slope, east and north components of the normal, topographic position, components of $\mathbf{u}$ (breeze direction) |
| Sun (4) | sunshine $\mathbf{n}\cdot\mathbf{s}$ at $t$, $t - 1$ h and $t - 2$ h; sine of the sun elevation |
| Wind (2) | exposure to the local wind $-\mathbf{n}\cdot\mathbf{W}_{gnd}$; speed of $\mathbf{W}_{gnd}$ |
| Weather (4) | lost radiation $1 - r$, instability $\sigma$, ceiling height above the ground, snow-covered ground (0/1) |
| Calendar (4) | sine and cosine of the day of year; sine and cosine of the solar hour |

A checkpoint lists the features it was trained on, and only those are computed for it: networks trained on the
21 first features keep working, with the same inputs.

#### Terrain features with a published definition

Each one is a standard land-surface parameter of geomorphometry or of radiation modelling, with its formula
from the reference. `tests/test_terrain_features.py` checks them against analytical solutions (paraboloids,
cone, wall, horizontal plain). Whether each one helps to place thermals is not taken from the literature: it
is measured on held-out flights (section 4.5).

| Feature | Definition | Reference | Why it may matter for thermals |
|---|---|---|---|
| `tpi_300m_radius`, `tpi_2000m_radius` | $z - \bar z_{disc(r)}$, mean over a disc of radius 300 m and 2 km, in units of 100 m | Weiss (2001); multi-scale use: De Reu et al. (2013) | spurs and ridges at the scale of a face and of a valley: the slope flows converge on them (Whiteman 2000) |
| `profile_curvature_km` | $k_v = -\dfrac{p^2 r + 2pqs + q^2 t}{(p^2+q^2)(1+p^2+q^2)^{3/2}}$, 1/km | Shary (1995), Florinsky (1998); derivatives of Zevenbergen & Thorne (1987) | convex breaks of slope, where the up-slope flow separates from the ground |
| `plan_curvature_km` | $k_h = -\dfrac{q^2 r - 2pqs + p^2 t}{(p^2+q^2)(1+p^2+q^2)^{1/2}}$, 1/km | same | spurs (convex contours) gather the up-slope flow, gullies spread it |
| `sky_view_factor` | $1 - \frac{1}{N}\sum_i \sin \max(\gamma_i, 0)$ over $N = 16$ azimuths | Zakšek, Oštir & Kokalj (2011) | gorges and the foot of cliffs see less sky: less diffuse light, slower heating |
| `sunlit_now` | 1 if the sun elevation exceeds the horizon angle $\gamma$ in the azimuth of the sun | Dozier & Frew (1990) | cast shadows: a shaded slope does not heat |
| `insolation_since_sunrise_h` | $\int_{sunrise}^{t} \max(\mathbf{n}\cdot\mathbf{s}, 0)\,\mathbb{1}_{lit}\,d\tau$ (h), steps of 15 min | geometric part of Kumar, Skidmore & Knowles (1997) | the ground stores the heat received since the morning |
| `wind_shelter_rad` | $S_x$ = horizon angle in the direction the synoptic wind comes from (0 below 0.5 m/s) | Winstral, Elder & Davis (2002) | lee of a ridge: sheltered, often turbulent air |

#### Land cover (`--landcover`, ESA WorldCover 2021)

The 10 m classes of ESA WorldCover 2021 (Zanaga et al. 2022) are resampled onto the DEM cells by area: each
cell gets the share of its area covered by each group of classes (`landcover/worldcover.py`; the GeoTIFF
blocks over the DEM are decoded with zlib). Groups: forest (tree cover), open (shrubland, grassland, moss and
lichen), bare (bare or sparse vegetation: rock, scree), crop, built, water (water bodies, wetland), snow.

| Feature | Definition | Reference | Why it may matter for thermals |
|---|---|---|---|
| `lc_forest_cell`, `lc_bare_cell` | share of the cell covered by forest, by bare ground | proportion of a class, PLAND (McGarigal & Marks 1995) | rock and dry grass heat faster than forest (lower heat capacity and evaporation) |
| `lc_forest_300m`, `lc_open_300m`, `lc_bare_300m`, `lc_crop_300m`, `lc_built_300m`, `lc_water_300m` | the same shares, mean over a disc of 300 m | PLAND within a moving window | the source area of a thermal is larger than a cell |
| `lc_forest_edge_300m` | length of the boundaries between forest and other classes per hectare, mean over a 300 m disc, in hm/ha | edge density ED (McGarigal & Marks 1995) | contrasts of surface heating at forest edges |

Each boundary between two 10 m pixels of which one is forest gives 10 m of edge, half to each pixel; pixels
without data are left out. `tests/test_landcover.py` checks the shares on a known boundary and that the total
edge length is the length of the boundary.

Result of the spatial cross-validation (section 4.6, same 5 folds, 11740 held-out thermals): with the 9 land
cover features the network ranks the thermals of unknown ground worse, -0.008 [-0.010, -0.006] (0.834 against
0.842; top 10 % 54.2 % against 56.6 %), worse in 4 folds out of 5. Like the absolute altitude, the land cover
lets the network learn what the thermals of its training areas grow on, which does not transfer: in mountains
the land cover follows the relief, which the network sees already, and the thermal entry point is not the
ground source. The land cover features stay opt-in.

#### Weather of the day from the model fields

Read from the hourly fields of the forecast model (Open-Meteo; native AROME fields), at the nearest weather
point, at the solar hour of the sample. A weather without them (manual, older weather files) gets the neutral
value of the last column.

| Feature | Definition | Reference | Without the field |
|---|---|---|---|
| `cloud_low`, `cloud_mid`, `cloud_high` | cloud cover of each layer (0-1) | model output | the whole cover as low cloud; 0 |
| `clear_sky_index` | global radiation / clear-sky radiation $1098 \cos z\, e^{-0.059/\cos z}$ W/m², 0 when the clear-sky value is below 50 W/m² | Haurwitz (1945), as given by Reno, Hansen & Stein (2012) | the sun factor of the analytical model (Kasten & Czeplak) |
| `cape_log` | $\ln(1 + \text{CAPE})$, CAPE in J/kg | Moncrieff & Miller (1976) | 0 |
| `lapse_rate_kkm` | $(T_{850} - T_{700}) / (z_{700} - z_{850})$, K/km | standard definition | 6.5 K/km (ICAO standard atmosphere) |

Open-Meteo gives the global radiation as the mean of the preceding hour: it is placed at the middle of that
hour.

Measured on the 177 validation flights (networks trained on the same samples, only the inputs differ; thermal
rank, 95 % interval of the paired difference with the 21 first features, bootstrap over the flights):

| Inputs | Thermal rank | Top 10 % | Difference |
|---|---|---|---|
| 21 first features | 0.850 | 61.6 % | reference |
| + 4 landform features (TPI 300 m and 2 km, curvatures) | 0.863 | 63.9 % | +0.013 [+0.009, +0.017] |
| + 4 horizon features (sky view, shadows, insolation since sunrise, wind shelter) | 0.852 | 61.9 % | +0.002 [-0.001, +0.004] |
| all 29 | 0.863 | 62.7 % | +0.013 [+0.009, +0.016] |

A new network takes the 21 first features without the absolute altitude `z_km`, and the 4 landform ones: 24
inputs (`DEFAULT_FEATURES`, `--features default`). The altitude was removed after the spatial cross-validation
(section 4.6): over ground held out of training, the network transfers better without it. It still sees the
altitude through relative, physical inputs: the ceiling above the ground, the snow line, the wind at altitude.
The horizon features did not help significantly and cost 16 more terrain layers: they stay available
(`--features all`, or names separated by commas). These numbers were used to choose the inputs, so they are a
little optimistic; the test flights (section 4.5) give the unbiased score of the chosen network.

$p = \partial z/\partial x$, $q = \partial z/\partial y$, $r, s, t$ the second derivatives (central
differences, after a gaussian smoothing of $\sigma$ = 90 m: curvatures amplify DEM noise, Florinsky 1998).
Horizon angles $\gamma_i = \max_d \arctan(\Delta z / d)$ are searched up to 3 km along 16 rays, sampled every
cell up to 10 cells, then at distances growing by 6 %; beyond the edge of the DEM the terrain is ignored.

### 4.4 Network and training (`training/train.py`)

Multilayer perceptron (24 inputs by default) → 64 → 64 → 32 → 1, SiLU activations, sigmoid output. Standardised
inputs, weighted binary cross-entropy with continuous targets, AdamW, early stopping. The **flights** (not the
points: the samples of a flight share its day and its pilot) are split in three:

| Set | Flights | Used for |
|---|---|---|
| Training | 70 % | the network learns on them |
| Validation | 15 % | early stopping, and comparing variants (weights, features) |
| Test | 15 % | nothing until the model is chosen: scored once, for an unbiased result (`evaluate --split test`) |

The checkpoint records the validation and test flight indices (`meta.validation`). Choosing among variants on
the validation flights makes the winner's validation score a little optimistic; the test flights, never used
to choose, are not.

#### Context network (`--arch context`, `lift/neural.py` ContextNet)

The MLP sees a cell through its features only. The context network adds what a small convolutional network
makes of the terrain around the cell:

1. Context grid: the terrain layers `CONTEXT_LAYERS` (slope, normal, topographic positions at 600 m, 300 m and
   2 km, curvatures, breeze direction; no absolute altitude) averaged over blocks of about 150 m (5 cells of
   COP30, `lift/features.py` `context_grid`).
2. Four 3 x 3 convolutions with dilations 1, 2, 4 and 8 (SiLU), 16 maps: each map looks 15 blocks around a
   block, about 2.3 km.
3. The maps are sampled bilinearly at the centre of the cell (`context_coords`, the same for training and
   inference) and given to the MLP with the point features.

The context depends on the terrain only: its maps are computed once per DEM, while the sun, the weather and the
time stay in the point features. Training recomputes the maps over the whole DEM at every step, which costs the
same whatever the number of samples of the step: batches of 65,536 samples (`ContextConfig`). An evaluation
window gets a margin of the reach of the network on top of the ranking disc.

### 4.5 Evaluation (`training/evaluate.py`)

`cheminee evaluate` rebuilds the samples of the flights held out by `train` (same order, same split) and asks
each lift model for its field, as the planner sees it, on a window of the DEM around each 10 km tile of the
flight (3 km margin, the radius of the ranking disc), every half hour, under the weather of the nearest weather
point. The terrain layers of the networks are computed once over the whole DEM, as for training, and every
window reads its cells from them (`data/cache/`, kept for the next evaluations of the same DEM): they are
exact up to the edge of a window. The background
pseudo-absences are left out: only the thermal and low glide samples, which are measurements, are scored.

- Agreement with the measured lift: Pearson r, weighted mean absolute error, weighted binary cross-entropy (the
  training loss). The analytical model is not calibrated to the climb rates of a pilot: its error and
  cross-entropy say little, its correlation and its ranking more.
- Ranking: for each thermal, the percentile of the model's lift at its entry point among the cells within
  3 km at that time. 0.5 is chance; a planner chooses its nodes among the best spots, so the share of thermals
  in the top 10 % of the ground around also counts (chance: 10 %).
- Confidence intervals (95 %): the flights are resampled 1000 times (bootstrap). The thermals of one flight
  share a day and a pilot, so the flight is the unit that is resampled, not the thermal. The difference of
  thermal rank with a reference model (`--reference`, the analytical model by default) is paired: both models
  are scored on the same resampled flights. A difference whose interval does not contain 0 is reported as
  significant.
- Quick evaluation, to compare many variants: `--thermals-per-flight N` scores N thermals drawn at random in
  each flight and `--glides-per-flight N` the samples of N low glides (runs of glide samples without a pause
  longer than 20 s), drawn at random too. The draw depends on the seed and the flight only, so every model is
  scored on the same samples, and the intervals are still by flight. Many flights with a few thermals each
  beat a few flights with many: the thermals of a flight are not independent. The full evaluation (the
  default) stays the reference for the final score.

Result on the 177 test flights (4031 thermals; networks trained on 825 flights with
`--background near-track --background-ratio 2 --background-weight 1 --glide-weight 0.3`, the test flights
scored once, after the choice of the inputs):

| Model | Thermal rank [95 % CI] | Top 10 % [95 % CI] | Difference with the 21 first features |
|---|---|---|---|
| Analytical model | 0.787 [0.774, 0.801] | 46.5 % [43.6, 49.4] | -0.062 [-0.068, -0.057] |
| Network, 21 first features | 0.850 [0.838, 0.862] | 61.8 % [58.9, 64.6] | reference |
| Network, default features (+ landform) | 0.866 [0.854, 0.877] | 64.8 % [62.3, 67.4] | +0.016 [+0.012, +0.020] |

The quick evaluation of the validation flights (5 thermals and 3 low glides per flight, 3 minutes instead of
about 15) gave the same ranking and +0.017 [+0.010, +0.025]. These tracks come from one region:
the scores say how well the network ranks the ground around real thermals there, not that it is safe
to fly by.

#### References

- De Reu, J. et al. (2013). Application of the topographic position index to heterogeneous landscapes.
  *Geomorphology* 186, 39-49.
- Dozier, J. & Frew, J. (1990). Rapid calculation of terrain parameters for radiation modeling from digital
  elevation data. *IEEE Transactions on Geoscience and Remote Sensing* 28(5), 963-969.
- Florinsky, I. V. (1998). Accuracy of local topographic variables derived from digital elevation models.
  *International Journal of Geographical Information Science* 12(1), 47-61.
- Kumar, L., Skidmore, A. K. & Knowles, E. (1997). Modelling topographic variation in solar radiation in a GIS
  environment. *International Journal of Geographical Information Science* 11(5), 475-497.
- Shary, P. A. (1995). Land surface in gravity points classification by a complete system of curvatures.
  *Mathematical Geology* 27(3), 373-390.
- Weiss, A. (2001). Topographic position and landforms analysis. Poster, ESRI User Conference, San Diego.
- Whiteman, C. D. (2000). *Mountain Meteorology: Fundamentals and Applications*. Oxford University Press.
- Winstral, A., Elder, K. & Davis, R. E. (2002). Spatial snow modeling of wind-redistributed snow using
  terrain-based parameters. *Journal of Hydrometeorology* 3(5), 524-538.
- Haurwitz, B. (1945). Insolation in relation to cloudiness and cloud density. *Journal of Meteorology* 2,
  154-166.
- McGarigal, K. & Marks, B. J. (1995). FRAGSTATS: spatial pattern analysis program for quantifying landscape
  structure. USDA Forest Service, General Technical Report PNW-GTR-351.
- Moncrieff, M. W. & Miller, M. J. (1976). The dynamics and simulation of tropical cumulonimbus and squall lines.
  *Quarterly Journal of the Royal Meteorological Society* 102, 373-394.
- Reno, M. J., Hansen, C. W. & Stein, J. S. (2012). Global horizontal irradiance clear sky models: implementation
  and analysis. Sandia National Laboratories, SAND2012-2389.
- Zakšek, K., Oštir, K. & Kokalj, Ž. (2011). Sky-view factor as a relief visualization technique.
  *Remote Sensing* 3(2), 398-415.
- Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200. Zenodo, doi:10.5281/zenodo.7254221.
- Zevenbergen, L. W. & Thorne, C. R. (1987). Quantitative analysis of land surface topography. *Earth Surface
  Processes and Landforms* 12(1), 47-56.

### 4.6 Unknown ground: spatial cross-validation (`training/spatial.py`)

The test flights of section 4.5 are drawn at random: they fly the same spots as the training flights, and a
network can score well there by knowing the spots of the region (as the kk7 climatology does) rather than by
understanding the terrain. `cheminee spatial-cv` measures what to expect over ground the network has never
seen, following Roberts et al. (2017):

1. The DEM is cut in squares of 30 km (`--block-km`), larger than a flying site, so a held-out square holds
   out whole massifs. The squares holding thermals are put in 5 folds (`--folds`) with about the same number
   of thermal samples (largest squares first, each into the lightest fold).
2. For each fold, the networks are trained without any sample inside its squares or within 3 km of them
   (`--buffer-km`, the radius of the ranking disc: no training thermal shares the ground around a scored one).
3. They are scored on the thermals and low glides inside its squares only, with the analytical model on the
   same samples. Every flight that crosses the squares contributes its samples there.
4. The folds are pooled: every held-out sample is scored once, by networks that never saw its area. The
   confidence intervals resample the (fold, flight) pairs.

Several feature sets can be compared on the same folds (`--features` repeated, `-name` removes a feature):
`default,-z_km`, for instance, tells whether the absolute altitude, the most regional input, helps or hurts
over unknown ground.

Result on the 150 km DEM of the training tracks (23 squares with thermals, 5 folds, quick evaluation: 5
thermals and 3 low glides per flight in each fold, 11740 thermals pooled; one square holds 46 % of the thermal
samples, the main flying site, and is a fold alone: the networks of that fold never saw it):

| Model | Thermal rank [95 % CI] | Top 10 % [95 % CI] | Difference with the analytical model |
|---|---|---|---|
| Analytical model | 0.781 [0.776, 0.786] | 44.7 % [43.7, 45.8] | reference |
| Network, default features | 0.837 [0.832, 0.842] | 53.1 % [52.0, 54.2] | +0.056 [+0.052, +0.060] |
| Network, default features without `z_km` | 0.842 [0.838, 0.847] | 56.6 % [55.5, 57.7] | +0.061 [+0.058, +0.065] |

- Over unknown ground the network keeps most of its lead: +0.056 over the analytical model, against +0.079
  on the random test flights (0.866 vs 0.787). The 0.03 it loses was knowledge of the spots.
- On the main site, held out, it scores 0.875: as well as networks that had trained on it.
- Without the absolute altitude it transfers better: +0.005 [+0.004, +0.007] in thermal rank and +3.5 points
  in top 10 %, and better in 4 folds out of 5. In one fold the network with `z_km` put fewer thermals in its
  top 10 % than the analytical model (37 % vs 39 %): it had learnt the altitude of the thermals of the other
  areas.
- These squares are parts of one region, under one climate: another mountain range
  may still be harder.

Reference: Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial,
hierarchical, or phylogenetic structure. *Ecography* 40(8), 913-929.

### 4.7 Weather of the day: cross-validation by day (`training/daycv.py`)

The weather inputs (cloud layers, clear-sky index, CAPE, lapse rate: section 4.3) are the same over the ground
around a thermal at a given time, so they cannot change its thermal rank: they change how strong the lift is.
`cheminee day-cv` measures that:

1. The flying days are put in 5 folds with about the same number of flights. All the flights of a day share
   its weather: a network that trained on one of them would know the day, so a day is never split.
2. For each fold, the networks are trained without the flights of its days and score every flight of its days.
3. Scores, pooled over the folds: Pearson r of the predicted and the measured lift index on every measured
   sample, on the thermal samples only (climb rates) and on the low glides only, and the mean absolute error.
   The 95 % intervals and the paired differences with the first variant resample the days (bootstrap).

`--complete-weather` keeps the flights whose weather file has every model field the variants read: a weather
without them gets neutral values, which are not the weather of the day.

Result on the 255 flights (97 days) whose weather file had the model fields, 5 folds of days:

| Model | Pearson r | r, thermals | r, low glides | MAE |
|---|---|---|---|---|
| Analytical model | 0.135 [0.116, 0.158] | 0.129 [0.099, 0.162] | 0.148 [0.123, 0.178] | 0.191 |
| Network, default features | 0.195 [0.174, 0.218] | 0.137 [0.101, 0.182] | 0.237 [0.219, 0.257] | 0.155 |
| + the 6 weather features | 0.193 [0.175, 0.213] | 0.136 [0.100, 0.179] | 0.235 [0.220, 0.251] | 0.155 |

Paired differences of the weather features: -0.002 [-0.010, +0.006] (all samples), -0.001 [-0.020, +0.017]
(thermals), +0.000 [-0.001, +0.001] (MAE): no measurable effect. They stay opt-in.

Why: the day explains little of the measured lift in these tracks. The share of the variance of the climb
rates between days is 8.4 % (1.1 % for the glides); predicting each thermal of a flight by the mean climb of
the other flights of the same day, a perfect knowledge of the day, gives r = 0.152 on the thermals (0.050 on
the glides). The network is at 0.137 already, with the weather summary it had (ceiling, instability, cloud
cover). The rest varies from one thermal to the next within a day. Pilots fly mostly on good days: the days
that would differ most are not in the tracks.

## 5. Planner (`planning/planner.py`)

### 5.1 Nodes and hourly slots

Thermal nodes are the local maxima of $\max_t L$, at least 1.2 km apart (70 nodes). The climb rate at node $k$
at time $t$, written $c_k(t)$, is:

$$c_k(t) = w_{ref}\,L_k(t) - w_{circ}$$

where $w_{circ}$ is the sink rate of the glider while circling (1.3 m/s). A node is usable when
$c_k \ge 0.5$ m/s. The day is cut into one-hour slots; within a slot the ceiling $H$ and the glide wind (taken
half-way between the ceiling and the nodes) are constant.

**Weather at several points** (`Params.weather_points`, `weather/points.py`). With a forecast the weather is
taken at $K$ points $P_k$ ($1 \le K \le 10$, 3 by default): the takeoff and points placed by the user or, by
default, the other vertices of a regular polygon through the takeoff, pointing towards the map centre: the
equilateral triangle of side 20 km at most for $K = 3$, the same circle for more points (`planning/sites.py`).
Between them it is blended with smooth inverse-distance weights

$$\omega_k(x) = \frac{1 / (d_k(x)^2 + L^2)}{\sum_m 1 / (d_m(x)^2 + L^2)}, \qquad L = 2 \text{ km},$$

so that each point rules around it and the weights sum to 1. Then:
- the lift field is $\sum_k \omega_k\, L^{(k)}(x, t)$, where $L^{(k)}$ is the lift model under the weather of
  point $k$ (`lift/points.py`, for any lift model);
- node $i$ climbs to its own ceiling $H_i = \sum_k \omega_k(x_i)\, H^{(k)}$; along a glide the ceiling goes
  linearly from $H_i$ to $H_j$;
- the wind of a glide is blended at the middle of the leg;
- the leg cost climbs back in $j$ up to $H_j$: $\max(0,\ \text{loss} + H_j - H_i) / c_j$;
- a storm at any point ends the day for all.

With a single weather the weights are all 1 and nothing changes.

### 5.2 Speed to fly on a glide

![Speed to fly](img/speed_to_fly.png)

For a leg of length $d$ from node $a$ to node $b$, write $v$ the airspeed, $s(v)$ the sink rate given by the
polar (a parabola through three points: minimum sink, trim speed, full speed bar) and $v_{gnd}(v)$ the ground
speed along the leg, from the wind triangle with the wind of the slot. The total time of the leg, written
$\Delta t$, adds the glide and the climb, at node $b$, back to the height lost:

$$\Delta t(v) = \frac{d}{v_{gnd}(v)} + \frac{1}{c_b}\cdot\frac{d\,s(v)}{v_{gnd}(v)}$$

The planner keeps the speed $v$ that minimises $\Delta t$ among ten speeds of the polar, under two constraints:
keep 60 m of clearance above the terrain along the whole glide (started at the ceiling), and arrive at least
120 m above $b$. This is MacCready's reasoning: fly faster when the next thermal is strong, and into the wind.
The mean speed of the flight is therefore no longer a parameter: it is a result.

**Rising air on the glide.** The glide is followed at 63 points. Where the lift field is above the usable
threshold ($L \ge L_{min}$: a working ridge, a line of thermals) the air rises at
$w = \eta\, w_{ref}\, L$, with $\eta$ = `glide_lift_efficiency` (0.5: flying straight, the glider meets about
half the speed of a thermal core), and the pilot slows down to minimum sink, as MacCready says to do in rising
air. Elsewhere the air is taken as still and the glide is flown at $v$. The height lost from the start to each
point, and the time, are summed point by point; the altitude can go up where $w$ exceeds the minimum sink, never
above the ceiling: $h_s = h_0 - \delta_s - \max(0,\ h_0 - H - \min_{u \le s} \delta_u)$, with $\delta_s$ the
height lost up to point $s$. Clearance and arrival margin are checked on that curve, and the 3D track shows it.
`--glide-lift 0` gives still air on every glide.

**Climbing like a pilot.** The search climbs back to the ceiling in every thermal: it keeps the graph small
(one state per node and time) and gives each leg the MacCready cost above. Once a route is chosen, its climbs
are shared out along it (`Params.partial_climbs`, on by default), with the greedy rule of the "gas station
problem": altitude is fuel and a metre climbed at node $k$ costs $1 / c_k$ seconds.

- In a thermal, if a stronger thermal further on, or the goal, can be reached without climbing above the
  ceiling, the pilot climbs just enough to reach it; otherwise they climb to the ceiling.
- A thermal not worth circling is crossed in a straight line, with the rising air it gives on the way (see
  above): dolphin flying.
- A thermal reached before it works (the day is still building), or before the cloud base is high enough for
  the next glide, is waited for, hanging on in weak lift.
- The last climb stops at the height the final glide needs, and the flight ends on arrival.

Every departure height respects the terrain clearance along the whole glide (on its real altitude curve,
rising air included) and the arrival margin. The rule is
optimal for climb rates that do not change with time; the timeline is then recomputed with the rates of the
actual arrival times, and the full-climb plan is kept if the shared one is not faster. The search also keeps 3
neighbours per azimuth sector (`Params.neighbours_per_sector`), so that long glides skipping weak thermals are
available to it.

### 5.3 Free distance

Search in 5-minute steps: at each (node, time) the 3 best route beginnings are kept, in the sense of free
distance over 3 turnpoints (start, 3 points, end, taken in track order). The pilot may wait at takeoff; they
leave by climbing in the takeoff thermal, or otherwise by gliding straight to a nearby thermal.

## 6. Optimiser (`planning/optimizer.py`)

**Fastest paths.** `earliest(source, t)` is a time-dependent Dijkstra algorithm: it gives the earliest arrival
time at every node when leaving `source` at time $t$, leg durations being those of § 5.2 at the departure time
of each leg.

**Triangles.** For three nodes $P_1, P_2, P_3$, write $p$ the perimeter. The triangle is FAI when its shortest
side is at least 28 % of $p$. The optimiser:

1. lists every ordered triple of reachable nodes and sorts them by decreasing points
   (points $= p \times$ the coefficient of the kind);
2. for each triple, chains the fastest paths takeoff → $P_1$ → $P_2$ → $P_3$ → closing point, the latter being
   the first node reached within 5 % of $p$ from the takeoff or from $P_1$;
3. keeps the triple if the whole flight fits before the deadline, then tries its five other orders and keeps the
   one that lands first.

Since triples are examined by decreasing points, the first feasible triangle is the best over all nodes (within
the model). The following ones must differ by at least two vertices.

**Goal.** `to_goal(x, y)` returns the fastest path to the reachable node closest to the goal.

**`score` objective.** Merges free distance and triangles, ranked by points, with a diversity constraint (less
than 50 % of nodes in common).

### Scoring rules

The three route kinds and coefficients follow the French CFD rules (adjustable in `Params`):

| `--objective` | Route | Counted distance | Coefficient |
|---|---|---|---|
| `triangle` (default) | triangle through 3 turnpoints B1, B2, B3, closed within 5 % | perimeter | 1.2 (flat) or 1.4 (FAI) |
| `fai` | same, with the shortest side ≥ 28 % of the perimeter | perimeter | 1.4 |
| `free` | free distance via 3 turnpoints (4 legs, open) | sum of the 4 legs | 1.0 |
| `score` | the three kinds ranked together by points | | |

## 7. Results on synthetic data

Without real tracks, the pipeline is tested as follows: `igc/synthetic.py` simulates flights over a **hidden**
lift model, purposely different from the default analytical model (1.7 h heating delay, shifted optimal slope,
more wind-sensitive, seasonal effect, favourable altitude band), under weather drawn at random for each flight
(wind at both levels, temperature / dew point spread, inversion, cloud cover, instability, breeze). The network
only sees the IGC files and their weather files.

On 300 simulated flights (40,774 samples):

| Measure | Value |
|---|---|
| Prediction / target correlation on validation flights | 0.91 |
| Weighted mean absolute error on validation | 0.04 |
| Correlation with the hidden field, 40 random conditions — network | 0.93 on average (minimum 0.73) |
| Correlation with the hidden field, same conditions — default analytical model | 0.92 on average (minimum 0.82) |

Response to the weather: mean index of the 5 % best cells at 14:30, one parameter changed at a time.

| Situation | Hidden field | Network | Analytical model |
|---|---|---|---|
| Reference | 0.39 | 0.39 | 0.48 |
| Cloud cover 0.7 | 0.30 | 0.31 | 0.38 |
| Instability 0.75 | 0.29 | 0.31 | 0.36 |
| Wind 20 km/h | 0.24 | 0.26 | 0.33 |

![Training](img/training_report.png)

![Field comparison](img/synthetic_benchmark.png)

What these numbers say:

- From tracks alone, the network recovers the spatial structure of the hidden field, its amplitude, and its
  sensitivity to cloud cover, instability and wind.
- In spatial correlation it is on par with the analytical model, not above it, and its worst case is worse.
  This is expected: the analytical model belongs to the same family of formulas as the generator.
- These results validate the software pipeline. They say **nothing** about the ability of the network to
  predict real thermals: that can only be measured on real tracks.

## 8. Ideas

- Train on real tracks, with the weather of each flight taken from a reanalysis.
- Land cover (forest, rock, meadow) as terrain features.
- Horizontally varying wind at a finer scale than the three weather points (valley channelling, convergence).
- Weather points that follow the route being searched, or a regular grid of forecasts over the map.
- Airspace and landing fields as optimiser constraints.
- Altitude as a state of the search itself (the climbs are only shared out after the search today), and
  climb rates that weaken near the top of the thermal.
- Free distance: end with a glide beyond the last thermal, to the farthest reachable point.
