"""Digital elevation model on a regular lon/lat grid, with a local metric frame."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .sun import sun_vector

EARTH_M_PER_DEG = 111_320.0


class Terrain:
    """DEM with a local metric frame: x = east, y = north (m), origin = SW corner.

    The elevation array `z` has row 0 at the NORTH edge (raster convention).
    """

    def __init__(self, z: np.ndarray, lon0: float, lat0: float, cellsize_deg: float, landcover: dict | None = None):
        self.z = z.astype(np.float32)
        # optional land cover layers on the same grid (landcover.load_landcover): name -> (ny, nx) array
        self.landcover = landcover
        self.ny, self.nx = z.shape
        self.lon0, self.lat0, self.cell_deg = lon0, lat0, cellsize_deg
        self.lat_mid = lat0 + 0.5 * self.ny * cellsize_deg
        self.lon_mid = lon0 + 0.5 * self.nx * cellsize_deg
        self.dy = cellsize_deg * EARTH_M_PER_DEG
        self.dx = self.dy * np.cos(np.radians(self.lat_mid))
        self.width, self.height = self.nx * self.dx, self.ny * self.dy

        # Surface normal (east, north, up). Row index grows southward -> flip dz/dy.
        dz_drow, dz_dcol = np.gradient(self.z)
        dzdx, dzdy = dz_dcol / self.dx, -dz_drow / self.dy
        norm = np.sqrt(dzdx**2 + dzdy**2 + 1.0)
        self.normal = np.stack([-dzdx / norm, -dzdy / norm, 1.0 / norm]).astype(np.float32)
        self.slope = np.arccos(self.normal[2])  # rad
        self._tpi: dict[float, np.ndarray] = {}

    @classmethod
    def from_asc(cls, path: str) -> Terrain:
        """Load an ESRI ASCII grid (.asc, WGS84 lon/lat). Header length is auto-detected."""
        header, n_header = {}, 0
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2 and parts[0][0].isalpha():
                    header[parts[0].lower()] = float(parts[1])
                    n_header += 1
                else:
                    break
        z = np.loadtxt(path, skiprows=n_header, dtype=np.float32)
        nodata = header.get("nodata_value")
        if nodata is not None:
            z[z == nodata] = np.nan
        if np.isnan(z).any():  # fill holes with the lowest altitude
            z = np.where(np.isnan(z), np.nanmin(z), z)
        cell = header["cellsize"]
        lon0 = header.get("xllcorner", header.get("xllcenter", 0.0) - 0.5 * cell)
        lat0 = header.get("yllcorner", header.get("yllcenter", 0.0) - 0.5 * cell)
        print(f"[terrain] {path}: {z.shape[1]}x{z.shape[0]} cells, z in [{z.min():.0f}, {z.max():.0f}] m")
        return cls(z, lon0, lat0, cell)

    # -- coordinate helpers -------------------------------------------------- #
    def xy_to_rowcol(self, x, y):
        return (self.ny - 0.5) - np.asarray(y) / self.dy, np.asarray(x) / self.dx - 0.5

    def rowcol_to_xy(self, row, col):
        return (np.asarray(col) + 0.5) * self.dx, (self.ny - 0.5 - np.asarray(row)) * self.dy

    def xy_to_lonlat(self, x, y):
        return (
            self.lon0 + np.asarray(x) / self.dx * self.cell_deg,
            self.lat0 + np.asarray(y) / self.dy * self.cell_deg,
        )

    def lonlat_to_xy(self, lon, lat):
        return (
            (np.asarray(lon) - self.lon0) / self.cell_deg * self.dx,
            (np.asarray(lat) - self.lat0) / self.cell_deg * self.dy,
        )

    def contains(self, x, y):
        x, y = np.asarray(x), np.asarray(y)
        return (x >= 0) & (x <= self.width) & (y >= 0) & (y <= self.height)

    def sample(self, grid: np.ndarray, x, y) -> np.ndarray:
        """Bilinear sampling of a (ny, nx) grid at metric coordinates."""
        r, c = self.xy_to_rowcol(x, y)
        out = ndimage.map_coordinates(grid, [np.atleast_1d(r), np.atleast_1d(c)], order=1, mode="nearest")
        return out.reshape(np.shape(r))

    # -- derived fields -------------------------------------------------------- #
    def tpi(self, radius_m: float = 600.0) -> np.ndarray:
        """Topographic position index: altitude minus the mean altitude around (m).

        Positive on ridges and upper slopes, negative in valleys.
        """
        if radius_m not in self._tpi:
            r = max(1, int(radius_m / self.dy))
            self._tpi[radius_m] = self.z - ndimage.uniform_filter(self.z, 2 * r + 1, mode="nearest")
        return self._tpi[radius_m]

    def tpi_disc(self, radius_m: float) -> np.ndarray:
        """Topographic position index of Weiss (2001), as used by De Reu et al. (2013): altitude minus the mean
        altitude of the cells within a DISC of radius_m (m). Cells beyond the DEM edge are left out of the mean.
        Positive on ridges and spurs, negative in valleys; the radius sets the scale of the landform."""
        key = ("disc", radius_m)
        if key not in self._tpi:
            self._tpi[key] = (self.z - self.disc_mean(self.z, radius_m)).astype(np.float32)
        return self._tpi[key]

    def disc_mean(self, grid: np.ndarray, radius_m: float) -> np.ndarray:
        """Mean of a (ny, nx) grid over the cells within radius_m of each cell (a disc in metres); cells beyond
        the DEM edge are left out of the mean."""
        from scipy.signal import fftconvolve

        ry, rx = int(radius_m / self.dy), int(radius_m / self.dx)
        yy, xx = np.mgrid[-ry : ry + 1, -rx : rx + 1]
        disc = ((yy * self.dy) ** 2 + (xx * self.dx) ** 2 <= radius_m**2).astype(np.float32)
        total = fftconvolve(np.asarray(grid, dtype=np.float64), disc, mode="same")
        count = fftconvolve(np.ones(self.z.shape), disc, mode="same")
        return total / np.maximum(count, 1.0)

    def curvatures(self, smooth_m: float = 90.0) -> tuple[np.ndarray, np.ndarray]:
        """(profile, plan) curvature in 1/m, positive where the ground is convex (spurs, slope breaks, ridges).

        Partial derivatives of the 3 x 3 polynomial of Zevenbergen & Thorne (1987) (central differences), and the
        curvature formulas of Shary (1995) and Florinsky (1998), with p = dz/dx, q = dz/dy, r, s, t the second
        derivatives:
            profile (along the slope)  k_v = -(p^2 r + 2 p q s + q^2 t) / ((p^2 + q^2) (1 + p^2 + q^2)^1.5)
            plan (along the contour)   k_h = -(q^2 r - 2 p q s + p^2 t) / ((p^2 + q^2) (1 + p^2 + q^2)^0.5)
        Curvatures amplify DEM noise (Florinsky 1998): the DEM is first smoothed by a gaussian of sigma smooth_m.
        Both are 0 on flat ground, where they are not defined.
        """
        key = ("curv", smooth_m)
        if key not in self._tpi:
            z = ndimage.gaussian_filter(self.z.astype(np.float64), (smooth_m / self.dy, smooth_m / self.dx))
            z = z[::-1]  # row 0 = south edge: axis 0 is y (north), axis 1 is x (east)
            q, p = np.gradient(z, self.dy, self.dx)
            t, s = np.gradient(q, self.dy, self.dx)
            _, r = np.gradient(p, self.dy, self.dx)
            g2 = p**2 + q**2
            ok = g2 > 1e-6  # slope above 0.06 degrees
            den = np.where(ok, g2, 1.0)
            k_v = np.where(ok, -(p**2 * r + 2 * p * q * s + q**2 * t) / (den * (1 + g2) ** 1.5), 0.0)
            k_h = np.where(ok, -(q**2 * r - 2 * p * q * s + p**2 * t) / (den * np.sqrt(1 + g2)), 0.0)
            self._tpi[key] = (k_v[::-1].astype(np.float32), k_h[::-1].astype(np.float32))
        return self._tpi[key]

    def horizon(self, n_az: int = 16, max_dist_m: float = 3000.0) -> np.ndarray:
        """(n_az, ny, nx) elevation angle of the horizon (rad) in n_az azimuths (k * 360 / n_az degrees, 0 = north,
        clockwise): the largest angle atan(dz / d) of the terrain seen from each cell within max_dist_m, as in
        Dozier & Frew (1990). Negative when the ground drops away in that direction. The ray is sampled every
        cell up to 10 cells, then at distances growing by 6 % (the DEM beyond its edge is left out: an edge cell
        sees a flat horizon there). A cell is in a cast shadow when the sun is below its horizon. Not cached:
        16 float32 layers of a large DEM weigh gigabytes."""
        cell = min(self.dx, self.dy)
        dists, d = [], cell
        while d <= max_dist_m:
            dists.append(d)
            d = d + cell if d < 10 * cell else d * 1.06
        out = np.zeros((n_az, self.ny, self.nx), dtype=np.float32)
        for k in range(n_az):
            az = 2 * np.pi * k / n_az
            best = np.full(self.z.shape, -np.inf, dtype=np.float32)  # tan of the horizon angle
            seen = set()
            for d in dists:
                dc, dr = int(round(d * np.sin(az) / self.dx)), int(round(-d * np.cos(az) / self.dy))
                if (dr, dc) in seen or (dr, dc) == (0, 0):
                    continue
                seen.add((dr, dc))
                if abs(dr) >= self.ny or abs(dc) >= self.nx:
                    continue
                dist = float(np.hypot(dr * self.dy, dc * self.dx))
                dst = (slice(max(-dr, 0), self.ny - max(dr, 0)), slice(max(-dc, 0), self.nx - max(dc, 0)))
                src = (slice(max(dr, 0), self.ny - max(-dr, 0)), slice(max(dc, 0), self.nx - max(-dc, 0)))
                np.maximum(best[dst], (self.z[src] - self.z[dst]) / dist, out=best[dst])
            out[k] = np.arctan(np.where(np.isfinite(best), best, 0.0))
        return out

    def sky_view_factor(self, n_az: int = 16, max_dist_m: float = 3000.0, horizon: np.ndarray | None = None):
        """Share of the sky hemisphere visible from each cell, 1 on a plain, lower in gorges and at the foot of
        cliffs: SVF = 1 - mean over the azimuths of sin(max(horizon angle, 0)) (Zakšek, Oštir & Kokalj 2011).
        `horizon`: the result of `horizon(n_az, max_dist_m)` if already computed."""
        horizon = self.horizon(n_az, max_dist_m) if horizon is None else horizon
        return (1.0 - np.mean(np.sin(np.maximum(horizon, 0.0)), axis=0)).astype(np.float32)

    def uphill(self, smooth_m: float = 500.0) -> tuple[np.ndarray, np.ndarray]:
        """Unit-ish vector field (east, north) pointing up the large-scale slope.

        Its norm goes from 0 on flat ground to 1 for slopes steeper than 10 %: used as
        the direction and relative strength of the up-slope / valley breeze.
        """
        if "uphill" not in self._tpi:
            zs = ndimage.gaussian_filter(self.z, smooth_m / self.dy)
            dz_drow, dz_dcol = np.gradient(zs)
            gx, gy = dz_dcol / self.dx, -dz_drow / self.dy
            norm = np.hypot(gx, gy)
            scale = np.clip(norm / 0.10, 0, 1) / np.maximum(norm, 1e-9)
            self._tpi["uphill"] = ((gx * scale).astype(np.float32), (gy * scale).astype(np.float32))
        return self._tpi["uphill"]

    def shadow_mask(self, az_deg: float, el_deg: float, max_dist_m: float = 4000.0) -> np.ndarray:
        """Boolean (ny, nx) mask of the cells lit by the sun (False = in a cast shadow)."""
        if el_deg <= 0:
            return np.zeros(self.z.shape, dtype=bool)
        az, tan_el = np.radians(az_deg), np.tan(np.radians(el_deg))
        step = 2.0 * self.dy
        lit = np.ones(self.z.shape, dtype=bool)
        for k in range(1, int(max_dist_m / step) + 1):
            d = k * step
            dc, dr = int(round(d * np.sin(az) / self.dx)), int(round(-d * np.cos(az) / self.dy))
            if abs(dr) >= self.ny or abs(dc) >= self.nx:
                break
            # obstacle = terrain at (row + dr, col + dc), compared with the sun ray height
            dst = (slice(max(-dr, 0), self.ny - max(dr, 0)), slice(max(-dc, 0), self.nx - max(dc, 0)))
            src = (slice(max(dr, 0), self.ny - max(-dr, 0)), slice(max(dc, 0), self.nx - max(-dc, 0)))
            lit[dst] &= self.z[src] - self.z[dst] <= d * tan_el
        return lit

    def hillshade(self, az_deg: float = 315.0, el_deg: float = 45.0) -> np.ndarray:
        return np.clip(np.tensordot(sun_vector(az_deg, el_deg), self.normal, 1), 0, 1)
