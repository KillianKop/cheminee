"""ESA WorldCover 2021 (10 m land cover, CC BY 4.0) onto the cells of a DEM.

The tiles are tiled, DEFLATE-compressed GeoTIFFs of 3 x 3 degrees (`ESA_WorldCover_10m_2021_v200_N42E006_Map.tif`:
north-west corner at 45 N, 6 E... the name gives the SOUTH-west corner). They are read with zlib and numpy only:
just the 1024-pixel blocks over the DEM are decoded. Each DEM cell then gets the share of its area covered by
every class (area-weighted resampling: a 10 m pixel counts for the part of it inside the cell), and the length
of forest edge per hectare, the edge density of landscape ecology (McGarigal & Marks 1995, FRAGSTATS).

Classes of WorldCover v200: 10 tree cover, 20 shrubland, 30 grassland, 40 cropland, 50 built-up, 60 bare /
sparse vegetation, 70 snow and ice, 80 permanent water bodies, 90 herbaceous wetland, 95 mangroves, 100 moss
and lichen; 0 = no data.
"""

from __future__ import annotations

import math
import os
import struct
import time
import zlib

import numpy as np
from scipy import sparse

from ..domain import Terrain

NOTICE = (
    "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover"
    " consortium"
)
TILE_DEG = 3.0
# groups of classes kept on the DEM grid (share of the cell area, 0-1)
GROUPS = {
    "forest": (10,),
    "open": (20, 30, 100),  # shrubs, grass, moss and lichen: low vegetation
    "bare": (60,),  # bare rock, scree, sparse vegetation
    "crop": (40,),
    "built": (50,),
    "water": (80, 90),  # water bodies, wetland
    "snow": (70,),
}
FOREST = 10


def tile_name(lat_sw: int, lon_sw: int) -> str:
    ns, ew = ("N" if lat_sw >= 0 else "S"), ("E" if lon_sw >= 0 else "W")
    return f"ESA_WorldCover_10m_2021_v200_{ns}{abs(lat_sw):02d}{ew}{abs(lon_sw):03d}_Map.tif"


def tiles_for(lon_min: float, lat_min: float, lon_max: float, lat_max: float) -> list[tuple[int, int]]:
    """(lat, lon) of the south-west corners of the 3-degree tiles covering a box."""
    lats = range(int(math.floor(lat_min / TILE_DEG)) * 3, int(math.ceil(lat_max / TILE_DEG)) * 3, 3)
    lons = range(int(math.floor(lon_min / TILE_DEG)) * 3, int(math.ceil(lon_max / TILE_DEG)) * 3, 3)
    return [(la, lo) for la in lats for lo in lons]


class GeoTiff:
    """Reader of a tiled, single-band, 8-bit GeoTIFF without predictor (the WorldCover layout)."""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            head = f.read(16)
            end = "<" if head[:2] == b"II" else ">"
            magic = struct.unpack(end + "H", head[2:4])[0]
            if magic != 42:
                raise ValueError(f"{path}: not a classic TIFF (BigTIFF is not supported)")
            f.seek(struct.unpack(end + "I", head[4:8])[0])
            n = struct.unpack(end + "H", f.read(2))[0]
            entries = [struct.unpack(end + "HHI4s", f.read(12)) for _ in range(n)]
            tags = {}
            for tag, typ, count, raw in entries:
                fmt, size = (
                    {1: "B", 2: "B", 3: "H", 4: "I", 12: "d", 16: "Q"}[typ],
                    {1: 1, 2: 1, 3: 2, 4: 4, 12: 8, 16: 8}[typ],
                )
                if count * size > 4:
                    f.seek(struct.unpack(end + "I", raw)[0])
                    raw = f.read(count * size)
                tags[tag] = struct.unpack(end + fmt * count, raw[: count * size])
        self.width, self.height = tags[256][0], tags[257][0]
        if tags[258][0] != 8 or tags.get(277, (1,))[0] != 1:
            raise ValueError(f"{path}: expected one 8-bit band")
        if tags.get(259, (1,))[0] not in (1, 8, 32946) or tags.get(317, (1,))[0] != 1:
            raise ValueError(f"{path}: expected DEFLATE (or no) compression without predictor")
        self.compressed = tags.get(259, (1,))[0] != 1
        self.tile_w, self.tile_h = tags[322][0], tags[323][0]
        self.offsets, self.counts = np.array(tags[324]), np.array(tags[325])
        self.res = tags[33550][0]  # degrees per pixel (square pixels)
        self.lon0, self.lat0 = tags[33922][3], tags[33922][4]  # north-west corner
        self.tiles_across = -(-self.width // self.tile_w)

    def read(self, row0: int, row1: int, col0: int, col1: int) -> np.ndarray:
        """Pixels [row0:row1, col0:col1] (row 0 = north), decoding only the blocks they touch."""
        out = np.zeros((row1 - row0, col1 - col0), dtype=np.uint8)
        with open(self.path, "rb") as f:
            for tr in range(row0 // self.tile_h, -(-row1 // self.tile_h)):
                for tc in range(col0 // self.tile_w, -(-col1 // self.tile_w)):
                    k = tr * self.tiles_across + tc
                    f.seek(int(self.offsets[k]))
                    raw = f.read(int(self.counts[k]))
                    block = np.frombuffer(zlib.decompress(raw) if self.compressed else raw, dtype=np.uint8)
                    block = block.reshape(self.tile_h, self.tile_w)
                    r0, c0 = tr * self.tile_h, tc * self.tile_w
                    rs, re = max(row0, r0), min(row1, r0 + self.tile_h)
                    cs, ce = max(col0, c0), min(col1, c0 + self.tile_w)
                    out[rs - row0 : re - row0, cs - col0 : ce - col0] = block[rs - r0 : re - r0, cs - c0 : ce - c0]
        return out


def mosaic(directory: str, lon_min: float, lat_min: float, lon_max: float, lat_max: float):
    """(classes, lon_west, lat_north, res_deg) of the WorldCover pixels covering the box, from the tiles of
    `directory` (missing tiles: no data, 0)."""
    res = 1.0 / 12000.0
    c_west, c_east = math.floor(lon_min / res + 1e-9), math.ceil(lon_max / res - 1e-9)
    r_north, r_south = math.floor(-lat_max / res + 1e-9), math.ceil(-lat_min / res - 1e-9)  # rows from 0 N, south
    out = np.zeros((r_south - r_north, c_east - c_west), dtype=np.uint8)
    found = 0
    for lat_sw, lon_sw in tiles_for(lon_min, lat_min, lon_max, lat_max):
        path = os.path.join(directory, tile_name(lat_sw, lon_sw))
        if not os.path.exists(path):
            print(f"[landcover] missing tile {os.path.basename(path)}: no data there")
            continue
        tif = GeoTiff(path)
        if not math.isclose(tif.res, res, rel_tol=1e-9):
            raise ValueError(f"{path}: pixel of {tif.res} degrees, expected 1/12000")
        t_col0, t_row0 = round(tif.lon0 / res), round(-tif.lat0 / res)  # tile origin in the global pixel grid
        cs, ce = max(c_west, t_col0), min(c_east, t_col0 + tif.width)
        rs, re = max(r_north, t_row0), min(r_south, t_row0 + tif.height)
        if cs >= ce or rs >= re:
            continue
        block = tif.read(rs - t_row0, re - t_row0, cs - t_col0, ce - t_col0)
        out[rs - r_north : re - r_north, cs - c_west : ce - c_west] = block
        found += 1
    if not found:
        names = [tile_name(*t) for t in tiles_for(lon_min, lat_min, lon_max, lat_max)]
        raise FileNotFoundError(f"no WorldCover tile over the DEM in {directory} (expected {names})")
    return out, c_west * res, -r_north * res, res


def overlap_matrix(src_edges: np.ndarray, dst_edges: np.ndarray) -> sparse.csr_matrix:
    """(n_dst, n_src) share of each destination interval covered by each source interval (increasing edges):
    area-weighted resampling along one axis."""
    rows, cols, vals = [], [], []
    j = 0
    for i in range(len(dst_edges) - 1):
        lo, hi = dst_edges[i], dst_edges[i + 1]
        while j < len(src_edges) - 1 and src_edges[j + 1] <= lo:
            j += 1
        k = j
        while k < len(src_edges) - 1 and src_edges[k] < hi:
            w = min(hi, src_edges[k + 1]) - max(lo, src_edges[k])
            if w > 0:
                rows.append(i)
                cols.append(k)
                vals.append(w / (hi - lo))
            k += 1
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(dst_edges) - 1, len(src_edges) - 1))


def load_landcover(terrain: Terrain, directory: str) -> dict[str, np.ndarray]:
    """Land cover layers on the DEM grid (row 0 = north): the share of the cell area of each group of classes
    (GROUPS, float32 0-1, no data counts in none), and `forest_edge_m_per_ha`, the length of the boundaries
    between forest and other classes inside the cell per hectare of the cell."""
    t0 = time.perf_counter()
    cs = terrain.cell_deg
    lon_max, lat_max = terrain.lon0 + terrain.nx * cs, terrain.lat0 + terrain.ny * cs
    classes, west, north, res = mosaic(directory, terrain.lon0, terrain.lat0, lon_max, lat_max)
    ny_s, nx_s = classes.shape
    lon_src = west + res * np.arange(nx_s + 1)
    lat_src = north - res * np.arange(ny_s + 1)  # decreasing: rows go south
    lon_dst = terrain.lon0 + cs * np.arange(terrain.nx + 1)
    lat_dst = lat_max - cs * np.arange(terrain.ny + 1)
    a_lon = overlap_matrix(lon_src, lon_dst)  # (nx, nx_s)
    a_lat = overlap_matrix(-lat_src, -lat_dst).tocsc()  # (ny, ny_s), on increasing -lat

    def add_strip(acc: np.ndarray, r0: int, values: np.ndarray) -> None:
        """acc += resampled values of the source rows r0..r0+len(values), on the DEM rows they touch only."""
        cols = a_lat[:, r0 : r0 + len(values)]
        hit = np.unique(cols.nonzero()[0])
        if len(hit):
            lo, hi = hit[0], hit[-1] + 1
            acc[lo:hi] += cols[lo:hi] @ (a_lon @ values.T).T

    out = {}
    for name, codes in GROUPS.items():
        share = np.zeros((terrain.ny, terrain.nx), dtype=np.float64)
        for r0 in range(0, ny_s, 1024):  # strips: the indicator of a strip only
            add_strip(share, r0, np.isin(classes[r0 : r0 + 1024], codes).astype(np.float32))
        out[name] = share.astype(np.float32)
    # forest edge: each boundary between a forest pixel and a pixel of another class (no data excluded), 10 m
    # of edge, given half to each of the two pixels; then the edge length per pixel area, resampled
    px_w_m = res * 111_320.0 * np.cos(np.radians(terrain.lat_mid))
    px_h_m = res * 111_320.0
    edge = np.zeros((terrain.ny, terrain.nx), dtype=np.float64)
    for r0 in range(0, ny_s, 1024):
        rows = min(1024, ny_s - r0)
        b0, b1 = max(r0 - 1, 0), min(r0 + rows + 1, ny_s)  # one row more each side: the boundaries between strips
        block = classes[b0:b1]
        valid = block > 0
        forest = block == FOREST
        length = np.zeros(block.shape, dtype=np.float32)
        h = (forest[:, 1:] != forest[:, :-1]) & valid[:, 1:] & valid[:, :-1]  # vertical boundaries (east-west)
        length[:, 1:] += 0.5 * h * px_h_m
        length[:, :-1] += 0.5 * h * px_h_m
        v = (forest[1:] != forest[:-1]) & valid[1:] & valid[:-1]  # horizontal boundaries (north-south)
        length[1:] += 0.5 * v * px_w_m
        length[:-1] += 0.5 * v * px_w_m
        mine = length[r0 - b0 : r0 - b0 + rows]  # the rows of this strip, with their halves of every boundary
        add_strip(edge, r0, mine / (px_w_m * px_h_m) * 1e4)  # m of edge per hectare of pixel
    out["forest_edge_m_per_ha"] = edge.astype(np.float32)
    covered = sum(out[g] for g in GROUPS)
    print(
        f"[landcover] {directory}: {nx_s}x{ny_s} WorldCover pixels onto {terrain.nx}x{terrain.ny} cells in "
        f"{time.perf_counter() - t0:.0f} s, {float(np.mean(covered > 0.5)):.1%} of the cells with data; "
        + ", ".join(f"{g} {float(out[g].mean()):.1%}" for g in GROUPS)
    )
    return out
