"""ESA WorldCover reader and land cover features, on small GeoTIFFs written here (same layout as the real tiles)."""

import struct
import zlib

import numpy as np
import pytest

from cheminee.domain import Terrain
from cheminee.landcover import worldcover as wc
from cheminee.lift import features as ft

RES = 1.0 / 12000.0


def write_tile(path, classes: np.ndarray, lon_nw: float, lat_nw: float, block: int = 256) -> None:
    """A tiled, DEFLATE-compressed, 8-bit GeoTIFF like the WorldCover tiles (little-endian classic TIFF)."""
    h, w = classes.shape
    across, down = -(-w // block), -(-h // block)
    blocks = []
    for r in range(down):
        for c in range(across):
            b = np.zeros((block, block), np.uint8)
            part = classes[r * block : (r + 1) * block, c * block : (c + 1) * block]
            b[: part.shape[0], : part.shape[1]] = part
            blocks.append(zlib.compress(b.tobytes()))
    n_tiles = len(blocks)
    entries = [  # (tag, type, values)
        (256, 4, [w]), (257, 4, [h]), (258, 3, [8]), (259, 3, [8]), (262, 3, [1]), (277, 3, [1]),
        (322, 3, [block]), (323, 3, [block]), (324, 4, [0] * n_tiles), (325, 4, [len(b) for b in blocks]),
        (339, 3, [1]), (33550, 12, [RES, RES, 0.0]), (33922, 12, [0.0, 0.0, 0.0, lon_nw, lat_nw, 0.0]),
    ]  # fmt: skip
    fmt = {3: "H", 4: "I", 12: "d"}
    ifd_at = 8
    extra_at = ifd_at + 2 + 12 * len(entries) + 4  # values longer than 4 bytes go right after the IFD

    def pack(offsets):
        ifd, extra = struct.pack("<H", len(entries)), b""
        for tag, typ, vals in entries:
            packed = struct.pack("<" + fmt[typ] * len(vals), *(offsets if tag == 324 else vals))
            if len(packed) > 4:
                ifd += struct.pack("<HHII", tag, typ, len(vals), extra_at + len(extra))
                extra += packed
            else:
                ifd += struct.pack("<HHI", tag, typ, len(vals)) + packed.ljust(4, b"\0")
        return ifd + struct.pack("<I", 0), extra

    _, extra = pack([0] * n_tiles)  # same length with the real offsets
    offsets = list(extra_at + len(extra) + np.concatenate([[0], np.cumsum([len(b) for b in blocks])[:-1]]))
    ifd, extra = pack([int(o) for o in offsets])
    with open(path, "wb") as f:
        f.write(b"II*\0" + struct.pack("<I", ifd_at) + ifd + extra + b"".join(blocks))


def test_tile_names_and_coverage():
    assert wc.tile_name(42, 6) == "ESA_WorldCover_10m_2021_v200_N42E006_Map.tif"
    assert wc.tile_name(-3, -9) == "ESA_WorldCover_10m_2021_v200_S03W009_Map.tif"
    assert wc.tiles_for(5.17, 43.61, 7.07, 44.99) == [(42, 3), (42, 6)]


def test_reader_decodes_the_blocks_of_a_window(tmp_path):
    rng = np.random.default_rng(0)
    classes = rng.choice(np.array([10, 20, 30, 60], np.uint8), (600, 700))
    path = tmp_path / wc.tile_name(42, 6)
    write_tile(path, classes, 6.0, 45.0)
    tif = wc.GeoTiff(str(path))
    assert (tif.width, tif.height, tif.lon0, tif.lat0) == (700, 600, 6.0, 45.0)
    assert np.array_equal(tif.read(100, 420, 250, 690), classes[100:420, 250:690])


def test_area_weighted_shares_and_edge_length(tmp_path):
    """Forest west of 6.01 E, grassland east of it: each cell gets the forest share of its area; the total
    length of forest edge is the length of the boundary."""
    classes = np.full((900, 600), 30, np.uint8)
    classes[:, :120] = 10  # 120 pixels = 0.01 degree
    write_tile(tmp_path / wc.tile_name(42, 6), classes, 6.0, 45.0)
    cell = 1.0 / 3600.0
    t = Terrain(np.zeros((40, 60)), lon0=6.0 + 0.5 * cell, lat0=45.0 - 0.06, cellsize_deg=cell)
    lc = wc.load_landcover(t, str(tmp_path))
    west = t.lon0 + cell * np.arange(t.nx)
    expected = np.clip((6.01 - west) / cell, 0, 1)
    assert np.allclose(lc["forest"][0], expected, atol=1e-6)
    assert np.allclose(lc["forest"] + lc["open"], 1.0, atol=1e-6)
    cell_area_ha = (t.dx * t.dy) / 1e4
    total_m = float(np.sum(lc["forest_edge_m_per_ha"]) * cell_area_ha)
    boundary_m = t.ny * cell * 111_320.0  # the boundary crosses the DEM from north to south
    assert total_m == pytest.approx(boundary_m, rel=0.01)


def test_missing_tile_is_no_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="N42E006"):
        wc.mosaic(str(tmp_path), 6.1, 44.1, 6.2, 44.2)


def test_landcover_features(terrain):
    """PLAND within 300 m (a disc mean of the shares) and forest edge density (hm per hectare)."""
    names = ft.DEFAULT_FEATURES + ft.LANDCOVER_STATIC
    stack = ft.static_stack(terrain, names)
    layers = ft.static_layers(names)
    cell = stack[layers.index("lc_forest_cell")]
    disc = stack[layers.index("lc_forest_300m")]
    assert np.array_equal(cell, terrain.landcover["forest"])
    assert np.allclose(disc, terrain.disc_mean(terrain.landcover["forest"], 300.0), atol=1e-6)
    shares = sum(stack[layers.index(n)] for n in ("lc_forest_300m", "lc_open_300m", "lc_bare_300m"))
    assert np.allclose(shares, 1.0, atol=1e-5)  # the fixture has only these three
    bare = Terrain(terrain.z, terrain.lon0, terrain.lat0, terrain.cell_deg)
    with pytest.raises(ValueError, match="--landcover"):
        ft.static_stack(bare, names)


def test_crop_keeps_the_land_cover(terrain):
    from cheminee.training.evaluate import crop

    win = crop(terrain, 1000.0, 1500.0, 4000.0, 5200.0)
    r0, c0 = (int(round(float(v))) for v in terrain.xy_to_rowcol(*terrain.lonlat_to_xy(
        *win.xy_to_lonlat(*win.rowcol_to_xy(0, 0)))))  # fmt: skip
    assert np.array_equal(win.landcover["bare"], terrain.landcover["bare"][r0 : r0 + win.ny, c0 : c0 + win.nx])
