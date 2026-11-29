# Land cover

ESA WorldCover 2021 tiles (10 m, 11 classes, CC BY 4.0) over your DEM, read by `--landcover data/landcover`.
Only this README is versioned: the tiles are large and come from ESA.

Put here the 3 x 3 degree tiles that cover the DEM, with their original names, for instance for a DEM over
5.2-7.1 E, 43.6-45.0 N:

```
ESA_WorldCover_10m_2021_v200_N42E003_Map.tif
ESA_WorldCover_10m_2021_v200_N42E006_Map.tif
```

The name gives the south-west corner of the tile. They can be downloaded from https://esa-worldcover.org
(viewer, version 2021 v200) or from the public bucket
`https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/<name>`. No conversion is needed: cheminee
reads the GeoTIFF blocks over the DEM itself.

Any output computed with them must credit: "© ESA WorldCover project 2021 / Contains modified Copernicus
Sentinel data (2021) processed by ESA WorldCover consortium" (cheminee adds it to the flight package and the
web page when `--landcover` is given).
