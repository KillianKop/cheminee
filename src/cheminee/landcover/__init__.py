"""Land cover data on the DEM grid (ESA WorldCover)."""

from .worldcover import GROUPS, NOTICE, load_landcover

__all__ = ["GROUPS", "NOTICE", "load_landcover"]
