#!/usr/bin/env python3
"""Master script that generates all datasets for the NumPy Mastery repository."""

import sys
from pathlib import Path

# Add synthetic package to path
sys.path.insert(0, str(Path(__file__).resolve().parent / "synthetic"))

from generate_climate import (
    generate_temperature_30yr,
    generate_precipitation_30yr,
    generate_temp_climatology,
)
from generate_dem import generate_srtm_dem, generate_aster_dem
from generate_satellite import (
    generate_landsat_multispectral,
    generate_sentinel_scene,
    generate_ndvi_timeseries,
)


def main() -> None:
    base = Path(__file__).resolve().parent

    print("=" * 50)
    print("  NumPy Mastery Dataset Generator")
    print("=" * 50)

    climate_dir = base / "climate"
    climate_dir.mkdir(parents=True, exist_ok=True)
    generate_temperature_30yr(climate_dir)
    generate_precipitation_30yr(climate_dir)
    generate_temp_climatology(climate_dir)
    print(f"[OK] Climate datasets -> {climate_dir}")

    dem_dir = base / "dem"
    dem_dir.mkdir(parents=True, exist_ok=True)
    generate_srtm_dem(dem_dir)
    generate_aster_dem(dem_dir)
    print(f"[OK] DEM datasets -> {dem_dir}")

    sat_dir = base / "satellite"
    sat_dir.mkdir(parents=True, exist_ok=True)
    generate_landsat_multispectral(sat_dir)
    generate_sentinel_scene(sat_dir)
    generate_ndvi_timeseries(sat_dir)
    print(f"[OK] Satellite datasets -> {sat_dir}")

    print("All datasets generated successfully.")


if __name__ == "__main__":
    main()
