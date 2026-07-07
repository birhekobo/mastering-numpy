#!/usr/bin/env python3
"""Run all synthetic dataset generators."""

from pathlib import Path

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


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent

    climate_dir = base / "climate"
    climate_dir.mkdir(parents=True, exist_ok=True)
    generate_temperature_30yr(climate_dir)
    generate_precipitation_30yr(climate_dir)
    generate_temp_climatology(climate_dir)
    print(f"Climate data -> {climate_dir}")

    dem_dir = base / "dem"
    dem_dir.mkdir(parents=True, exist_ok=True)
    generate_srtm_dem(dem_dir)
    generate_aster_dem(dem_dir)
    print(f"DEM data -> {dem_dir}")

    sat_dir = base / "satellite"
    sat_dir.mkdir(parents=True, exist_ok=True)
    generate_landsat_multispectral(sat_dir)
    generate_sentinel_scene(sat_dir)
    generate_ndvi_timeseries(sat_dir)
    print(f"Satellite data -> {sat_dir}")

    print("All synthetic datasets generated.")
