#!/usr/bin/env python3
"""Generate synthetic satellite remote sensing datasets."""

import numpy as np
from pathlib import Path


def generate_landsat_multispectral(output_dir: Path, seed: int = 47) -> None:
    """Generate a 200x200x7 synthetic Landsat multispectral scene."""
    rng = np.random.default_rng(seed)
    rows, cols, bands = 200, 200, 7

    scene = np.zeros((rows, cols, bands), dtype=np.float32)
    x = np.linspace(0, 2 * np.pi, cols)
    y = np.linspace(0, 2 * np.pi, rows)
    xx, yy = np.meshgrid(x, y)

    for b in range(bands):
        base = 0.1 + 0.3 * (b / bands)
        spatial = (
            0.4 * np.sin((b + 1) * xx + 0.5 * b) * np.cos((b + 1) * yy + 0.3 * b)
            + 0.2 * np.sin(3 * (b + 1) * xx) * np.cos(2 * (b + 1) * yy)
        )
        noise = rng.normal(0, 0.02, (rows, cols))
        scene[:, :, b] = base + spatial + noise

    scene = np.clip(scene, 0, 1)
    np.save(output_dir / "landsat_multispectral.npy", scene.astype(np.float32))


def generate_sentinel_scene(output_dir: Path, seed: int = 48) -> None:
    """Generate a 300x300x4 synthetic Sentinel-2 scene (RGB + NIR)."""
    rng = np.random.default_rng(seed)
    rows, cols, bands = 300, 300, 4

    x = np.linspace(0, 3 * np.pi, cols)
    y = np.linspace(0, 3 * np.pi, rows)
    xx, yy = np.meshgrid(x, y)

    scene = np.zeros((rows, cols, bands), dtype=np.float32)
    for b in range(bands):
        base = 0.15 + 0.2 * b
        spatial = (
            0.5 * np.sin(xx + 0.7 * b) * np.cos(yy + 0.4 * b)
            + 0.3 * np.sin(2 * xx + 1.1 * b) * np.cos(2 * yy + 0.9 * b)
        )
        noise = rng.normal(0, 0.03, (rows, cols))
        scene[:, :, b] = base + spatial + noise

    scene = np.clip(scene, 0, 1)
    np.save(output_dir / "sentinel_scene.npy", scene.astype(np.float32))


def generate_ndvi_timeseries(output_dir: Path, seed: int = 49) -> None:
    """Generate a 36x400x600 NDVI time series (3 years, monthly)."""
    rng = np.random.default_rng(seed)
    n_time, rows, cols = 36, 400, 600

    x = np.linspace(0, 4 * np.pi, cols)
    y = np.linspace(0, 4 * np.pi, rows)
    xx, yy = np.meshgrid(x, y)

    landcover = np.zeros((rows, cols), dtype=np.uint8)
    forest = (np.sin(xx) * np.cos(yy)) > 0.2
    crop = (np.sin(2 * xx + 1.5) * np.cos(2 * yy + 0.8)) > 0.1
    water = (np.sin(3 * xx + 2.0) * np.cos(3 * yy + 1.2)) < -0.5
    landcover[forest] = 1
    landcover[crop] = 2
    landcover[water] = 3

    ndvi = np.zeros((n_time, rows, cols), dtype=np.float32)
    t = np.arange(n_time)
    for i in range(n_time):
        seasonal = 0.5 + 0.4 * np.sin(2 * np.pi * t[i] / 12 - np.pi / 2)
        forest_ndvi = 0.7 + 0.2 * seasonal
        crop_ndvi = 0.5 + 0.4 * seasonal
        water_ndvi = -0.1 + 0.05 * rng.normal(0, 1, (rows, cols))

        frame = np.where(forest, forest_ndvi, 0.3)
        frame = np.where(crop, crop_ndvi, frame)
        frame = np.where(water, water_ndvi, frame)
        frame += rng.normal(0, 0.02, (rows, cols))
        ndvi[i] = np.clip(frame, -1, 1)

    np.save(output_dir / "ndvi_timeseries.npy", ndvi)
    np.save(output_dir / "ndvi_landcover.npy", landcover)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "satellite"
    out.mkdir(parents=True, exist_ok=True)
    generate_landsat_multispectral(out)
    generate_sentinel_scene(out)
    generate_ndvi_timeseries(out)
    print(f"Satellite datasets saved to {out}")
