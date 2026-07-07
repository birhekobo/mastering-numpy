#!/usr/bin/env python3
"""Generate synthetic Digital Elevation Model (DEM) datasets."""

import numpy as np
from pathlib import Path


def generate_srtm_dem(output_dir: Path, seed: int = 45) -> None:
    """Generate a 300x300 synthetic SRTM-like elevation model."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 4 * np.pi, 300)
    y = np.linspace(0, 4 * np.pi, 300)
    xx, yy = np.meshgrid(x, y)

    elevation = (
        500
        + 100 * np.sin(xx) * np.cos(yy)
        + 50 * np.sin(3 * xx) * np.cos(2 * yy)
        + 25 * np.sin(5 * xx + 1.5) * np.cos(3 * yy + 0.8)
        + rng.normal(0, 5, (300, 300))
    )

    np.save(output_dir / "srtm_dem.npy", elevation.astype(np.float32))


def generate_aster_dem(output_dir: Path, seed: int = 46) -> None:
    """Generate a 500x500 synthetic ASTER-like elevation model."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 6 * np.pi, 500)
    y = np.linspace(0, 6 * np.pi, 500)
    xx, yy = np.meshgrid(x, y)

    elevation = (
        1000
        + 200 * np.sin(1.5 * xx) * np.cos(1.5 * yy)
        + 80 * np.sin(4 * xx + 1.2) * np.cos(3 * yy + 0.5)
        + 40 * np.sin(7 * xx + 2.1) * np.cos(5 * yy + 1.3)
        + 20 * np.sin(10 * xx + 0.7) * np.cos(8 * yy + 2.5)
        + rng.normal(0, 8, (500, 500))
    )

    np.save(output_dir / "aster_dem.npy", elevation.astype(np.float32))


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "dem"
    out.mkdir(parents=True, exist_ok=True)
    generate_srtm_dem(out)
    generate_aster_dem(out)
    print(f"DEM datasets saved to {out}")
