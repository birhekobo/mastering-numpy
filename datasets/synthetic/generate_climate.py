#!/usr/bin/env python3
"""Generate synthetic climate datasets."""

import numpy as np
from pathlib import Path


def generate_temperature_30yr(output_dir: Path, seed: int = 42) -> None:
    """Generate 30 years of daily temperature data with seasonal cycle."""
    rng = np.random.default_rng(seed)
    days = 30 * 365
    t = np.arange(days)

    annual_cycle = 15 * np.sin(2 * np.pi * t / 365 - np.pi / 2)
    trend = 0.002 * t
    noise = rng.normal(0, 3, days)
    temperature = 20 + annual_cycle + trend + noise

    np.save(output_dir / "temperature_30yr.npy", temperature.astype(np.float32))


def generate_precipitation_30yr(output_dir: Path, seed: int = 43) -> None:
    """Generate 30 years of daily precipitation data."""
    rng = np.random.default_rng(seed)
    days = 30 * 365
    t = np.arange(days)

    seasonal_prob = 0.3 + 0.2 * np.sin(2 * np.pi * t / 365 + np.pi / 4)
    rain_mask = rng.random(days) < seasonal_prob
    intensity = rng.gamma(2, 5, days)
    precipitation = rain_mask * intensity

    np.save(output_dir / "precipitation_30yr.npy", precipitation.astype(np.float32))


def generate_temp_climatology(output_dir: Path, seed: int = 44) -> None:
    """Generate monthly climatology (12 values)."""
    rng = np.random.default_rng(seed)
    months = np.arange(12)
    base = 15 + 10 * np.sin(2 * np.pi * months / 12 - np.pi / 2)
    climatology = base + rng.normal(0, 0.5, 12)

    np.save(output_dir / "temp_climatology.npy", climatology.astype(np.float32))


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "climate"
    out.mkdir(parents=True, exist_ok=True)
    generate_temperature_30yr(out)
    generate_precipitation_30yr(out)
    generate_temp_climatology(out)
    print(f"Climate datasets saved to {out}")
