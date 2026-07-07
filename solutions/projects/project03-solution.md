# Project 03: Temperature Analysis — Solution

## Overview
Analyze global temperature data for 10 cities and a gridded European region. Compute moving averages, detect heatwaves, bootstrap trend uncertainty, and perform seasonal decomposition.

## Complete Solution Code

```python
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load Data
city_temps = np.load("../../datasets/climate/city_temps.npy")
city_names = np.load("../../datasets/climate/city_names.npy", allow_pickle=True)
regional_temp = np.load("../../datasets/climate/regional_temp.npy")
region_lat = np.load("../../datasets/climate/region_lat.npy")
region_lon = np.load("../../datasets/climate/region_lon.npy")
n_days, n_cities = city_temps.shape

# Step 2: Moving Average
def moving_average(data, window):
    return np.convolve(data, np.ones(window)/window, mode="valid")

ma_365 = moving_average(city_temps[:, 0], 365)
print(f"365-day MA length: {len(ma_365)}")

# Step 3: Global Mean and Trend
global_mean = city_temps.mean(axis=1)
annual_mean = global_mean.reshape(-1, 365).mean(axis=1)
X = np.column_stack([np.ones(30), np.arange(30)])
beta = np.linalg.inv(X.T @ X) @ X.T @ annual_mean
print(f"Warming trend: {beta[1]:.3f}°C/year, R² = {1 - np.sum((annual_mean - X@beta)**2)/np.sum((annual_mean - annual_mean.mean())**2):.4f}")

# Step 4: Heatwave Detection
doy = np.arange(n_days) % 365
def detect_heatwaves(series, doy, pct=90, min_dur=3):
    threshold = np.zeros(365)
    for d in range(365):
        w = np.arange(d-5, d+6) % 365
        threshold[d] = np.percentile(series[np.isin(doy, w)], pct)
    exceed = series > threshold[doy]
    events = []; start = None
    for d in range(n_days):
        if exceed[d] and start is None: start = d
        elif not exceed[d] and start is not None:
            if d - start >= min_dur: events.append((start, d-1, d-start))
            start = None
    return events, threshold

events, _ = detect_heatwaves(city_temps[:, 0], doy)
print(f"Detected {len(events)} heatwave events")

# Step 5: Bootstrap Confidence Intervals
def bootstrap_trend(series, n=10000):
    X = np.column_stack([np.ones(len(series)), np.arange(len(series))])
    beta_obs = np.linalg.inv(X.T @ X) @ X.T @ series
    residuals = series - X @ beta_obs
    trends = np.zeros(n)
    rng = np.random.default_rng(42)
    for b in range(n):
        y_boot = X @ beta_obs + residuals[rng.integers(0, len(series), len(series))]
        trends[b] = (np.linalg.inv(X.T @ X) @ X.T @ y_boot)[1]
    return beta_obs[1], np.percentile(trends, 2.5), np.percentile(trends, 97.5)

annual_series = city_temps[:, 0].reshape(-1, 365).mean(axis=1)
obs, lo, hi = bootstrap_trend(annual_series)
print(f"Trend: {obs:.3f} [95% CI: {lo:.3f}, {hi:.3f}] °C/year")

# Step 6: Seasonal Decomposition
def seasonal_decompose(series, period=365):
    trend = np.zeros_like(series)
    half = period // 2
    for i in range(half, len(series)-half):
        trend[i] = series[i-half:i+half+1].mean()
    trend[:half] = trend[half]; trend[-half:] = trend[-half-1]
    detrended = series - trend
    seasonal = np.array([detrended[np.arange(d, len(series), period)].mean() for d in range(period)])
    residual = detrended - np.tile(seasonal, len(series)//period+1)[:len(series)]
    return trend, seasonal, residual

trend, seasonal, residual = seasonal_decompose(global_mean)
print(f"Seasonal proportion: {seasonal.var()/(trend.var()+seasonal.var()+residual.var())*100:.1f}%")
```

## Expected Outputs
- Warming trend ~0.02°C/year across all cities
- Heatwave frequency increasing over the 30-year period
- Seasonal cycle explaining ~80% of variance

## Alternative Approaches
1. **Hobday et al. (2016)** marine heatwave definition with percentile thresholds
2. **LOESS smoothing** instead of simple moving average
3. **Extreme value theory** (GEV fitting) for return period estimation
4. **Warming stripes visualization** (Ed Hawkins style)
