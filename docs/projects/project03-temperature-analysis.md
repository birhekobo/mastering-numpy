---
title: "Project 03 — Temperature Analysis"
---

# Project 03: Temperature Analysis

## Overview

Analyze global temperature data to detect long-term warming trends, characterize heatwaves, and quantify seasonal variability. This project mirrors the analysis performed by climate research organizations like NASA GISS, NOAA NCEI, and the UK Met Office for their annual global temperature reports.

```{admonition} Real-World Context
:class: note
The NASA GISS Surface Temperature Analysis (GISTEMP) and NOAA's GlobalTemp datasets are the authoritative records for monitoring global warming. They combine surface air temperature from ~20,000 stations worldwide using NumPy-like operations under the hood.
```

## Learning Objectives

- Compute running means and other smoothing filters for time series
- Implement heatwave detection algorithms using percentile-based thresholds
- Analyze seasonal and diurnal temperature ranges
- Detect long-term trends with uncertainty quantification (bootstrapping)
- Create complex multi-panel visualization arrays

## Dataset Description

Synthetic daily temperature data for 10 selected global cities over 30 years, plus gridded data for a continental region.

```python
import numpy as np

rng = np.random.default_rng(seed=42)

# City locations (lat, lon) and climate type
cities = {
    "Lagos":      (6.5,   3.4),
    "Nairobi":    (-1.3,  36.8),
    "Cairo":      (30.0,  31.2),
    "Cape Town":  (-33.9, 18.4),
    "London":     (51.5,  -0.1),
    "Beijing":    (39.9,  116.4),
    "Sydney":     (-33.9, 151.2),
    "Mexico City":(19.4,  -99.1),
    "Mumbai":     (19.1,  72.9),
    "Tokyo":      (35.7,  139.7),
}

n_days = 30 * 365 + 7  # 30 years
city_names = list(cities.keys())
n_cities = len(city_names)
day_of_year = np.arange(n_days) % 365

# Generate daily temperatures for each city
city_temps = np.zeros((n_days, n_cities))

for idx, (name, (lat, lon)) in enumerate(cities.items()):
    # Base temperature from latitude
    base_temp = 30 - 0.8 * np.abs(lat)
    # Seasonal amplitude (larger away from equator)
    amplitude = 5 + 15 * (1 - np.exp(-np.abs(lat) / 20))
    # Phase shift
    phase = np.where(lat > 0, -np.pi / 2, np.pi / 2)  # opposite hemispheres
    # Daily temperature with seasonal cycle
    daily = base_temp + amplitude * np.sin(2 * np.pi * day_of_year / 365 + phase)
    # Add noise
    daily += rng.normal(0, 3, n_days)
    # Add warming trend (~0.2°C/decade)
    daily += 0.02 * np.arange(n_days) / 365
    city_temps[:, idx] = daily

np.save("../../datasets/climate/city_temps.npy", city_temps)
np.save("../../datasets/climate/city_names.npy", np.array(city_names, dtype=object))

# Gridded regional data (Central Europe)
n_lat, n_lon = 30, 40
lat = np.linspace(35, 55, n_lat)
lon = np.linspace(-10, 30, n_lon)
regional_temp = np.zeros((n_days, n_lat, n_lon))

for i in range(n_lat):
    for j in range(n_lon):
        base = 15 - 0.7 * np.abs(lat[i] - 45) + 0.3 * (lon[j] - 10)  # continental effect
        amp = 10 + 5 * (1 - np.exp(-np.abs(lat[i] - 45) / 15))
        daily = base + amp * np.sin(2 * np.pi * day_of_year / 365 - np.pi / 2)
        daily += rng.normal(0, 2, n_days)
        daily += 0.025 * np.arange(n_days) / 365
        regional_temp[:, i, j] = daily

np.save("../../datasets/climate/regional_temp.npy", regional_temp)
np.save("../../datasets/climate/region_lat.npy", lat)
np.save("../../datasets/climate/region_lon.npy", lon)

print(f"City temps: {city_temps.shape}, Regional grid: {regional_temp.shape}")
```

## Step-by-Step Implementation Guide

### Step 1: Load and Explore Data

```python
import numpy as np

city_temps = np.load("../../datasets/climate/city_temps.npy")
city_names = np.load("../../datasets/climate/city_names.npy", allow_pickle=True)
regional_temp = np.load("../../datasets/climate/regional_temp.npy")
region_lat = np.load("../../datasets/climate/region_lat.npy")
region_lon = np.load("../../datasets/climate/region_lon.npy")

n_days, n_cities = city_temps.shape

# Basic statistics for each city
for i, name in enumerate(city_names):
    data = city_temps[:, i]
    print(f"{name:15s} Mean={data.mean():5.1f}°C  Range=[{data.min():.1f}, {data.max():.1f}]°C  "
          f"Std={data.std():.1f}°C")
```

### Step 2: Moving Averages and Smoothing

Apply running means to visualize long-term trends while removing seasonal and daily noise.

```python
def moving_average(data, window, mode="valid"):
    """Compute moving average using convolution."""
    weights = np.ones(window) / window
    return np.convolve(data, weights, mode=mode)

# 30-day and 365-day moving averages for a selected city
city_idx = 0  # Lagos
daily = city_temps[:, city_idx]
ma_30 = moving_average(daily, 30)
ma_365 = moving_average(daily, 365)

# Compare original and smoothed
print(f"Original: {len(daily)} days")
print(f"30-day MA: {len(ma_30)} values")
print(f"365-day MA: {len(ma_365)} values")
```

### Step 3: Global Mean Temperature Time Series

Compute the average across all cities and analyze the trend.

```python
# Simple mean across cities
global_mean = city_temps.mean(axis=1)

# Annual means
annual_mean = global_mean.reshape(-1, 365).mean(axis=1)
years = np.arange(1, 31)

# Linear trend
X = np.column_stack([np.ones(30), years])
beta = np.linalg.inv(X.T @ X) @ X.T @ annual_mean
trend_per_year = beta[1]
total_warming = trend_per_year * 30

print(f"Global temperature trend: {trend_per_year:.3f}°C/year")
print(f"Total warming over 30 years: {total_warming:.2f}°C")

# R²
y_pred = X @ beta
ss_res = np.sum((annual_mean - y_pred)**2)
ss_tot = np.sum((annual_mean - annual_mean.mean())**2)
print(f"R² = {1 - ss_res / ss_tot:.4f}")
```

### Step 4: Heatwave Detection

Implement a robust heatwave detection algorithm following the Hobday et al. (2016) definition.

```python
def detect_heatwaves(temp_series, doy, threshold_pct=90, min_duration=3):
    """
    Detect marine/terrestrial heatwaves using the Hobday et al. definition.
    
    A heatwave is defined as >= min_duration consecutive days where the 
    daily temperature exceeds the threshold_pct percentile of the climatology.
    """
    n_days = len(temp_series)
    
    # Compute daily climatology (30-year average for each day)
    doy_indices = np.arange(365)
    clim = np.array([np.mean(temp_series[doy == d]) for d in doy_indices])
    # 11-day window centered on each day for more robust climatology
    clim_smooth = np.zeros(365)
    for d in range(365):
        window = np.arange(d - 5, d + 6) % 365
        clim_smooth[d] = np.mean(clim[window])
    
    # Threshold = 90th percentile of all values within 11-day window across all years
    threshold = np.zeros(365)
    for d in range(365):
        window = np.arange(d - 5, d + 6) % 365
        vals = temp_series[np.isin(doy, window)]
        threshold[d] = np.percentile(vals, threshold_pct)
    
    # Identify exceedances
    exceed = temp_series > threshold[doy]
    
    # Find consecutive runs
    events = []
    start = None
    for d in range(n_days):
        if exceed[d] and start is None:
            start = d
        elif not exceed[d] and start is not None:
            duration = d - start
            if duration >= min_duration:
                events.append((start, d - 1, duration))
            start = None
    # Handle heatwave at end of series
    if start is not None and (n_days - start) >= min_duration:
        events.append((start, n_days - 1, n_days - start))
    
    return events, threshold

doy = np.arange(n_days) % 365
events, threshold = detect_heatwaves(daily, doy)
print(f"Detected {len(events)} heatwave events in {city_names[city_idx]}")
if events:
    # Statistics
    durations = [e[2] for e in events]
    print(f"Duration range: {min(durations)}–{max(durations)} days")
    print(f"First event: day {events[0][0]}, Last event: day {events[-1][1]}")
```

### Step 5: Bootstrap Confidence Intervals for Trend

Estimate the uncertainty of the warming trend using bootstrapping.

```python
def bootstrap_trend(series, n_resamples=10000, ci=95):
    """Estimate trend confidence interval using bootstrap resampling."""
    n = len(series)
    X = np.column_stack([np.ones(n), np.arange(n)])
    
    # Observed trend
    beta_obs = np.linalg.inv(X.T @ X) @ X.T @ series
    trend_obs = beta_obs[1]
    
    # Bootstrap resampling of residuals
    residuals = series - X @ beta_obs
    trends_boot = np.zeros(n_resamples)
    
    for b in range(n_resamples):
        # Resample residuals with replacement
        resampled_residuals = residuals[rng.integers(0, n, n)]
        y_boot = X @ beta_obs + resampled_residuals
        beta_boot = np.linalg.inv(X.T @ X) @ X.T @ y_boot
        trends_boot[b] = beta_boot[1]
    
    # Percentile CI
    alpha = (100 - ci) / 2
    lower = np.percentile(trends_boot, alpha)
    upper = np.percentile(trends_boot, 100 - alpha)
    
    return trend_obs, lower, upper, trends_boot

# Annual means
annual_series = daily.reshape(-1, 365).mean(axis=1)
trend_obs, ci_low, ci_high, _ = bootstrap_trend(annual_series)
print(f"Trend: {trend_obs:.3f} [95% CI: {ci_low:.3f}, {ci_high:.3f}] °C/year")
print(f"Statistically significant at 95%: {ci_low > 0 or ci_high < 0}")
```

### Step 6: Extreme Value Analysis

Analyze annual maximum temperatures and fit a GEV distribution.

```python
# Annual maximum and minimum temperatures
annual_max = daily.reshape(-1, 365).max(axis=1)
annual_min = daily.reshape(-1, 365).min(axis=1)
annual_range = annual_max - annual_min

print(f"Annual max range: {annual_max.min():.1f}–{annual_max.max():.1f}°C")
print(f"Annual min range: {annual_min.min():.1f}–{annual_min.max():.1f}°C")
print(f"Annual temp range trend: {annual_range.mean():.1f} ± {annual_range.std():.1f}°C")

# Trend in extreme values
trend_max, *_ = bootstrap_trend(annual_max)
trend_min, *_ = bootstrap_trend(annual_min)
trend_range, *_ = bootstrap_trend(annual_range)
print(f"Trend in annual max: {trend_max:.3f}°C/year")
print(f"Trend in annual min: {trend_min:.3f}°C/year")
print(f"Trend in annual range: {trend_range:.3f}°C/year")
```

### Step 7: Diurnal Temperature Range Analysis

If hourly data were available, analyze the difference between daytime and nighttime temperatures. Here we use daily max - daily min as a proxy.

```python
# Compute 30-year trend in diurnal temperature range for each city
dtr_trends = np.zeros(n_cities)
for i in range(n_cities):
    city_daily = city_temps[:, i]
    # Approximate DTR using 7-day rolling max and min
    dtr = np.zeros(n_days)
    for d in range(3, n_days - 3):
        dtr[d] = city_daily[d - 3:d + 4].max() - city_daily[d - 3:d + 4].min()
    dtr_annual = dtr.reshape(-1, 365).mean(axis=1)
    beta = np.polyfit(np.arange(30), dtr_annual, 1)
    dtr_trends[i] = beta[0]
    print(f"{city_names[i]:15s} DTR trend: {beta[0]:.4f}°C/year")

# Cities with significant DTR change
print(f"\nCities with increasing DTR: {np.sum(dtr_trends > 0)}/{n_cities}")
print(f"Cities with decreasing DTR: {np.sum(dtr_trends < 0)}/{n_cities}")
```

### Step 8: Regional Temperature Mapping

Analyze the gridded regional data to show spatial patterns of warming.

```python
# Temperature trend at each grid cell
n_years = 30
X_grid = np.column_stack([np.ones(n_years), np.arange(n_years)])

# Annual means per cell
annual_regional = regional_temp.reshape(-1, 365, *regional_temp.shape[1:]).mean(axis=1)

trend_grid = np.zeros(regional_temp.shape[1:])
for i in range(regional_temp.shape[1]):
    for j in range(regional_temp.shape[2]):
        series = annual_regional[:, i, j]
        beta = np.linalg.inv(X_grid.T @ X_grid) @ X_grid.T @ series
        trend_grid[i, j] = beta[1]

print(f"Regional trend: {trend_grid.mean():.3f} ± {trend_grid.std():.3f} °C/year")
print(f"Min trend: {trend_grid.min():.3f}, Max trend: {trend_grid.max():.3f}")
```

### Step 9: Multi-Panel Visualization Dashboard

```python
import matplotlib.pyplot as plt

fig = plt.figure(figsize=(16, 12))

# 1. Global mean time series
ax1 = plt.subplot(3, 3, 1)
ax1.plot(np.arange(n_days), global_mean, "lightgray", lw=0.5, label="Daily")
ax1.plot(np.arange(len(ma_365)) + 182, ma_365, "red", lw=2, label="365-day MA")
ax1.set_title("Global Mean Temperature"); ax1.legend()
ax1.set_ylabel("°C")

# 2. Annual mean with trend
ax2 = plt.subplot(3, 3, 2)
ax2.plot(years, annual_mean, "o-", color="darkred")
ax2.plot(years, X @ beta, "--", color="blue", label=f"Trend: {trend_per_year:.3f}°C/yr")
ax2.set_title("Annual Mean Temperature"); ax2.legend()
ax2.set_xlabel("Year"); ax2.set_ylabel("°C")

# 3. Heatwave map (count per decade)
ax3 = plt.subplot(3, 3, 3)
hw_per_decade = [0, 0, 0]
for start, end, dur in events:
    decade = start // (365 * 10)
    if decade < 3:
        hw_per_decade[decade] += 1
ax3.bar(["Decade 1", "Decade 2", "Decade 3"], hw_per_decade, color="orange")
ax3.set_title("Heatwaves per Decade")

# 4-6. Selected city comparisons
for idx, (ax_pos, city_i) in enumerate(zip([4, 5, 6], [0, 3, 6])):
    ax = plt.subplot(3, 3, ax_pos)
    data = city_temps[:, city_i]
    ma = moving_average(data, 365)
    ax.plot(np.arange(len(ma)), ma, label=city_names[city_i])
    ax.set_title(f"{city_names[city_i]} (365-day MA)")
    ax.legend()

# 7. Trend map
ax7 = plt.subplot(3, 3, 7)
im = ax7.pcolormesh(region_lon, region_lat, trend_grid * 10,
                     cmap="RdBu_r", shading="auto")
plt.colorbar(im, ax=ax7, label="°C/decade")
ax7.set_title("Regional Warming Trend")
ax7.set_xlabel("Longitude"); ax7.set_ylabel("Latitude")

# 8. Bootstrap distribution
ax8 = plt.subplot(3, 3, 8)
_, _, _, boot_trends = bootstrap_trend(annual_series)
ax8.hist(boot_trends, bins=50, color="steelblue", edgecolor="white", alpha=0.7)
ax8.axvline(trend_obs, color="red", ls="--", label="Observed")
ax8.axvline(ci_low, color="green", ls=":", label="95% CI")
ax8.axvline(ci_high, color="green", ls=":")
ax8.set_title("Bootstrap Trend Distribution")
ax8.set_xlabel("Trend (°C/year)"); ax8.legend()

# 9. DTR comparison
ax9 = plt.subplot(3, 3, 9)
colors = ["red" if t > 0 else "blue" for t in dtr_trends]
ax9.barh(city_names, dtr_trends * 10, color=colors)
ax9.set_title("DTR Trend (°C/decade)")
ax9.axvline(0, color="black", lw=0.5)

plt.tight_layout()
plt.savefig("../../docs/images/project03_temperature_dashboard.png", dpi=150)
plt.show()
```

### Step 10: Seasonal Decomposition

Decompose the temperature signal into trend, seasonal, and residual components.

```python
def seasonal_decompose(series, period=365):
    """Simple additive seasonal decomposition."""
    n = len(series)
    # Trend: 365-day centered moving average
    trend = np.zeros(n)
    half = period // 2
    for i in range(half, n - half):
        trend[i] = series[i - half:i + half + 1].mean()
    # Handle edges
    trend[:half] = trend[half]
    trend[n - half:] = trend[n - half - 1]
    
    # Detrended
    detrended = series - trend
    
    # Seasonal: average of detrended values for each day of year
    seasonal = np.zeros(period)
    for d in range(period):
        indices = np.arange(d, n, period)
        seasonal[d] = detrended[indices].mean()
    
    # Residual
    residual = detrended - np.tile(seasonal, len(series) // period + 1)[:n]
    
    return trend, seasonal, residual

trend_comp, seasonal_comp, residual_comp = seasonal_decompose(global_mean)

print(f"Trend std: {trend_comp.std():.2f}°C")
print(f"Seasonal std: {seasonal_comp.std():.2f}°C")
print(f"Residual std: {residual_comp.std():.2f}°C")
print(f"Seasonal proportion: {seasonal_comp.var() / (trend_comp.var() + seasonal_comp.var() + residual_comp.var()) * 100:.1f}%")
```

## Expected Visualizations

| Visualization | Description |
|---------------|-------------|
| **Global Mean Time Series** | Daily values with overlaid 365-day moving average showing the warming trend |
| **Annual Mean with Trend Line** | Scatter plot with regression line and 95% CI band |
| **Heatwave Frequency** | Bar chart of heatwave counts per decade |
| **Individual City Trends** | 365-day moving averages for selected cities on a single plot |
| **Regional Warming Map** | Gridded map of °C/decade trend across Central Europe |
| **Bootstrap Distribution** | Histogram of resampled trends with observed value and CI |
| **DTR Trends** | Horizontal bar chart of Diurnal Temperature Range trends per city |
| **Seasonal Decomposition** | Three-panel plot: trend, seasonal cycle, residuals |

## Extension Ideas

1. **Urban Heat Island Effect**: Compare temperature trends between urban and rural stations in the same region.
2. **Attribution Studies**: Correlate temperature anomalies with climate indices (ENSO, NAO, AMO) using cross-correlation.
3. **Probability of Extreme Heat**: Fit a GEV distribution to annual maxima and compute return periods (50-year, 100-year events).
4. **Warming Stripes**: Create the "Ed Hawkins" warming stripes visualization using Matplotlib.
5. **CMIP6 Comparison**: Download actual CMIP6 model output and compare model-simulated trends with observations.

## References

- IPCC (2021) "Climate Change 2021: The Physical Science Basis." Cambridge University Press
- Hansen, J. et al. (2010) "Global surface temperature change." *Reviews of Geophysics* 48(4)
- Hobday, A.J. et al. (2016) "A hierarchical approach to defining marine heatwaves." *Progress in Oceanography* 141:227–238
- Hawkins, E. (2018) "Visualising the climate: the warming stripes." *Weather* 73(10): 328–329
