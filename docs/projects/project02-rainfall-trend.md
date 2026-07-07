---
title: "Project 02 — Rainfall Trend Analysis"
---

# Project 02: Rainfall Trend Analysis

## Overview

Analyze high-resolution gridded rainfall data (simulating CHIRPS-like satellite-gauge blended products) to detect seasonal patterns, long-term trends, and drought anomalies. This project is directly applicable to agricultural planning, water resource management, and food security early warning systems.

```{admonition} Real-World Context
:class: note
CHIRPS (Climate Hazards Group InfraRed Precipitation with Station data) is a quasi-global rainfall dataset at 0.05° resolution, used by USAID FEWS NET and the World Bank for drought monitoring since 1981.
```

## Learning Objectives

- Compute seasonal and annual rainfall totals from monthly time series
- Implement and interpret the Standardized Precipitation Index (SPI) for drought monitoring
- Detect rainfall trends using non-parametric methods (Mann-Kendall)
- Characterize the onset, cessation, and length of rainy seasons
- Visualize rainfall climatologies, anomalies, and trends

## Dataset Description

Synthetic daily rainfall data for a `40 × 60` grid (typical of a ~200×300 km region in East Africa) over 30 years.

```python
import numpy as np

rng = np.random.default_rng(seed=42)

n_lat, n_lon = 40, 60
n_days = 30 * 365 + 7  # 30 years including leap years
lat = np.linspace(-5, 5, n_lat)   # equatorial region
lon = np.linspace(35, 42, n_lon)  # East Africa

# Create annual cycle of rainfall probability (two rainy seasons)
day_of_year = np.arange(n_days) % 365

# Long rains (MAM) peak at day 105, short rains (OND) peak at day 305
long_rains = 0.6 * np.exp(-((day_of_year - 105) ** 2) / (2 * 30 ** 2))
short_rains = 0.4 * np.exp(-((day_of_year - 305) ** 2) / (2 * 35 ** 2))
rain_prob = long_rains + short_rains + 0.02  # baseline

# Spatial pattern: rainfall gradient from west (wetter) to east (drier)
spatial_pattern = np.linspace(1.5, 0.5, n_lon)[None, :] * np.ones((n_lat, 1))

# Generate daily rainfall
rainfall = np.zeros((n_days, n_lat, n_lon))
for d in range(n_days):
    prob = rain_prob[d] * spatial_pattern
    # Rain occurrence (Bernoulli)
    rainy = rng.uniform(0, 1, (n_lat, n_lon)) < np.clip(prob, 0, 1)
    # Rain amount (exponential distribution)
    amount = rng.exponential(scale=5 + 20 * prob, size=(n_lat, n_lon))
    rainfall[d] = rainy * amount

# Add a drying trend (-0.5% per decade)
trend_factor = np.linspace(1, 0.985, n_days)
rainfall = rainfall * trend_factor[:, None, None]

np.save("../../datasets/climate/rainfall_daily.npy", rainfall)
np.save("../../datasets/climate/rainfall_lat.npy", lat)
np.save("../../datasets/climate/rainfall_lon.npy", lon)

print(f"Rainfall shape: {rainfall.shape}, Total: {rainfall.sum() / 1e6:.1f}M m³")
```

## Step-by-Step Implementation Guide

### Step 1: Load and Aggregate to Monthly

Convert daily data to monthly totals for easier analysis.

```python
import numpy as np

rain = np.load("../../datasets/climate/rainfall_daily.npy")
lat = np.load("../../datasets/climate/rainfall_lat.npy")
lon = np.load("../../datasets/climate/rainfall_lon.npy")

n_days = rain.shape[0]

# Create month index (simplified: 360-day year with 30-day months)
n_months = n_days // 30
rain_monthly = np.zeros((n_months, *rain.shape[1:]))
for m in range(n_months):
    rain_monthly[m] = rain[m * 30:(m + 1) * 30].sum(axis=0)

print(f"Monthly rainfall: {rain_monthly.shape}")
```

### Step 2: Compute Seasonal Totals

Define seasons and compute totals per season per year.

```python
# Define seasons (for East Africa: MAM=long rains, OND=short rains)
seasons = {
    "DJF": [0, 1, 11],    # Dec, Jan, Feb
    "MAM": [2, 3, 4],     # Mar, Apr, May
    "JJA": [5, 6, 7],     # Jun, Jul, Aug
    "SON": [8, 9, 10],    # Sep, Oct, Nov
}

n_years = n_months // 12
seasonal_total = {}
for name, months in seasons.items():
    seasonal_total[name] = np.zeros((n_years, *rain.shape[1:]))
    for y in range(n_years):
        for m in months:
            idx = y * 12 + m
            if idx < n_months:
                seasonal_total[name][y] += rain_monthly[idx]

for name, data in seasonal_total.items():
    spatial_mean = data.mean(axis=(1, 2))
    print(f"{name}: {spatial_mean.mean():.1f} ± {spatial_mean.std():.1f} mm")
```

### Step 3: Compute Climatology and Anomalies

Calculate monthly climatology and anomalies relative to it.

```python
# Monthly climatology (30-year means for each month)
monthly_clim = rain_monthly.reshape(-1, 12, *rain.shape[1:]).mean(axis=0)

# Anomalies as percentage of normal
anomaly_pct = np.zeros_like(rain_monthly)
for m in range(n_months):
    clim = monthly_clim[m % 12]
    # Avoid division by zero
    anomaly_pct[m] = np.where(clim > 0, (rain_monthly[m] - clim) / clim * 100, 0)

# Spatially averaged time series
regional_rain = rain_monthly.mean(axis=(1, 2))
regional_clim = monthly_clim.mean(axis=(1, 2))
regional_anomaly = regional_rain - regional_clim[np.arange(n_months) % 12]

print(f"Max positive anomaly: {anomaly_pct.max():.1f}%")
print(f"Max negative anomaly: {anomaly_pct.min():.1f}%")
```

### Step 4: Standardized Precipitation Index (SPI)

Implement SPI at 3-month and 12-month timescales for drought monitoring.

```python
def compute_spi(precip_series, timescale=3):
    """
    Compute Standardized Precipitation Index at a given timescale.
    
    SPI values:
    > 2.0   : Extremely wet
    1.5–2.0 : Severely wet
    1.0–1.5 : Moderately wet
    -1.0–1.0: Near normal
    -1.5–-1.0: Moderately dry
    -2.0–-1.5: Severely dry
    < -2.0  : Extremely dry
    """
    # Moving sum
    weights = np.ones(timescale) / timescale
    summed = np.convolve(precip_series, np.ones(timescale), mode="valid")
    
    # Fit gamma distribution parameters using method of moments
    mean = np.mean(summed)
    var = np.var(summed, ddof=1)
    shape = mean**2 / var
    scale = var / mean
    
    # Transform to standard normal
    from scipy import stats
    gamma_cdf = stats.gamma.cdf(summed, a=shape, scale=scale)
    spi = stats.norm.ppf(gamma_cdf)
    
    return spi

regional_spi_3 = compute_spi(regional_rain, timescale=3)
regional_spi_12 = compute_spi(regional_rain, timescale=12)

# Count drought months (SPI < -1.0)
drought_count_3 = np.sum(regional_spi_3 < -1.0)
drought_count_12 = np.sum(regional_spi_12 < -1.0)
print(f"Drought months (SPI-3 < -1): {drought_count_3}/{len(regional_spi_3)}")
print(f"Drought months (SPI-12 < -1): {drought_count_12}/{len(regional_spi_12)}")
```

### Step 5: Rainy Season Characteristics

Detect onset, cessation, and length of the rainy season.

```python
def detect_rainy_season(daily_rain, onset_thresh=5, cessation_thresh=3):
    """
    Detect onset and cessation of rainy season.
    
    Onset: first day after March 1 with 5 consecutive days > 5mm cumulative over 10 days
    Cessation: first day after onset with 10 consecutive days < 3mm
    """
    n_days = len(daily_rain)
    # 10-day running total
    cum10 = np.convolve(daily_rain, np.ones(10), mode="same")
    
    # Onest: after day 60 (March 1), find first 5 consecutive days where cum10 > 5mm
    onset = None
    for d in range(60, n_days - 10):
        if np.all(cum10[d:d + 5] > onset_thresh):
            onset = d
            break
    
    # Cessation: after onset, find first 10 consecutive days where cum10 < 3mm
    cessation = None
    if onset:
        for d in range(onset + 20, n_days - 10):
            if np.all(cum10[d:d + 10] < cessation_thresh):
                cessation = d
                break
    
    return onset, cessation

# Test on spatially averaged daily data
regional_daily = rain.mean(axis=(1, 2))
onset, cessation = detect_rainy_season(regional_daily)
if onset:
    print(f"Rainy season onset: day {onset} (approx month {onset // 30 + 1})")
    print(f"Rainy season cessation: day {cessation} (approx month {cessation // 30 + 1})")
    print(f"Season length: {cessation - onset} days")
```

### Step 6: Trend Detection (Mann-Kendall Test)

Implement a non-parametric trend test for annual rainfall totals.

```python
def mann_kendall_trend(series):
    """
    Compute Mann-Kendall test statistic S and its variance.
    Positive S = increasing trend, Negative S = decreasing trend.
    """
    n = len(series)
    S = 0
    for k in range(n - 1):
        for j in range(k + 1, n):
            S += np.sign(series[j] - series[k])
    
    # Variance of S (accounting for ties)
    n_unique = len(np.unique(series))
    if n == n_unique:
        var_S = n * (n - 1) * (2 * n + 5) / 18
    else:
        # Adjustment for ties
        ties = np.array([np.sum(series == v) for v in np.unique(series) if np.sum(series == v) > 1])
        var_S = (n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18
    
    # Z statistic
    if S > 0:
        Z = (S - 1) / np.sqrt(var_S)
    elif S < 0:
        Z = (S + 1) / np.sqrt(var_S)
    else:
        Z = 0
    
    # Two-sided p-value
    p_value = 2 * (1 - 0.5 * (1 + np.math.erf(np.abs(Z) / np.sqrt(2))))
    
    # Sen's slope estimator
    slopes = []
    for k in range(n - 1):
        for j in range(k + 1, n):
            slopes.append((series[j] - series[k]) / (j - k))
    sen_slope = np.median(slopes)
    
    return S, Z, p_value, sen_slope

# Annual totals per grid cell
annual_rain = rain_monthly.reshape(-1, 12, *rain.shape[1:]).sum(axis=1)

# Test at each grid cell
trend_map = np.zeros(rain.shape[1:])
p_map = np.ones(rain.shape[1:])
for i in range(rain.shape[1]):
    for j in range(rain.shape[2]):
        S, Z, p, slope = mann_kendall_trend(annual_rain[:, i, j])
        trend_map[i, j] = slope
        p_map[i, j] = p

# Significant trends (p < 0.05)
significant = p_map < 0.05
print(f"Cells with significant trend: {significant.sum()} / {significant.size}")
print(f"Mean trend: {trend_map.mean():.2f} mm/year")
```

### Step 7: Spatial-Temporal Visualization

Create visualizations showing rainfall patterns, trends, and variability.

```python
import matplotlib.pyplot as plt

# 1. Annual rainfall time series
annual_regional = annual_rain.mean(axis=(1, 2))
years = np.arange(1, 31)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Annual totals
axes[0, 0].plot(years, annual_regional, "o-", color="steelblue")
axes[0, 0].axhline(annual_regional.mean(), color="gray", ls="--", label="Mean")
axes[0, 0].set_xlabel("Year"); axes[0, 0].set_ylabel("Annual Rainfall (mm)")
axes[0, 0].set_title("Regional Annual Rainfall"); axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# SPI-3 time series
axes[0, 1].plot(np.arange(len(regional_spi_3)), regional_spi_3, color="darkgreen")
axes[0, 1].axhline(-1, color="orange", ls="--", label="Moderate drought")
axes[0, 1].axhline(-2, color="red", ls="--", label="Extreme drought")
axes[0, 1].set_xlabel("Month"); axes[0, 1].set_ylabel("SPI-3")
axes[0, 1].set_title("Standardized Precipitation Index (3-month)")
axes[0, 1].legend(); axes[0, 1].grid(True, alpha=0.3)

# Mean annual rainfall map
mean_annual = annual_rain.mean(axis=0)
im = axes[1, 0].pcolormesh(lon, lat, mean_annual, cmap="YlGnBu", shading="auto")
axes[1, 0].set_xlabel("Longitude"); axes[1, 0].set_ylabel("Latitude")
axes[1, 0].set_title("Mean Annual Rainfall (mm)")
plt.colorbar(im, ax=axes[1, 0])

# Trend map
im2 = axes[1, 1].pcolormesh(lon, lat, trend_map, cmap="RdBu_r", shading="auto",
                             vmin=-np.abs(trend_map).max(), vmax=np.abs(trend_map).max())
axes[1, 1].set_xlabel("Longitude"); axes[1, 1].set_ylabel("Latitude")
axes[1, 1].set_title("Rainfall Trend (mm/year)")
plt.colorbar(im2, ax=axes[1, 1])

plt.tight_layout()
plt.savefig("../../docs/images/project02_rainfall_analysis.png", dpi=150)
plt.show()
```

### Step 8: Percentile-Based Drought Classification

Classify each month's rainfall relative to its historical distribution.

```python
# Percentile thresholds
percentiles = np.array([10, 20, 30, 70, 80, 90])
thresholds = np.percentile(rain_monthly, percentiles, axis=0)

# Classify each month
classification = np.zeros(n_months, dtype=int)
regional_monthly = rain_monthly.mean(axis=(1, 2))
regional_thresholds = np.percentile(regional_monthly, percentiles)

for m in range(n_months):
    val = regional_monthly[m]
    if val <= regional_thresholds[0]:
        classification[m] = 4  # Extreme drought
    elif val <= regional_thresholds[1]:
        classification[m] = 3  # Severe drought
    elif val <= regional_thresholds[2]:
        classification[m] = 2  # Moderate drought
    elif val >= regional_thresholds[5]:
        classification[m] = 1  # Extreme wet
    elif val >= regional_thresholds[4]:
        classification[m] = 0  # Severe wet
    else:
        classification[m] = -1  # Normal

labels = {-1: "Normal", 0: "Severe Wet", 1: "Extreme Wet",
          2: "Moderate Drought", 3: "Severe Drought", 4: "Extreme Drought"}
unique, counts = np.unique(classification, return_counts=True)
for u, c in zip(unique, counts):
    if u != -1:
        print(f"{labels[u]}: {c} months ({c/n_months*100:.1f}%)")
```

## Expected Visualizations

| Visualization | Description |
|---------------|-------------|
| **Annual Rainfall Time Series** | Line plot with mean line showing interannual variability and trend |
| **SPI-3 and SPI-12 Time Series** | Drought index plots with drought threshold lines |
| **Rainfall Climatology** | Monthly bar chart showing the bimodal rainfall pattern |
| **Mean Annual Rainfall Map** | Spatial distribution of average rainfall |
| **Trend Map** | Grid-cell-wise Sen's slope with hatching for significant cells |
| **Onset/Cessation Map** | Maps of average rainy season onset and cessation dates |
| **Percentile Classification** | Stacked bar chart of drought/wet classifications per year |

## Extension Ideas

1. **CHIRPS Data Integration**: Download real CHIRPS data for the Horn of Africa and compare patterns.
2. **MJO Analysis**: Filter rainfall data to identify Madden-Julian Oscillation influences on rainfall.
3. **Rainfall Intensity Analysis**: Compute trends in heavy rainfall days (>95th percentile).
4. **Agricultural Drought Index**: Combine rainfall with evapotranspiration estimates (e.g., from temperature) to compute the Standardized Precipitation-Evapotranspiration Index (SPEI).
5. **Machine Learning Prediction**: Use past rainfall patterns to predict next-season rainfall using linear regression or LSTM.

## References

- Funk, C. et al. (2015) "The Climate Hazards Infrared Precipitation with Stations — a new environmental record for monitoring extremes." *Scientific Data* 2:150066
- McKee, T.B. et al. (1993) "The relationship of drought frequency and duration to time scales." *AMS 8th Conference on Applied Climatology*
- Mann, H.B. (1945) "Nonparametric tests against trend." *Econometrica* 13:245–259
- Kendall, M.G. (1975) *Rank Correlation Methods*, Griffin, London
