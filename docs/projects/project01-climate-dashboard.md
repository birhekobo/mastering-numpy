---
title: "Project 01 — Climate Data Analysis Dashboard"
---

# Project 01: Climate Data Analysis Dashboard

## Overview

Build a climate data analysis dashboard that combines temperature and precipitation datasets, computes statistical summaries, detects trends, and visualizes climate patterns over a multi-year period. This project simulates the workflow of a climate scientist working with gridded climate data.

```{admonition} Real-World Context
:class: note
Climate data analysis is foundational to understanding global warming, extreme weather risks, and long-term environmental planning. Organizations like NASA GISS, NOAA, ECMWF, and IPCC produce and analyze gridded climate datasets daily.
```

## Learning Objectives

- Load and combine multiple NumPy arrays representing different climate variables
- Compute dimension-reducing statistics (means, totals over time/space)
- Implement linear trend detection using NumPy linear algebra
- Create publication-quality visualizations from NumPy arrays
- Build a modular, reusable analysis pipeline

## Dataset Description

We generate synthetic gridded climate data for a `50 × 80` grid (rows = latitude, columns = longitude) over 10 years (120 months).

```{admonition} Synthetic Data Realism
:class: tip
The synthetic data includes realistic features: seasonal cycles, spatial gradients (cooler poles, warmer equator), interannual variability, and a small warming trend (~0.2°C/decade). Precipitation includes wet/dry seasons and orographic effects.
```

```python
import numpy as np

rng = np.random.default_rng(seed=42)

# Grid dimensions
n_lat, n_lon = 50, 80
n_months = 120  # 10 years

# Coordinates
lat = np.linspace(-30, 30, n_lat)  # tropical region
lon = np.linspace(0, 40, n_lon)    # east Africa region

# Elevation (m)
elevation = 500 + 1500 * np.exp(-((lat[:, None] - 0)**2 + (lon[None, :] - 20)**2) / 1000)
elevation += rng.normal(0, 50, (n_lat, n_lon))

# Temperature: seasonal cycle + latitudinal gradient + warming trend + noise
monthly_cycle = 25 - 10 * np.cos(2 * np.pi * np.arange(n_months) / 12)
lat_gradient = -0.5 * np.abs(lat)  # cooler away from equator
trend = 0.02 * np.arange(n_months) / 12  # ~0.2°C/decade warming

temperature = (monthly_cycle[:, None, None] +
               lat_gradient[None, :, None] +
               trend[:, None, None] +
               rng.normal(0, 1.5, (n_months, n_lat, n_lon)))

# Precipitation: seasonal cycle + orographic + noise
precip_baseline = 50 + 80 * (1 + np.sin(2 * np.pi * np.arange(n_months) / 12 - np.pi/2))
orographic = 0.05 * np.maximum(elevation - 500, 0)  # more rain at higher elevation

precipitation = (precip_baseline[:, None, None] +
                 orographic[None, :, :] +
                 rng.gamma(2, 15, (n_months, n_lat, n_lon)))

# Clip non-negative
precipitation = np.maximum(precipitation, 0)

# Save datasets
np.save("../../datasets/climate/temperature.npy", temperature)
np.save("../../datasets/climate/precipitation.npy", precipitation)
np.save("../../datasets/climate/elevation.npy", elevation)
np.save("../../datasets/climate/lat.npy", lat)
np.save("../../datasets/climate/lon.npy", lon)

print(f"Temperature: {temperature.shape}, Precipitation: {precipitation.shape}")
```

## Step-by-Step Implementation Guide

### Step 1: Load and Inspect Data

Load the arrays and verify their shapes, dtypes, and basic statistics. Check for NaN values and handle them.

```python
import numpy as np

temp = np.load("../../datasets/climate/temperature.npy")
precip = np.load("../../datasets/climate/precipitation.npy")
elev = np.load("../../datasets/climate/elevation.npy")
lat = np.load("../../datasets/climate/lat.npy")
lon = np.load("../../datasets/climate/lon.npy")

print(f"temp: {temp.shape}, dtype={temp.dtype}")
print(f"precip: {precip.shape}, dtype={precip.dtype}")
print(f"Range — temp: [{temp.min():.1f}, {temp.max():.1f}] °C")
print(f"Range — precip: [{precip.min():.1f}, {precip.max():.1f}] mm")
```

### Step 2: Compute Global and Spatial Means

Compute time-averaged spatial fields (mean temperature map, total precipitation map) and spatially averaged time series.

```python
# Spatial mean (average over all grid cells per month)
temp_timeseries = temp.mean(axis=(1, 2))
precip_timeseries = precip.mean(axis=(1, 2))

# Time-averaged spatial fields
mean_temp_map = temp.mean(axis=0)
total_precip_map = precip.sum(axis=0)

# Annual means
annual_temp = temp_timeseries.reshape(-1, 12).mean(axis=1)
annual_precip = precip_timeseries.reshape(-1, 12).sum(axis=1)

print("Annual mean temperatures (°C):", np.round(annual_temp, 1))
print("Annual total precipitation (mm):", np.round(annual_precip, 0))
```

### Step 3: Compute Seasonal Climatologies

Group by month and compute the 12-value seasonal cycle.

```python
# Monthly climatology: average of all Januarys, Februarys, etc.
temp_clim = temp.reshape(-1, 12, n_lat, n_lon).mean(axis=0)
precip_clim = precip.reshape(-1, 12, n_lat, n_lon).mean(axis=0)

# Spatially averaged climatology
temp_clim_ts = temp_clim.mean(axis=(1, 2))
precip_clim_ts = precip_clim.mean(axis=(1, 2))

months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
for i, m in enumerate(months):
    print(f"{m}: {temp_clim_ts[i]:.1f}°C, {precip_clim_ts[i]:.1f}mm")
```

### Step 4: Detect Annual Cycle Amplitude

Compute the amplitude of the seasonal cycle at each grid cell.

```python
# Amplitude = (max climatology month - min climatology month) / 2
temp_amplitude = (temp_clim.max(axis=0) - temp_clim.min(axis=0)) / 2
precip_amplitude = (precip_clim.max(axis=0) - precip_clim.min(axis=0)) / 2

print(f"Temperature amplitude: {temp_amplitude.min():.1f} – {temp_amplitude.max():.1f} °C")
print(f"Precipitation amplitude: {precip_amplitude.min():.1f} – {precip_amplitude.max():.1f} mm")
```

### Step 5: Linear Trend Detection

Fit a linear regression to the spatially averaged temperature time series to estimate the warming rate.

```python
# Linear trend using normal equation
X = np.column_stack([np.ones(n_months), np.arange(n_months)])
beta = np.linalg.inv(X.T @ X) @ X.T @ temp_timeseries

slope = beta[1]         # °C per month
slope_annual = slope * 12  # °C per year
intercept = beta[0]

# R²
y_pred = X @ beta
ss_res = np.sum((temp_timeseries - y_pred)**2)
ss_tot = np.sum((temp_timeseries - temp_timeseries.mean())**2)
r2 = 1 - ss_res / ss_tot

print(f"Trend: {slope_annual:.3f} °C/year (R² = {r2:.3f})")
print(f"Total warming over 10 years: {slope * n_months:.2f} °C")
```

### Step 6: Anomaly Computation

Compute monthly anomalies (deviation from climatology) and identify extreme months.

```python
# Anomalies: monthly value minus climatological mean for that month
temp_anomaly = temp - temp_clim[np.arange(n_months) % 12]
precip_anomaly = precip - precip_clim[np.arange(n_months) % 12]

# Spatially averaged anomalies
temp_anom_ts = temp_anomaly.mean(axis=(1, 2))
precip_anom_ts = precip_anomaly.mean(axis=(1, 2))

# Warmest and coldest months
warmest = np.argmax(temp_anom_ts)
coldest = np.argmin(temp_anom_ts)
print(f"Warmest anomaly: month {warmest} ({temp_anom_ts[warmest]:.2f}°C)")
print(f"Coldest anomaly: month {coldest} ({temp_anom_ts[coldest]:.2f}°C)")
```

### Step 7: Correlation Analysis

Compute the spatial correlation between mean temperature and total precipitation.

```python
# Cell-wise correlation over time
def cellwise_correlation(a, b):
    """Compute Pearson correlation between two 3D arrays along axis 0."""
    a_centered = a - a.mean(axis=0, keepdims=True)
    b_centered = b - b.mean(axis=0, keepdims=True)
    cov = (a_centered * b_centered).sum(axis=0) / (a.shape[0] - 1)
    std_a = a.std(axis=0, ddof=1)
    std_b = b.std(axis=0, ddof=1)
    return cov / (std_a * std_b)

temp_precip_corr = cellwise_correlation(temp, precip)
print(f"Correlation range: [{temp_precip_corr.min():.3f}, {temp_precip_corr.max():.3f}]")
```

### Step 8: Create Dashboard Visualizations

Generate at least three key plots using Matplotlib.

```python
import matplotlib.pyplot as plt

# 1. Time series: temperature + precipitation
fig, ax1 = plt.subplots(figsize=(12, 5))
ax1.plot(np.arange(n_months), temp_timeseries, color="red", label="Temperature")
ax1.set_ylabel("Temperature (°C)", color="red")
ax2 = ax1.twinx()
ax2.bar(np.arange(n_months), precip_timeseries, alpha=0.3, color="blue", label="Precipitation")
ax2.set_ylabel("Precipitation (mm)", color="blue")
plt.title("Monthly Temperature and Precipitation (Spatial Average)")
fig.tight_layout()
plt.savefig("../../docs/images/project01_timeseries.png", dpi=150)
plt.show()

# 2. Spatial map of mean temperature
plt.figure(figsize=(10, 6))
plt.pcolormesh(lon, lat, mean_temp_map, cmap="RdBu_r", shading="auto")
plt.colorbar(label="Mean Temperature (°C)")
plt.xlabel("Longitude"); plt.ylabel("Latitude")
plt.title("10-Year Mean Temperature")
plt.savefig("../../docs/images/project01_temp_map.png", dpi=150)
plt.show()

# 3. Elevation vs temperature scatter
plt.figure(figsize=(8, 5))
plt.scatter(elev.ravel(), mean_temp_map.ravel(), s=1, alpha=0.3)
plt.xlabel("Elevation (m)"); plt.ylabel("Mean Temperature (°C)")
plt.title("Temperature vs. Elevation")
plt.savefig("../../docs/images/project01_elev_vs_temp.png", dpi=150)
plt.show()
```

### Step 9: Build a Reusable Analysis Class

Encapsulate the analysis in a class for modularity and reuse.

```python
class ClimateDashboard:
    """A reusable climate data analysis dashboard."""

    def __init__(self, temp, precip, elevation, lat, lon):
        self.temp = temp
        self.precip = precip
        self.elev = elevation
        self.lat = lat
        self.lon = lon
        self.n_months = temp.shape[0]

    def spatial_mean(self, data):
        return data.mean(axis=(1, 2))

    def temporal_mean(self, data):
        return data.mean(axis=0)

    def climatology(self, data):
        return data.reshape(-1, 12, *data.shape[1:]).mean(axis=0)

    def linear_trend(self, series):
        X = np.column_stack([np.ones_like(series), np.arange(len(series))])
        beta = np.linalg.inv(X.T @ X) @ X.T @ series
        return beta

    def anomalies(self, data):
        clim = self.climatology(data)
        return data - clim[np.arange(self.n_months) % 12]

# Usage
dashboard = ClimateDashboard(temp, precip, elevation, lat, lon)
trend = dashboard.linear_trend(dashboard.spatial_mean(temp))
print(f"Warming rate: {trend[1] * 12:.3f} °C/year")
```

### Step 10: Generate Summary Report

Print a formatted text report summarizing all key findings.

```python
def generate_report(dashboard):
    """Print a formatted climate summary report."""
    report = []
    report.append("=" * 60)
    report.append("CLIMATE DATA ANALYSIS SUMMARY REPORT")
    report.append("=" * 60)

    temp_mean = dashboard.temporal_mean(dashboard.temp)
    precip_total = dashboard.temp.shape[0] * dashboard.temporal_mean(dashboard.precip)
    report.append(f"\nPeriod: {dashboard.n_months // 12} years ({dashboard.n_months} months)")
    report.append(f"Grid: {dashboard.temp.shape[1]}×{dashboard.temp.shape[2]} cells")
    report.append(f"Mean Temperature: {temp_mean.mean():.2f} ± {temp_mean.std():.2f} °C")
    report.append(f"Total Precipitation: {precip_total.sum():.0f} mm")

    temp_ts = dashboard.spatial_mean(dashboard.temp)
    trend = dashboard.linear_trend(temp_ts)
    report.append(f"\nTemperature Trend: {trend[1] * 12:.3f} °C/year")

    corr = cellwise_correlation(dashboard.temp, dashboard.precip)
    report.append(f"Temp-Precip Correlation: {corr.mean():.3f} (mean across cells)")

    report.append("\n" + "=" * 60)
    print("\n".join(report))

generate_report(dashboard)
```

## Expected Visualizations

| Visualization | Description |
|---------------|-------------|
| **Time Series Plot** | Dual-axis plot: temperature (red line) and precipitation (blue bars) over 120 months |
| **Mean Temperature Map** | 2D pcolormesh of 10-year average temperature with latitude/longitude axes and colorbar |
| **Total Precipitation Map** | 2D pcolormesh of cumulative precipitation over 10 years |
| **Temperature Amplitude Map** | Map of seasonal cycle amplitude across the region |
| **Elevation vs Temperature** | Scatter plot revealing lapse rate (temperature decrease with elevation) |
| **Correlation Map** | Spatial map of cell-wise temperature-precipitation correlation |
| **Annual Cycle Plot** | Bar or line plot of 12-month climatology for both variables |

## Extension Ideas

1. **EOF Analysis**: Perform Empirical Orthogonal Function analysis on temperature anomalies using SVD to identify dominant spatial patterns of variability.
2. **Mann-Kendall Trend Test**: Implement a non-parametric trend significance test instead of linear regression.
3. **Interactive Dashboard**: Use Panel, Streamlit, or Plotly Dash to create an interactive version.
4. **Multi-Model Ensemble**: Load multiple synthetic datasets representing different climate models and compute ensemble means and spread.
5. **Extreme Value Analysis**: Fit GEV distributions to annual maxima of temperature and precipitation using SciPy.
6. **Climate Classification**: Implement Köppen-Geiger climate classification on the grid based on temperature and precipitation thresholds.

## References

- IPCC AR6 Synthesis Report (2023) — Climate data analysis standards
- Wilks, D.S. (2019) *Statistical Methods in the Atmospheric Sciences*, 4th ed., Elsevier
- North, G.R. et al. (2011) *Analysis of Climate Variability*, Cambridge University Press
- NumPy documentation: https://numpy.org/doc/stable/
- Matplotlib documentation: https://matplotlib.org/stable/
