# Project 01: Climate Data Analysis Dashboard — Solution

## Overview
This solution implements a complete climate data analysis pipeline: loading synthetic gridded temperature and precipitation data, computing statistics, detecting trends, and generating visualizations.

## Complete Solution Code

```python
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load Data
temp = np.load("../../datasets/climate/temperature.npy")
precip = np.load("../../datasets/climate/precipitation.npy")
elev = np.load("../../datasets/climate/elevation.npy")
lat = np.load("../../datasets/climate/lat.npy")
lon = np.load("../../datasets/climate/lon.npy")

n_months = temp.shape[0]
print(f"temp: {temp.shape}, precip: {precip.shape}")

# Step 2: Spatial Means
temp_ts = temp.mean(axis=(1, 2))
precip_ts = precip.mean(axis=(1, 2))
mean_temp_map = temp.mean(axis=0)
total_precip_map = precip.sum(axis=0)

# Step 3: Seasonal Climatologies
temp_clim = temp.reshape(-1, 12, *temp.shape[1:]).mean(axis=0)
precip_clim = precip.reshape(-1, 12, *precip.shape[1:]).mean(axis=0)
temp_clim_ts = temp_clim.mean(axis=(1, 2))
precip_clim_ts = precip_clim.mean(axis=(1, 2))

# Step 4: Annual Cycle Amplitude
temp_amplitude = (temp_clim.max(axis=0) - temp_clim.min(axis=0)) / 2
precip_amplitude = (precip_clim.max(axis=0) - precip_clim.min(axis=0)) / 2

# Step 5: Linear Trend Detection
X = np.column_stack([np.ones(n_months), np.arange(n_months)])
beta = np.linalg.inv(X.T @ X) @ X.T @ temp_ts
slope_annual = beta[1] * 12
y_pred = X @ beta
ss_res = np.sum((temp_ts - y_pred)**2)
ss_tot = np.sum((temp_ts - temp_ts.mean())**2)
r2 = 1 - ss_res / ss_tot
print(f"Trend: {slope_annual:.3f} °C/year (R² = {r2:.3f})")

# Step 6: Anomalies
temp_anomaly = temp - temp_clim[np.arange(n_months) % 12]
temp_anom_ts = temp_anomaly.mean(axis=(1, 2))
print(f"Warmest anomaly: month {temp_anom_ts.argmax()} ({temp_anom_ts.max():.2f}°C)")

# Step 7: Correlation Analysis
def cellwise_correlation(a, b):
    a_centered = a - a.mean(axis=0, keepdims=True)
    b_centered = b - b.mean(axis=0, keepdims=True)
    cov = (a_centered * b_centered).sum(axis=0) / (a.shape[0] - 1)
    return cov / (a.std(axis=0, ddof=1) * b.std(axis=0, ddof=1))

corr = cellwise_correlation(temp, precip)
print(f"Correlation range: [{corr.min():.3f}, {corr.max():.3f}]")

# Step 8: Visualizations
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
im1 = ax1.pcolormesh(lon, lat, mean_temp_map, cmap="RdBu_r", shading="auto")
plt.colorbar(im1, ax=ax1, label="°C"); ax1.set_title("Mean Temperature")
im2 = ax2.pcolormesh(lon, lat, total_precip_map, cmap="Blues", shading="auto")
plt.colorbar(im2, ax=ax2, label="mm"); ax2.set_title("Total Precipitation")
ax3.scatter(elev.ravel(), mean_temp_map.ravel(), s=1, alpha=0.3)
ax3.set_xlabel("Elevation (m)"); ax3.set_ylabel("Mean Temp (°C)")
plt.tight_layout(); plt.savefig("../../docs/images/project01_climate.png", dpi=150)

# Step 9: Reusable Class
class ClimateDashboard:
    def __init__(self, temp, precip, elev, lat, lon):
        self.temp = temp; self.precip = precip
        self.elev = elev; self.lat = lat; self.lon = lon
        self.n_months = temp.shape[0]
    def spatial_mean(self, d): return d.mean(axis=(1, 2))
    def temporal_mean(self, d): return d.mean(axis=0)
    def climatology(self, d): return d.reshape(-1, 12, *d.shape[1:]).mean(axis=0)
    def linear_trend(self, s):
        X = np.column_stack([np.ones_like(s), np.arange(len(s))])
        return np.linalg.inv(X.T @ X) @ X.T @ s
    def anomalies(self, d):
        clim = self.climatology(d)
        return d - clim[np.arange(self.n_months) % 12]

dashboard = ClimateDashboard(temp, precip, elev, lat, lon)
trend = dashboard.linear_trend(dashboard.spatial_mean(temp))
print(f"Warming rate: {trend[1] * 12:.3f} °C/year")
```

## Expected Outputs
- Warming trend ~0.02°C/year (consistent with synthetic data design)
- Correlation map showing temperature-precipitation relationships
- Mean temperature map with latitudinal gradient

## Alternative Approaches
1. **Mann-Kendall test** instead of linear regression for non-parametric trend detection
2. **Xarray** for labeled array operations instead of raw NumPy
3. **EOF analysis** using SVD for dominant spatial pattern identification
4. **Streamlit dashboard** for interactive exploration
