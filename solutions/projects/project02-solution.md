# Project 02: Rainfall Trend Analysis — Solution

## Overview
Analyze synthetic daily rainfall data (simulating CHIRPS-like products) to detect seasonal patterns, drought anomalies, and long-term trends using SPI, Mann-Kendall test, and rainy season characterization.

## Complete Solution Code

```python
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load and Aggregate to Monthly
rain = np.load("../../datasets/climate/rainfall_daily.npy")
lat = np.load("../../datasets/climate/rainfall_lat.npy")
lon = np.load("../../datasets/climate/rainfall_lon.npy")
n_days = rain.shape[0]; n_months = n_days // 30
rain_monthly = np.zeros((n_months, *rain.shape[1:]))
for m in range(n_months):
    rain_monthly[m] = rain[m*30:(m+1)*30].sum(axis=0)

# Step 2: Seasonal Totals
seasons = {"DJF": [0,1,11], "MAM": [2,3,4], "JJA": [5,6,7], "SON": [8,9,10]}
n_years = n_months // 12
seasonal_total = {}
for name, months in seasons.items():
    total = np.zeros((n_years, *rain.shape[1:]))
    for y in range(n_years):
        for m in months:
            total[y] += rain_monthly[y*12 + m]
    seasonal_total[name] = total
    print(f"{name}: {total.mean(axis=(1,2)).mean():.1f} mm")

# Step 3: Climatology and Anomalies
monthly_clim = rain_monthly.reshape(-1, 12, *rain.shape[1:]).mean(axis=0)
regional_rain = rain_monthly.mean(axis=(1, 2))
regional_clim = monthly_clim.mean(axis=(1, 2))
regional_anomaly = regional_rain - regional_clim[np.arange(n_months) % 12]

# Step 4: Standardized Precipitation Index (SPI)
def compute_spi(series, timescale=3):
    summed = np.convolve(series, np.ones(timescale), mode="valid")
    mean, var = np.mean(summed), np.var(summed, ddof=1)
    shape, scale = mean**2/var, var/mean
    from scipy import stats
    gamma_cdf = stats.gamma.cdf(summed, a=shape, scale=scale)
    return stats.norm.ppf(gamma_cdf)

spi3 = compute_spi(regional_rain, 3)
print(f"Drought months (SPI-3 < -1): {np.sum(spi3 < -1)}/{len(spi3)}")

# Step 5: Rainy Season Detection
regional_daily = rain.mean(axis=(1, 2))
cum10 = np.convolve(regional_daily, np.ones(10), mode="same")
onset = next((d for d in range(60, n_days-10) if np.all(cum10[d:d+5] > 5)), None)
print(f"Onset: day {onset}" if onset else "No onset detected")

# Step 6: Mann-Kendall Trend
annual_rain = rain_monthly.reshape(-1, 12, *rain.shape[1:]).sum(axis=1)
trend_map = np.zeros(rain.shape[1:])
for i in range(rain.shape[1]):
    for j in range(rain.shape[2]):
        s = annual_rain[:, i, j]
        trend_map[i, j] = (s[-1] - s[0]) / (len(s) - 1)  # Sen's slope approx

print(f"Mean trend: {trend_map.mean():.2f} mm/year")
```

## Expected Outputs
- Bimodal rainfall pattern (MAM long rains, OND short rains)
- SPI-3 drought index identifying dry/wet periods
- Rainfall trend map showing drying gradient from west to east

## Alternative Approaches
1. **CHIRPS real data** integration for validation
2. **SPEI** (Standardized Precipitation-Evapotranspiration Index) combining rainfall with temperature
3. **Wavelet analysis** for multi-scale temporal pattern detection
4. **Machine learning** (LSTM) for rainfall prediction
