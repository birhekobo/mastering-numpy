---
title: "Project 06 — NDVI Computation"
---

# Project 06: NDVI Computation

## Overview

Compute and analyze the Normalized Difference Vegetation Index (NDVI) from multi-temporal satellite data to monitor vegetation health, crop phenology, and seasonal changes. Build a complete vegetation monitoring system that processes 36 monthly composites over 3 years.

```{admonition} Real-World Context
:class: note
NDVI is the most widely used vegetation index in remote sensing. FAO uses NDVI for crop yield forecasting, NASA's MODIS NDVI product (MOD13Q1) provides global 16-day composites at 250m, and SERVIR uses it for drought early warning in developing countries.
```

## Learning Objectives

- Compute NDVI from red and NIR bands using vectorized NumPy
- Create multi-temporal NDVI composites and analyze seasonal trajectories
- Detect vegetation anomalies (drought, greening) relative to baseline
- Implement phenological metrics (start/end of season, peak NDVI, integral)
- Compute zonal statistics over agricultural field boundaries

## Dataset Description

Synthetic monthly NDVI data for a 3-year period (36 months) over a 200×300 km agricultural region.

```python
import numpy as np

rng = np.random.default_rng(seed=42)

n_rows, n_cols = 400, 600
n_months = 36  # 3 years

# Coordinate grid
lat = np.linspace(-5, 5, n_rows)
lon = np.linspace(30, 38, n_cols)

# Generate base land cover
# Agriculture (0), Forest (1), Urban (2), Water (3), Bare soil (4)
land_cover = np.zeros((n_rows, n_cols), dtype=int)

# Water bodies (river and lake)
river = np.zeros((n_rows, n_cols), dtype=bool)
river_center = n_cols // 3
for i in range(n_rows):
    j = river_center + int(20 * np.sin(2 * np.pi * i / n_rows))
    river[max(0, i-3):min(n_rows, i+4), max(0, j-5):min(n_cols, j+5)] = True
land_cover[river] = 3

city = np.zeros((n_rows, n_cols), dtype=bool)
city[int(n_rows*0.3):int(n_rows*0.5), int(n_cols*0.6):int(n_cols*0.8)] = True
land_cover[city] = 2

forest = np.zeros((n_rows, n_cols), dtype=bool)
forest[int(n_rows*0.05):int(n_rows*0.3), int(n_cols*0.7):int(n_cols*0.95)] = True
land_cover[forest] = 1

bare = np.zeros((n_rows, n_cols), dtype=bool)
bare[int(n_rows*0.6):int(n_rows*0.8), int(n_cols*0.1):int(n_cols*0.4)] = True
land_cover[bare] = 4

# Agriculture (remaining)
ag_mask = land_cover == 0
# Create rectangular fields
field_size = 30
for i in range(0, n_rows, field_size):
    for j in range(0, n_cols, field_size):
        if land_cover[i:min(i+field_size, n_rows), j:min(j+field_size, n_cols)].max() == 0:
            land_cover[i:min(i+field_size, n_rows), j:min(j+field_size, n_cols)] = \
                (i // field_size + j // field_size) % 3  # 3 crop types

# Generate NDVI time series
ndvi_data = np.zeros((n_months, n_rows, n_cols))

# Monthly index
monthly_idx = np.arange(n_months)

# Phenological parameters per land cover class
params = {
    0: {"base": 0.2, "amp": 0.5, "phase": 0, "noise": 0.05},   # Agriculture
    1: {"base": 0.5, "amp": 0.3, "phase": -1, "noise": 0.03},  # Forest
    2: {"base": 0.15, "amp": 0.05, "phase": 0, "noise": 0.02}, # Urban
    3: {"base": -0.1, "amp": 0.05, "phase": 0, "noise": 0.01}, # Water
    4: {"base": 0.1, "amp": 0.1, "phase": 0, "noise": 0.05},   # Bare soil
}

for cls, p in params.items():
    mask = land_cover == cls
    if not mask.any():
        continue
    
    # Two growing seasons per year (bimodal rainfall)
    season1 = np.sin(2 * np.pi * monthly_idx / 12 + p["phase"] + 0.5)
    season2 = np.sin(2 * np.pi * monthly_idx / 12 + p["phase"] + 0.5) * \
              np.exp(-((monthly_idx % 12 - 10) ** 2) / 8)
    
    # Combine seasons
    phenology = p["base"] + p["amp"] * np.maximum(season1, season2 * 0.6)
    
    # Add spatial variability
    spatial_pattern = rng.normal(1, 0.1, (n_rows, n_cols))
    
    # Add interannual variability
    yearly_noise = 0.1 * np.sin(2 * np.pi * monthly_idx / 36)
    
    n_mask = mask.sum()
    ndvi_data[:, mask] = (
        phenology[:, None] * spatial_pattern[None, mask] +
        yearly_noise[:, None] +
        rng.normal(0, p["noise"], (n_months, n_mask))
    )

# Clip to valid NDVI range [-1, 1]
ndvi_data = np.clip(ndvi_data, -1, 1)

# Create drought event: months 20-24 have reduced NDVI
drought_mask = (monthly_idx >= 20) & (monthly_idx < 25)
ndvi_data[drought_mask] -= 0.2 * np.exp(-((monthly_idx[drought_mask, None] - 22)**2) / 2)[:, None] * \
                           rng.uniform(0.5, 1.0, (1, n_rows, n_cols))
ndvi_data = np.clip(ndvi_data, -1, 1)

np.save("../../datasets/satellite/ndvi_timeseries.npy", ndvi_data)
np.save("../../datasets/satellite/ndvi_landcover.npy", land_cover)

print(f"NDVI time series: {ndvi_data.shape}")
print(f"NDVI range: [{ndvi_data.min():.3f}, {ndvi_data.max():.3f}]")
print(f"Land cover classes: {np.unique(land_cover, return_counts=True)}")
```

## Step-by-Step Implementation Guide

### Step 1: Load and Explore Data

```python
import numpy as np

ndvi = np.load("../../datasets/satellite/ndvi_timeseries.npy")
land_cover = np.load("../../datasets/satellite/ndvi_landcover.npy")

n_months, n_rows, n_cols = ndvi.shape

print(f"NDVI shape: {ndvi.shape}")
print(f"Global mean NDVI: {ndvi.mean():.3f} ± {ndvi.std():.3f}")

# Monthly spatially-averaged NDVI
monthly_avg = ndvi.mean(axis=(1, 2))
print("\nMonthly mean NDVI:")
for m in range(n_months):
    print(f"  Month {m+1}: {monthly_avg[m]:.3f}")
```

### Step 2: Land Cover-Based Zonal Statistics

```python
cover_names = {0: "Agriculture", 1: "Forest", 2: "Urban", 3: "Water", 4: "Bare soil"}
colors = {0: "yellow", 1: "green", 2: "red", 3: "blue", 4: "brown"}

print("\nZonal statistics (mean NDVI by class):")
for cls in sorted(cover_names.keys()):
    mask = land_cover == cls
    if mask.any():
        class_ts = ndvi[:, mask].mean(axis=1)
        print(f"  {cover_names[cls]:15s}: overall mean={class_ts.mean():.3f}, "
              f"seasonal range={class_ts.max() - class_ts.min():.3f}")
```

### Step 3: Compute Phenological Metrics

Extract key phenological parameters from NDVI time series.

```python
def compute_phenology(ndvi_series):
    """
    Compute phenological metrics from an NDVI time series.
    
    Returns dict with: SOS (start of season), POS (peak of season),
    EOS (end of season), LOS (length of season), peak_ndvi, integral.
    """
    n = len(ndvi_series)
    # Smooth with 3-month moving average
    smoothed = np.convolve(ndvi_series, np.ones(3) / 3, mode="same")
    
    # Seasonal amplitude
    seasonal = smoothed.reshape(-1, 12)
    annual_clim = seasonal.mean(axis=0)
    
    # Threshold-based phenology
    amp = annual_clim.max() - annual_clim.min()
    threshold = annual_clim.min() + 0.25 * amp
    
    # SOS: first month where climatology rises above threshold
    above = annual_clim > threshold
    transitions = np.diff(above.astype(int))
    sos = np.where(transitions == 1)[0]
    eos = np.where(transitions == -1)[0]
    
    sos = sos[0] if len(sos) > 0 else 0
    eos = eos[0] if len(eos) > 0 else 11
    
    pos = np.argmax(annual_clim)
    los = (eos - sos) % 12
    
    # Time-integrated NDVI (area under the annual curve)
    integral = np.trapz(annual_clim)
    
    return {
        "SOS": int(sos),
        "POS": int(pos),
        "EOS": int(eos),
        "LOS": int(los),
        "peak_ndvi": float(annual_clim.max()),
        "base_ndvi": float(annual_clim.min()),
        "amplitude": float(amp),
        "integral": float(integral),
    }

# Compute per-pixel phenology
# (Subset for speed — compute on a 50×50 sample)
sample = ndvi[:, :50, :50]
phenology_maps = {k: np.zeros(sample.shape[1:]) for k in
                  ["SOS", "POS", "EOS", "LOS", "peak_ndvi", "base_ndvi", "amplitude", "integral"]}

for i in range(sample.shape[1]):
    for j in range(sample.shape[2]):
        metrics = compute_phenology(sample[:, i, j])
        for k, v in metrics.items():
            phenology_maps[k][i, j] = v

print("\nPhenology metrics (sample region):")
for k, v in phenology_maps.items():
    print(f"  {k}: {v.mean():.2f} ± {v.std():.2f}")
```

### Step 4: NDVI Anomaly Detection

Compute anomalies relative to the 3-year baseline and identify drought-affected areas.

```python
# Monthly climatology (3-year mean for each month)
clim = ndvi.reshape(3, 12, n_rows, n_cols).mean(axis=0)

# Anomalies for each month
anomalies = np.zeros_like(ndvi)
for m in range(n_months):
    anomalies[m] = ndvi[m] - clim[m % 12]

# Spatially averaged anomaly time series
regional_anomaly = anomalies.mean(axis=(1, 2))

# Identify drought months (anomaly < -0.1)
drought_mask_1d = regional_anomaly < -0.1
print("\nDrought months (regional anomaly < -0.1):")
for m in range(n_months):
    if drought_mask_1d[m]:
        print(f"  Month {m+1}: anomaly = {regional_anomaly[m]:.3f}")

# Composite anomaly during drought period
drought_composite = anomalies[drought_mask_1d].mean(axis=0)
print(f"\nDrought composite anomaly: [{drought_composite.min():.3f}, "
      f"{drought_composite.max():.3f}]")
print(f"Area with severe deficit (< -0.15): {(drought_composite < -0.15).mean() * 100:.1f}%")
```

### Step 5: Greenness Rate of Change

Compute the rate of NDVI change between consecutive months to detect rapid greening/browning.

```python
# Monthly difference
ndvi_diff = np.diff(ndvi, axis=0)

# Maximum greening and browning rates
max_greening = ndvi_diff.max(axis=0)
max_browning = ndvi_diff.min(axis=0)

print(f"Max greening rate: {max_greening.mean():.3f} NDVI/month")
print(f"Max browning rate: {max_browning.mean():.3f} NDVI/month")

# Month of maximum greening
month_of_max_green = ndvi_diff.argmax(axis=0)
print(f"Most common month of max greening: {np.argmax(np.bincount(month_of_max_green.ravel()))}")
```

### Step 6: Field-Based Crop Monitoring

Analyze NDVI for individual agricultural fields.

```python
# Create synthetic field boundaries
field_ids = np.zeros((n_rows, n_cols), dtype=int)
field_size = 30
field_count = 0
for i in range(0, n_rows, field_size):
    for j in range(0, n_cols, field_size):
        if land_cover[i:min(i+field_size, n_rows), j:min(j+field_size, n_cols)].max() == 0:
            field_ids[i:min(i+field_size, n_rows), j:min(j+field_size, n_cols)] = field_count
            field_count += 1

print(f"Number of agricultural fields: {field_count}")

# Compute field-level statistics
field_ndvi = np.zeros((n_months, field_count))
for f_id in range(field_count):
    mask = field_ids == f_id
    if mask.any():
        field_ndvi[:, f_id] = ndvi[:, mask].mean(axis=1)

# Identify fields with anomalous NDVI in the drought period (months 20-24)
# Compare with pre-drought (months 12-18) average
pre_drought = field_ndvi[12:18].mean(axis=0)
drought_period = field_ndvi[20:25].mean(axis=0)
anomaly_fields = drought_period - pre_drought

impacted_fields = np.where(anomaly_fields < -0.15)[0]
print(f"Fields severely impacted by drought: {len(impacted_fields)}/{field_count} "
      f"({len(impacted_fields)/field_count*100:.1f}%)")
```

### Step 7: Temporal Smoothing and Gap Filling

Apply Savitzky-Golay filtering to smooth noisy NDVI time series.

```python
from scipy.signal import savgol_filter

# Apply Savitzky-Golay filter to each pixel
# Window length 5, polynomial order 2
ndvi_smoothed = np.zeros_like(ndvi)
for i in range(n_rows):
    for j in range(n_cols):
        ndvi_smoothed[:, i, j] = savgol_filter(ndvi[:, i, j], window_length=5, polyorder=2)

# Compare before/after at a sample pixel
sample_pixel = (150, 200)
print(f"\nSample pixel ({sample_pixel}):")
print("  Month | Original | Smoothed")
for m in [0, 5, 10, 15, 20, 25, 30, 35]:
    print(f"  {m+1:5d} | {ndvi[m, sample_pixel[0], sample_pixel[1]]:.3f}    | "
          f"{ndvi_smoothed[m, sample_pixel[0], sample_pixel[1]]:.3f}")

rmse = np.sqrt(((ndvi - ndvi_smoothed)**2).mean())
print(f"\nSmoothing RMSE: {rmse:.4f}")
```

### Step 8: Trend Analysis per Pixel

Compute the NDVI trend over 3 years to identify greening/browning areas.

```python
# Linear trend at each pixel
X = np.column_stack([np.ones(n_months), np.arange(n_months)])
trend_map = np.zeros((n_rows, n_cols))
pval_map = np.ones((n_rows, n_cols))

for i in range(n_rows):
    for j in range(n_cols):
        y = ndvi_smoothed[:, i, j]
        beta = np.linalg.inv(X.T @ X) @ X.T @ y
        trend_map[i, j] = beta[1]  # slope (NDVI per month)
        
        # Simple significance test
        y_pred = X @ beta
        residuals = y - y_pred
        se = np.sqrt(np.sum(residuals**2) / (n_months - 2) / np.sum((X[:, 1] - X[:, 1].mean())**2))
        t_stat = beta[1] / (se + 1e-10)
        # Two-sided p-value (approximate)
        pval_map[i, j] = 2 * (1 - 0.5 * (1 + np.math.erf(np.abs(t_stat) / np.sqrt(2))))

# Annualized trend (NDVI per year)
trend_annual = trend_map * 12

print(f"\nNDVI trend (per year): {trend_annual.mean():.4f} ± {trend_annual.std():.4f}")
print(f"Greening areas (trend > 0.02): {(trend_annual > 0.02).mean() * 100:.1f}%")
print(f"Browning areas (trend < -0.02): {(trend_annual < -0.02).mean() * 100:.1f}%")
```

### Step 9: Visualization Suite

```python
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

fig, axes = plt.subplots(3, 3, figsize=(16, 14))

# 1. Mean NDVI map
mean_ndvi = ndvi.mean(axis=0)
im = axes[0, 0].imshow(mean_ndvi, cmap="RdYlGn", vmin=0, vmax=0.8)
plt.colorbar(im, ax=axes[0, 0], shrink=0.8, label="Mean NDVI")
axes[0, 0].set_title("3-Year Mean NDVI")

# 2. Land cover map
lc_cmap = ListedColormap(["yellow", "green", "red", "blue", "brown"])
axes[0, 1].imshow(land_cover, cmap=lc_cmap, vmin=0, vmax=4)
axes[0, 1].set_title("Land Cover")

# 3. Monthly NDVI time series (regional)
axes[0, 2].plot(np.arange(n_months), monthly_avg, "o-", color="green")
axes[0, 2].axhline(monthly_avg.mean(), color="gray", ls="--", label="Mean")
axes[0, 2].set_title("Regional Mean NDVI")
axes[0, 2].set_xlabel("Month"); axes[0, 2].set_ylabel("NDVI")
axes[0, 2].legend(); axes[0, 2].grid(True, alpha=0.3)

# 4. Start of Season map
im = axes[1, 0].imshow(phenology_maps["SOS"], cmap="Greens", vmin=0, vmax=11)
plt.colorbar(im, ax=axes[1, 0], shrink=0.8, label="Month")
axes[1, 0].set_title("Start of Season")

# 5. NDVI anomaly (drought composite)
im = axes[1, 1].imshow(drought_composite, cmap="RdBu_r", vmin=-0.3, vmax=0.3)
plt.colorbar(im, ax=axes[1, 1], shrink=0.8, label="ΔNDVI")
axes[1, 1].set_title("Drought Composite Anomaly")

# 6. Peak NDVI
im = axes[1, 2].imshow(phenology_maps["peak_ndvi"], cmap="RdYlGn", vmin=0, vmax=0.9)
plt.colorbar(im, ax=axes[1, 2], shrink=0.8, label="Peak NDVI")
axes[1, 2].set_title("Peak NDVI")

# 7. Trend map
vmax = np.abs(trend_annual).max()
im = axes[2, 0].imshow(trend_annual, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
plt.colorbar(im, ax=axes[2, 0], shrink=0.8, label="ΔNDVI/year")
axes[2, 0].set_title("NDVI Trend (per year)")

# 8. Field-level NDVI (selected fields)
selected = np.random.choice(field_count, size=min(5, field_count), replace=False)
for f_id in selected:
    axes[2, 1].plot(field_ndvi[:, f_id], label=f"Field {f_id}")
axes[2, 1].set_title("Selected Field NDVI Time Series")
axes[2, 1].legend(fontsize=7); axes[2, 1].grid(True, alpha=0.3)

# 9. Monthly climatology
clim_avg = clim.mean(axis=(1, 2))
axes[2, 2].bar(np.arange(12), clim_avg, color="green", alpha=0.7)
axes[2, 2].set_title("Monthly NDVI Climatology")
axes[2, 2].set_xlabel("Month"); axes[2, 2].set_ylabel("NDVI")

plt.tight_layout()
plt.savefig("../../docs/images/project06_ndvi_dashboard.png", dpi=150)
plt.show()
```

### Step 10: Export Summary Report

```python
def generate_vegetation_report():
    """Generate a formatted vegetation health report."""
    lines = ["=" * 60,
             "VEGETATION HEALTH MONITORING REPORT",
             "=" * 60,
             f"Period: 3 years ({n_months} months)",
             f"Domain: {n_rows}×{n_cols} grid cells",
             ""]
    
    lines.append("1. OVERALL STATISTICS")
    lines.append(f"   Mean NDVI: {mean_ndvi.mean():.3f} ± {mean_ndvi.std():.3f}")
    lines.append(f"   NDVI range: [{ndvi.min():.3f}, {ndvi.max():.3f}]")
    
    lines.append("\n2. PHENOLOGY (REGIONAL AVERAGE)")
    for k, v in compute_phenology(monthly_avg).items():
        lines.append(f"   {k}: {v:.2f}")
    
    lines.append("\n3. TREND ANALYSIS")
    lines.append(f"   Trend: {trend_annual.mean():.4f} NDVI/year")
    lines.append(f"   Greening area: {(trend_annual > 0.02).mean()*100:.1f}%")
    lines.append(f"   Browning area: {(trend_annual < -0.02).mean()*100:.1f}%")
    
    lines.append("\n4. DROUGHT IMPACT")
    lines.append(f"   Drought months detected: {drought_mask_1d.sum()}")
    lines.append(f"   Fields impacted: {len(impacted_fields)}/{field_count}")
    
    lines.append("\n5. LAND COVER BREAKDOWN")
    for cls in sorted(cover_names.keys()):
        mask = land_cover == cls
        if mask.any():
            lines.append(f"   {cover_names[cls]:15s}: {mask.mean()*100:.1f}% "
                        f"(NDVI={ndvi[:, mask].mean():.3f})")
    
    lines.append("=" * 60)
    print("\n".join(lines))

generate_vegetation_report()
```

## Expected Visualizations

| Visualization | Description |
|---------------|-------------|
| **Mean NDVI Map** | 3-year average vegetation greenness with RdYlGn colormap |
| **Land Cover Map** | Categorical map of 5 land cover types |
| **Regional NDVI Time Series** | Monthly averaged NDVI with drought period highlighted |
| **Start of Season Map** | Pixel-wise SOS month showing spatial variability |
| **Drought Composite** | Mean anomaly during drought showing impacted areas in red |
| **Peak NDVI Map** | Maximum annual NDVI across the region |
| **NDVI Trend Map** | Greening (green) and browning (brown) trends per year |
| **Field Time Series** | Individual field NDVI trajectories showing crop cycles |
| **Monthly Climatology** | Bar chart of the average annual NDVI cycle |

## Extension Ideas

1. **Harmonic Analysis**: Fit a Fourier series to the NDVI time series to extract seasonality parameters.
2. **Crop Yield Estimation**: Correlate peak NDVI or integral with synthetic yield data to build a regression model.
3. **Vegetation Condition Index**: Compute VCI = (NDVI − NDVI_min) / (NDVI_max − NDVI_min) as a drought indicator.
4. **Phenology Metrics**: Compute SOS, EOS, LOS using piecewise logistic function fitting (more robust than threshold).
5. **Fusion with Climate Data**: Correlate NDVI anomalies with precipitation and temperature to understand drivers.
6. **Sub-Pixel Analysis**: Use linear spectral unmixing (e.g., V-I-S model for urban areas) with least squares.

## References

- Tucker, C.J. (1979) "Red and photographic infrared linear combinations for monitoring vegetation." *Remote Sensing of Environment* 8(2):127–150
- Reed, B.C. et al. (1994) "Measuring phenological variability from satellite imagery." *Journal of Vegetation Science* 5(5):703–714
- Justice, C.O. et al. (1985) "Analysis of the phenology of global vegetation using meteorological satellite data." *International Journal of Remote Sensing* 6(8):1271–1318
- Holben, B.N. (1986) "Characteristics of maximum-value composite images from temporal AVHRR data." *International Journal of Remote Sensing* 7(11):1417–1434
