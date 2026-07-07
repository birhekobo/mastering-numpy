---
title: "Project 09 — Environmental Monitoring System"
---

# Project 09: Environmental Monitoring System

## Overview

Create an integrated environmental monitoring system that fuses multi-source data — spectral indices (NDVI, NDWI), Land Surface Temperature (LST), and trend information — into a composite Environmental Health Index (EHI). Detect degradation hotspots, quantify the Urban Heat Island (UHI) effect, monitor vegetation water stress, and generate automated summary reports.

```{admonition} Real-World Context
:class: note
Environmental monitoring increasingly relies on data fusion from multiple satellite sensors. The European Union's Copernicus Programme routinely combines Sentinel-2 (optical), Sentinel-3 (thermal), and Sentinel-1 (radar) data for environmental assessments. Composite indices like the Remote Sensing Ecological Index (RSEI) and the Environmental Performance Index (EPI) are used by national environmental agencies for policy-making and Sustainable Development Goal (SDG) indicator reporting.
```

## Learning Objectives

- Integrate multi-variable environmental data (NDVI, NDWI, LST, trends)
- Construct a normalised composite Environmental Health Index (EHI)
- Detect and map environmental degradation hotspots using trend analysis
- Compute Urban Heat Island intensity from LST and urban mask data
- Monitor vegetation water stress through NDWI anomalies
- Perform temporal change detection using early-vs-late period differencing
- Generate a formatted environmental health summary report

## Dataset Description

Synthetic 48-month (4-year) environmental monitoring data over a 100×100 km region. Contains NDVI, NDWI, LST time series plus a land cover mask.

```python
import numpy as np

rng = np.random.default_rng(seed=42)

n_time = 48   # 4 years of monthly data
n_rows, n_cols = 100, 100

# Generate land cover mask: 0 = Natural, 1 = Urban, 2 = Water, 3 = Agriculture
land_cover = rng.choice([0, 1, 2, 3], (n_rows, n_cols),
                        p=[0.35, 0.25, 0.10, 0.30])

# Spatial trend pattern (north-south gradient)
trend_map = rng.uniform(-0.02, 0.02, (n_rows, n_cols))

ndvi = np.zeros((n_time, n_rows, n_cols))
ndwi = np.zeros_like(ndvi)
lst = np.zeros_like(ndvi)
precip = np.zeros_like(ndvi)

for t in range(n_time):
    seasonal_ndvi = 0.3 * np.sin(2 * np.pi * t / 12)
    seasonal_ndwi = 0.2 * np.sin(2 * np.pi * (t - 3) / 12)
    seasonal_lst = 5 * np.sin(2 * np.pi * (t + 6) / 12)

    trend = trend_map * t

    ndvi[t] = np.clip(0.5 + seasonal_ndvi + trend + rng.normal(0, 0.05, (n_rows, n_cols)), 0, 1)
    ndwi[t] = np.clip(0.3 + seasonal_ndwi + rng.normal(0, 0.03, (n_rows, n_cols)), -0.5, 0.5)
    lst[t] = (25 + seasonal_lst - 10 * ndvi[t] + rng.normal(0, 1, (n_rows, n_cols)))
    precip[t] = (80 + 40 * np.sin(2 * np.pi * (t + 2) / 12)
                 + rng.normal(0, 15, (n_rows, n_cols)))

# Add urban heat island effect (urban pixels ~2°C warmer)
urban_mask = land_cover == 1
for t in range(n_time):
    lst[t, urban_mask] += 2.0 + rng.normal(0, 0.3, urban_mask.sum())

np.save("../../datasets/environmental/ndvi_ts.npy", ndvi)
np.save("../../datasets/environmental/ndwi_ts.npy", ndwi)
np.save("../../datasets/environmental/lst_ts.npy", lst)
np.save("../../datasets/environmental/precip_ts.npy", precip)
np.save("../../datasets/environmental/land_cover.npy", land_cover)

print(f"NDVI: {ndvi.shape}, range [{ndvi.min():.3f}, {ndvi.max():.3f}]")
print(f"NDWI: {ndwi.shape}, range [{ndwi.min():.3f}, {ndwi.max():.3f}]")
print(f"LST:  {lst.shape},  range [{lst.min():.1f}, {lst.max():.1f}]°C")
print(f"Land cover distribution: {np.bincount(land_cover.ravel())}")
```

## Step-by-Step Implementation Guide

### Step 1: Load and Validate Multi-Source Data

```python
import numpy as np

ndvi = np.load("../../datasets/environmental/ndvi_ts.npy")
ndwi = np.load("../../datasets/environmental/ndwi_ts.npy")
lst = np.load("../../datasets/environmental/lst_ts.npy")
precip = np.load("../../datasets/environmental/precip_ts.npy")
land_cover = np.load("../../datasets/environmental/land_cover.npy")

n_time, n_rows, n_cols = ndvi.shape
lc_names = ["Natural", "Urban", "Water", "Agriculture"]

print(f"Time steps: {n_time} months ({n_time // 12} years)")
print(f"Spatial extent: {n_rows}x{n_cols} cells")

# Summary statistics per land cover type
for lc_id, name in enumerate(lc_names):
    mask = land_cover == lc_id
    if mask.any():
        print(f"{name:12s}: NDVI={ndvi[:, mask].mean():.3f}, "
              f"NDWI={ndwi[:, mask].mean():.3f}, LST={lst[:, mask].mean():.1f}°C")
```

### Step 2: Compute Environmental Health Index (EHI)

Normalise each variable to [0, 1] and combine into a single composite index.

```python
def normalise(array):
    """Min-max normalise to [0, 1] along time axis."""
    arr_min = array.min(axis=0)
    arr_max = array.max(axis=0)
    return np.where(arr_max > arr_min, (array - arr_min) / (arr_max - arr_min + 1e-10), 0)

# Latest time step
ndvi_latest = ndvi[-1]
ndwi_latest = ndwi[-1]
lst_latest = lst[-1]

# Normalise (higher = healthier)
ndvi_norm = normalise(ndvi)[-1]
ndwi_norm = normalise(ndwi)[-1]
lst_inv_norm = 1 - normalise(lst)[-1]  # Invert LST (lower = healthier)
precip_norm = normalise(precip)[-1]

# Composite EHI: weighted combination
ehi = (0.35 * ndvi_norm + 0.25 * ndwi_norm + 0.25 * lst_inv_norm + 0.15 * precip_norm)
ehi = np.clip(ehi, 0, 1)

print(f"\nEnvironmental Health Index:")
print(f"  Mean EHI: {ehi.mean():.3f} ± {ehi.std():.3f}")
print(f"  EHI range: [{ehi.min():.3f}, {ehi.max():.3f}]")

# EHI per land cover
for lc_id, name in enumerate(lc_names):
    mask = land_cover == lc_id
    if mask.any():
        print(f"  {name:12s}: EHI={ehi[mask].mean():.3f}")
```

### Step 3: Degradation Hotspot Detection via Trend Analysis

Fit per-pixel linear trends to NDVI and identify areas with significant degradation.

```python
def pixel_trends(data):
    """Compute per-pixel linear trend (slope) over time."""
    n_t = data.shape[0]
    X = np.column_stack([np.ones(n_t), np.arange(n_t)])
    invXX = np.linalg.inv(X.T @ X)
    h, w = data.shape[1:]
    trends = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            y = data[:, i, j]
            beta = invXX @ X.T @ y
            trends[i, j] = beta[1]
    return trends

def significant_degradation(trends, threshold=-0.003):
    """Identify pixels with significant negative trend."""
    return trends < threshold

ndvi_trends = pixel_trends(ndvi)
degraded = significant_degradation(ndvi_trends, threshold=-0.003)
improving = ndvi_trends > 0.003

print(f"\nDegradation Analysis:")
print(f"  Degraded pixels:  {degraded.sum()} ({degraded.mean() * 100:.1f}%)")
print(f"  Stable pixels:    {((~degraded) & (~improving)).sum()} "
      f"({((~degraded) & (~improving)).mean() * 100:.1f}%)")
print(f"  Improving pixels: {improving.sum()} ({improving.mean() * 100:.1f}%)")

# Degradation per land cover
for lc_id, name in enumerate(lc_names):
    mask = land_cover == lc_id
    if mask.any():
        pct = (degraded & mask).sum() / mask.sum() * 100
        print(f"  {name:12s}: {pct:.1f}% degraded")
```

### Step 4: Urban Heat Island (UHI) Intensity

Quantify UHI as the LST difference between urban and surrounding natural areas.

```python
# Mean LST for urban and natural pixels
urban_lst = lst[:, urban_mask].mean(axis=1)
natural_mask = land_cover == 0
natural_lst = lst[:, natural_mask].mean(axis=1)

# UHI intensity time series
uhi_intensity = urban_lst - natural_lst

print(f"\nUrban Heat Island Analysis:")
print(f"  Mean UHI intensity: {uhi_intensity.mean():.2f}°C")
print(f"  Max UHI intensity:  {uhi_intensity.max():.2f}°C")
print(f"  Min UHI intensity:  {uhi_intensity.min():.2f}°C")

# Seasonal UHI
months_axis = np.arange(n_time) % 12
for season_name, season_months in [("Winter", [0, 1, 11]), ("Spring", [2, 3, 4]),
                                    ("Summer", [5, 6, 7]), ("Autumn", [8, 9, 10])]:
    mask = np.isin(months_axis, season_months)
    print(f"  {season_name:8s} UHI: {uhi_intensity[mask].mean():.2f}°C")

# UHI trend
uhi_trend = np.polyfit(np.arange(n_time), uhi_intensity, 1)[0]
print(f"  UHI trend: {uhi_trend:.3f}°C/month ({uhi_trend * 12:.3f}°C/year)")
```

### Step 5: Vegetation Water Stress Monitoring

Detect drought stress episodes using NDWI anomalies.

```python
# Monthly NDWI climatology (4-year mean for each month)
clim_ndwi = ndwi.reshape(4, 12, n_rows, n_cols).mean(axis=0)

# Anomalies for each month
ndwi_anomalies = np.zeros_like(ndwi)
for m in range(n_time):
    ndwi_anomalies[m] = ndwi[m] - clim_ndwi[m % 12]

# Stress threshold: NDWI anomaly < -0.1
stress_mask = ndwi_anomalies < -0.1

# Stress frequency per pixel (how many months under stress)
stress_freq = stress_mask.sum(axis=0)

print(f"\nVegetation Water Stress Analysis:")
print(f"  Mean stress months per pixel: {stress_freq.mean():.1f} / {n_time}")
print(f"  Chronically stressed (>25% months): "
      f"{(stress_freq > n_time * 0.25).mean() * 100:.1f}%")

# Major drought events (regional average anomaly < -0.08)
regional_ndwi_anom = ndwi_anomalies.mean(axis=(1, 2))
drought_months = np.where(regional_ndwi_anom < -0.08)[0]
print(f"  Drought months (regional NDWI anomaly < -0.08): {len(drought_months)}")
for dm in drought_months:
    print(f"    Month {dm + 1}: anomaly = {regional_ndwi_anom[dm]:.3f}")

# Stress per land cover
for lc_id, name in enumerate(lc_names):
    mask = land_cover == lc_id
    if mask.any():
        stress_pct = stress_mask[:, mask].any(axis=0).mean() * 100
        print(f"  {name:12s}: {stress_pct:.1f}% experienced stress")
```

### Step 6: Change Detection (Early vs Late Period)

Compare environmental conditions between the first and last 12-month periods.

```python
# Early period: first 12 months, Late period: last 12 months
early = ndvi[:12].mean(axis=0)
late = ndvi[-12:].mean(axis=0)
ndvi_change = late - early

early_lst = lst[:12].mean(axis=0)
late_lst = lst[-12:].mean(axis=0)
lst_change = late_lst - early_lst

# Classification of change
change_classes = np.zeros((n_rows, n_cols), dtype=np.int32)
change_classes[(ndvi_change > 0.05) & (lst_change < -0.5)] = 0  # Improvement
change_classes[(ndvi_change < -0.05) & (lst_change > 0.5)] = 1  # Degradation
change_classes[(np.abs(ndvi_change) <= 0.05)] = 2                # Stable

change_names = ["Improvement", "Degradation", "Stable"]
print(f"\nChange Detection (Year 1 vs Year 4):")
for c_id, c_name in enumerate(change_names):
    pct = (change_classes == c_id).mean() * 100
    print(f"  {c_name:12s}: {pct:.1f}%")

# Net NDVI change
print(f"  Mean NDVI change: {ndvi_change.mean():.4f}")
print(f"  Mean LST change:  {lst_change.mean():.2f}°C")
```

### Step 7: Spatial Aggregation and Zonal Statistics

Compute environmental indicators per land cover zone and administrative-like grid cells.

```python
# Zonal statistics per land cover
print(f"\nZonal Statistics (mean values):")
print(f"{'Land Cover':15s} {'EHI':>8s} {'NDVI':>8s} {'NDWI':>8s} {'LST':>8s} {'Stress%':>8s}")
print("-" * 55)

for lc_id, name in enumerate(lc_names):
    mask = land_cover == lc_id
    if mask.any():
        stress_pct = stress_freq[mask].mean() / n_time * 100
        print(f"{name:15s} {ehi[mask].mean():>8.3f} {ndvi[-1][mask].mean():>8.3f} "
              f"{ndwi[-1][mask].mean():>8.3f} {lst[-1][mask].mean():>8.1f} "
              f"{stress_pct:>7.1f}")

# Grid-based aggregation (10x10 blocks)
block_size = 10
n_blocks_r = n_rows // block_size
n_blocks_c = n_cols // block_size

block_ehi = ehi[:n_blocks_r * block_size, :n_blocks_c * block_size] \
    .reshape(n_blocks_r, block_size, n_blocks_c, block_size).mean(axis=(1, 3))

print(f"\nGrid-cell EHI ({block_size}x{block_size} blocks):")
print(f"  Best block: {block_ehi.max():.3f}")
print(f"  Worst block: {block_ehi.min():.3f}")
print(f"  Blocks below 0.4 (critical): {(block_ehi < 0.4).sum()}")
```

### Step 8: Environmental Hotspot Mapping

Combine degradation, stress, and UHI into a composite risk map.

```python
# Normalise risk factors
degraded_norm = degraded.astype(float)
stress_norm = stress_freq / stress_freq.max()
uhi_risk = np.zeros((n_rows, n_cols))
uhi_risk[urban_mask] = (lst[-1, urban_mask] - lst[-1, natural_mask].mean()) / \
                        (lst[-1, urban_mask].max() - lst[-1, natural_mask].mean() + 1e-10)

# Combined risk score
risk_score = 0.4 * degraded_norm + 0.3 * stress_norm + 0.3 * uhi_risk
risk_score = np.clip(risk_score, 0, 1)

# Risk categories
risk_categories = np.zeros((n_rows, n_cols), dtype=np.int32)
risk_categories[risk_score < 0.3] = 0   # Low
risk_categories[(risk_score >= 0.3) & (risk_score < 0.6)] = 1  # Moderate
risk_categories[risk_score >= 0.6] = 2   # High

risk_names = ["Low", "Moderate", "High"]
print(f"\nEnvironmental Risk Classification:")
for r_id, r_name in enumerate(risk_names):
    pct = (risk_categories == r_id).mean() * 100
    print(f"  {r_name:10s} risk: {pct:.1f}%")

# High-risk areas per land cover
for lc_id, name in enumerate(lc_names):
    mask = land_cover == lc_id
    if mask.any():
        pct = ((risk_categories == 2) & mask).sum() / mask.sum() * 100
        print(f"  High risk in {name}: {pct:.1f}%")
```

### Step 9: Temporal Trajectory Analysis

Cluster pixel-wise temporal trajectories to identify distinct environmental response patterns.

```python
# Subsample to reduce computation
stride = 4
ndvi_sample = ndvi[:, ::stride, ::stride]
n_samples = ndvi_sample.shape[1] * ndvi_sample.shape[2]
ts_matrix = ndvi_sample.reshape(n_time, -1).T  # (samples, time)

# Simple K-means on temporal trajectories
def kmeans_trajectories(data, k=4, n_iter=20, seed=42):
    rng = np.random.default_rng(seed)
    n_samples, n_features = data.shape
    centroids = data[rng.choice(n_samples, k, replace=False)]
    for _ in range(n_iter):
        dists = np.array([np.sum((data - c) ** 2, axis=1) for c in centroids])
        labels = np.argmin(dists, axis=0)
        for i in range(k):
            mask = labels == i
            if mask.any():
                centroids[i] = data[mask].mean(axis=0)
    return labels, centroids

traj_labels, traj_centroids = kmeans_trajectories(ts_matrix, k=4, n_iter=20)

# Map trajectories back to spatial grid
traj_map = np.full((n_rows, n_cols), -1, dtype=np.int32)
traj_map[::stride, ::stride] = traj_labels.reshape(ndvi_sample.shape[1], ndvi_sample.shape[2])

print(f"\nTemporal Trajectory Clusters:")
for i in range(4):
    mask = traj_map == i
    if mask.any():
        print(f"  Cluster {i}: {mask.sum()} pixels, mean NDVI trend = "
              f"{ndvi_trends[mask].mean():.4f}/month")
```

### Step 10: Export Environmental Monitoring Report

```python
def export_environmental_report():
    lines = ["=" * 60,
             "ENVIRONMENTAL MONITORING REPORT",
             "=" * 60,
             f"Period: 4 years ({n_time} monthly composites)",
             f"Spatial domain: {n_rows}x{n_cols} grid cells",
             f"Variables: NDVI, NDWI, LST, Precipitation",
             ""]

    lines.append("1. ENVIRONMENTAL HEALTH INDEX")
    lines.append(f"   Mean EHI: {ehi.mean():.3f} ± {ehi.std():.3f}")
    lines.append(f"   Area with good health (EHI > 0.6): {(ehi > 0.6).mean() * 100:.1f}%")
    lines.append(f"   Area with poor health (EHI < 0.3): {(ehi < 0.3).mean() * 100:.1f}%")

    lines.append(f"\n2. DEGRADATION HOTSPOTS")
    lines.append(f"   Degraded area: {degraded.mean() * 100:.1f}%")
    lines.append(f"   Improving area: {improving.mean() * 100:.1f}%")
    lines.append(f"   Mean NDVI trend: {ndvi_trends.mean():.4f}/month")

    lines.append(f"\n3. URBAN HEAT ISLAND")
    lines.append(f"   Mean UHI intensity: {uhi_intensity.mean():.2f}°C")
    lines.append(f"   UHI trend: {uhi_trend * 12:.3f}°C/year")

    lines.append(f"\n4. VEGETATION WATER STRESS")
    lines.append(f"   Mean stress frequency: {stress_freq.mean():.1f} months")
    lines.append(f"   Chronically stressed: {(stress_freq > 12).mean() * 100:.1f}%")
    lines.append(f"   Major drought events: {len(drought_months)}")

    lines.append(f"\n5. CHANGE DETECTION (YEAR 1 → YEAR 4)")
    for c_id, c_name in enumerate(change_names):
        lines.append(f"   {c_name:12s}: {(change_classes == c_id).mean() * 100:.1f}%")
    lines.append(f"   Net NDVI change: {ndvi_change.mean():+.4f}")
    lines.append(f"   Net LST change:  {lst_change.mean():+.2f}°C")

    lines.append(f"\n6. ENVIRONMENTAL RISK")
    for r_id, r_name in enumerate(risk_names):
        lines.append(f"   {r_name:10s} risk: {(risk_categories == r_id).mean() * 100:.1f}%")

    lines.append("=" * 60)
    lines.append("Generated by Mastering NumPy — Environmental Monitoring System")
    lines.append("=" * 60)
    print("\n".join(lines))

export_environmental_report()
```

## Expected Visualizations

| Visualization | Description |
|---------------|-------------|
| **Multi-Panel Dashboard** | 3×3 grid showing latest NDVI, NDWI, LST, precip, land cover, and EHI |
| **EHI Map** | Composite Environmental Health Index with RdYlGn colour scale |
| **NDVI Trend Map** | Per-pixel greening/browning trend with red-blue diverging scale |
| **Degradation Hotspots** | Binary map highlighting areas with significant degradation |
| **UHI Intensity Time Series** | Monthly urban-minus-natural LST difference with trend line |
| **Water Stress Frequency** | Number of months with NDWI anomaly below threshold |
| **Change Detection Map** | Improvement, degradation, and stable areas in green/red/grey |
| **Temporal Trajectories** | Cluster mean time series showing 4 distinct environmental patterns |
| **Risk Composite Map** | Three-class risk map (low/moderate/high) with per-class pie chart |

## Extension Ideas

1. **Remote Sensing Ecological Index (RSEI)**: Implement the full RSEI using the first principal component of four normalised components (greenness, wetness, dryness, heat).
2. **Fire Risk Assessment**: Combine temperature, NDWI, and fuel load (NDVI) to compute a simplified Fire Weather Index (FWI).
3. **ML-Based Early Warning**: Use a random forest classifier to predict degradation hotspots from historical trajectory features.
4. **Drought Severity Index**: Compute the Standardized Precipitation-Evapotranspiration Index (SPEI) using precipitation and temperature.
5. **Multi-Scale Analysis**: Apply a Laplacian pyramid to examine environmental patterns at multiple spatial scales.
6. **Time Series Segmentation**: Use the Breaks for Additive Seasonal and Trend (BFAST) algorithm to detect structural breaks in the NDVI time series.
7. **Ecosystem Services Valuation**: Link environmental health scores to ecosystem service proxies (carbon sequestration, water purification, urban cooling).

## References

- Xu, H. et al. (2018) "Remote Sensing Ecological Index (RSEI) and its application." *Ecological Indicators* 89:96–107
- Voogt, J.A. & Oke, T.R. (2003) "Thermal remote sensing of urban climates." *Remote Sensing of Environment* 86(3):370–384
- Vicente-Serrano, S.M. et al. (2010) "A multiscalar drought index sensitive to global warming: the Standardized Precipitation Evapotranspiration Index — SPEI." *Journal of Climate* 23(7):1696–1718
- Verbesselt, J. et al. (2010) "Detecting trend and seasonal changes in satellite image time series." *Remote Sensing of Environment* 114(1):106–115
- Millennium Ecosystem Assessment (2005) *Ecosystems and Human Well-being: Synthesis*. Island Press, Washington DC.
