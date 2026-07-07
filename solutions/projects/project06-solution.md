# Project 06: NDVI Computation — Solution

## Overview
Compute and analyze NDVI from multi-temporal satellite data to monitor vegetation health, crop phenology, and drought impacts over 36 months.

## Complete Solution Code

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from matplotlib.colors import ListedColormap

# Step 1: Load Data
ndvi = np.load("../../datasets/satellite/ndvi_timeseries.npy")
land_cover = np.load("../../datasets/satellite/ndvi_landcover.npy")
n_months, n_rows, n_cols = ndvi.shape
monthly_avg = ndvi.mean(axis=(1, 2))
print(f"Global mean NDVI: {ndvi.mean():.3f}")

# Step 2: Zonal Statistics
cover_names = {0:"Agriculture", 1:"Forest", 2:"Urban", 3:"Water", 4:"Bare soil"}
for cls, name in cover_names.items():
    mask = land_cover == cls
    if mask.any():
        ts = ndvi[:, mask].mean(axis=1)
        print(f"{name:15s}: mean={ts.mean():.3f}, range={ts.max()-ts.min():.3f}")

# Step 3: Phenological Metrics
def compute_phenology(series):
    smoothed = np.convolve(series, np.ones(3)/3, mode="same")
    clim = smoothed.reshape(-1, 12).mean(axis=0)
    amp = clim.max() - clim.min()
    thresh = clim.min() + 0.25 * amp
    above = clim > thresh
    trans = np.diff(above.astype(int))
    sos = np.where(trans == 1)[0][0] if len(np.where(trans==1)[0]) > 0 else 0
    eos = np.where(trans == -1)[0][0] if len(np.where(trans==-1)[0]) > 0 else 11
    return {"SOS":sos, "POS":np.argmax(clim), "EOS":eos,
            "LOS":(eos-sos)%12, "peak":clim.max(), "amplitude":amp,
            "integral":np.trapz(clim)}

# Step 4: NDVI Anomaly Detection
clim = ndvi.reshape(3, 12, n_rows, n_cols).mean(axis=0)
anomalies = np.zeros_like(ndvi)
for m in range(n_months):
    anomalies[m] = ndvi[m] - clim[m % 12]
regional_anomaly = anomalies.mean(axis=(1, 2))
drought_mask = regional_anomaly < -0.1
print(f"Drought months: {drought_mask.sum()}")

# Step 5: Temporal Smoothing
ndvi_smoothed = np.zeros_like(ndvi)
for i in range(n_rows):
    for j in range(n_cols):
        ndvi_smoothed[:, i, j] = savgol_filter(ndvi[:, i, j], 5, 2)
rmse = np.sqrt(((ndvi - ndvi_smoothed)**2).mean())
print(f"Smoothing RMSE: {rmse:.4f}")

# Step 6: Trend Analysis
X = np.column_stack([np.ones(n_months), np.arange(n_months)])
trend_map = np.zeros((n_rows, n_cols))
for i in range(n_rows):
    for j in range(n_cols):
        y = ndvi_smoothed[:, i, j]
        trend_map[i, j] = (np.linalg.inv(X.T @ X) @ X.T @ y)[1]
trend_annual = trend_map * 12
print(f"Greening: {(trend_annual > 0.02).mean()*100:.1f}%")
print(f"Browning: {(trend_annual < -0.02).mean()*100:.1f}%")

# Step 7: Visualization Suite
fig, axes = plt.subplots(3, 3, figsize=(16, 14))
mean_ndvi = ndvi.mean(axis=0)
im = axes[0,0].imshow(mean_ndvi, cmap="RdYlGn", vmin=0, vmax=0.8)
plt.colorbar(im, ax=axes[0,0]); axes[0,0].set_title("Mean NDVI")
lc_cmap = ListedColormap(["yellow","green","red","blue","brown"])
axes[0,1].imshow(land_cover, cmap=lc_cmap, vmin=0, vmax=4)
axes[0,1].set_title("Land Cover")
axes[0,2].plot(np.arange(n_months), monthly_avg, "o-", color="green")
axes[0,2].axhline(monthly_avg.mean(), color="gray", ls="--")
axes[0,2].set_title("Regional Mean NDVI")
phenology_maps = {k:np.zeros((n_rows,n_cols)) for k in ["SOS","POS","EOS","LOS","peak","amplitude","integral"]}
# Compute phenology for sample region (first 50 rows/cols for speed)
sample = ndvi[:, :50, :50]
for i in range(50):
    for j in range(50):
        pm = compute_phenology(sample[:, i, j])
        for k, v in pm.items(): phenology_maps[k][i, j] = v
im = axes[1,0].imshow(phenology_maps["SOS"], cmap="Greens", vmin=0, vmax=11)
plt.colorbar(im, ax=axes[1,0]); axes[1,0].set_title("Start of Season")
drought_comp = anomalies[drought_mask].mean(axis=0) if drought_mask.any() else np.zeros((n_rows, n_cols))
im = axes[1,1].imshow(drought_comp, cmap="RdBu_r", vmin=-0.3, vmax=0.3)
plt.colorbar(im, ax=axes[1,1]); axes[1,1].set_title("Drought Anomaly")
im = axes[1,2].imshow(phenology_maps["peak"], cmap="RdYlGn", vmin=0, vmax=0.9)
plt.colorbar(im, ax=axes[1,2]); axes[1,2].set_title("Peak NDVI")
vmax = np.abs(trend_annual).max()
im = axes[2,0].imshow(trend_annual, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
plt.colorbar(im, ax=axes[2,0]); axes[2,0].set_title("NDVI Trend")
# Field-level time series
field_size = 30
field_count = (n_rows // field_size) * (n_cols // field_size)
for fid in range(min(5, field_count)):
    r, c = (fid // (n_cols // field_size)) * field_size, (fid % (n_cols // field_size)) * field_size
    axes[2,1].plot(ndvi[:, r:r+field_size, c:c+field_size].mean(axis=(1,2)), label=f"Field {fid}")
axes[2,1].legend(fontsize=7); axes[2,1].set_title("Field NDVI Time Series")
clim_avg = clim.mean(axis=(1, 2))
axes[2,2].bar(np.arange(12), clim_avg, color="green", alpha=0.7)
axes[2,2].set_title("Monthly NDVI Climatology")
plt.tight_layout()
plt.savefig("../../docs/images/project06_ndvi_dashboard.png", dpi=150)
```

## Expected Outputs
- Mean NDVI map showing vegetation distribution across land cover types
- Phenology metrics (SOS, POS, EOS) capturing crop growing seasons
- Trend map revealing greening/browning areas
- Drought composite highlighting impacted agricultural fields

## Alternative Approaches
1. **Harmonic analysis** with Fourier series for phenology extraction
2. **Vegetation Condition Index (VCI)** instead of raw anomaly
3. **Random Forest** for land cover classification from NDVI time series
4. **GEE (Google Earth Engine)** for large-scale implementation
