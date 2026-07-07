# Project 04: Digital Elevation Model Processing — Solution

## Overview
Process a synthetic DEM to compute slope, aspect, hillshade, contour lines, and terrain indices (TPI, TRI). Demonstrates convolution-based gradient computation and multi-scale terrain analysis.

## Complete Solution Code

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter, gaussian_filter
from skimage import measure

# Step 1: Load DEM
elevation = np.load("../../datasets/dem/elevation.npy")
print(f"DEM: {elevation.shape}, Range: [{elevation.min():.0f}, {elevation.max():.0f}] m")

# Step 2: Slope Computation
dzdx = np.zeros_like(elevation)
dzdy = np.zeros_like(elevation)
dzdx[:, 1:-1] = (elevation[:, 2:] - elevation[:, :-2]) / 2
dzdy[1:-1, :] = (elevation[2:, :] - elevation[:-2, :]) / 2
dzdx[:, 0] = elevation[:, 1] - elevation[:, 0]
dzdx[:, -1] = elevation[:, -1] - elevation[:, -2]
dzdy[0, :] = elevation[1, :] - elevation[0, :]
dzdy[-1, :] = elevation[-1, :] - elevation[-2, :]
slope_deg = np.degrees(np.arctan(np.sqrt(dzdx**2 + dzdy**2)))
print(f"Mean slope: {slope_deg.mean():.1f}°, Max: {slope_deg.max():.1f}°")

# Step 3: Aspect
aspect_deg = (np.degrees(np.arctan2(-dzdy, dzdx)) + 360) % 360

# Step 4: Hillshade
def hillshade(elev, az=315, alt=45):
    az_rad = np.radians(360 - az); alt_rad = np.radians(alt)
    dx, dy = np.gradient(elev)
    s = np.arctan(np.sqrt(dx**2 + dy**2))
    a = np.arctan2(-dy, dx)
    return np.maximum(np.sin(alt_rad)*np.cos(s) + np.cos(alt_rad)*np.sin(s)*np.cos(az_rad - a), 0)

shade = hillshade(elevation)

# Step 5: Contour Extraction
levels = np.arange(0, elevation.max(), 200)
contours = [c for level in levels for c in measure.find_contours(elevation, level=level)]
print(f"Extracted {len(contours)} contour lines")

# Step 6: TPI and TRI
neighborhood_mean = uniform_filter(elevation, size=41)  # radius ~20
tpi = elevation - neighborhood_mean
print(f"Ridge cells: {(tpi > 50).sum()}, Valley cells: {(tpi < -50).sum()}")

# Step 7: Multi-Scale Analysis
smoothed = {s: gaussian_filter(elevation, sigma=s) for s in [1, 5, 20, 50, 100]}
fine = elevation - smoothed[5]
meso = smoothed[5] - smoothed[50]
broad = smoothed[50] - smoothed[100]
print(f"Fine: {fine.std():.1f}m, Meso: {meso.std():.1f}m, Broad: {broad.std():.1f}m")

# Step 8: Visualization
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes[0,0].imshow(elevation, cmap="terrain", aspect="auto"); axes[0,0].set_title("DEM")
axes[0,1].imshow(slope_deg, cmap="YlOrRd", aspect="auto", vmin=0, vmax=30); axes[0,1].set_title("Slope")
axes[0,2].imshow(aspect_deg, cmap="hsv", aspect="auto"); axes[0,2].set_title("Aspect")
axes[1,0].imshow(shade, cmap="gray", aspect="auto"); axes[1,0].set_title("Hillshade")
axes[1,1].imshow(np.clip(elev_norm := (elevation-elevation.min())/(elevation.max()-elevation.min()) * 0.7 + shade * 0.3, 0, 1), cmap="terrain", aspect="auto")
axes[1,1].set_title("Shaded Relief")
im = axes[1,2].imshow(tpi, cmap="RdBu_r", aspect="auto"); plt.colorbar(im, ax=axes[1,2])
axes[1,2].set_title("TPI (Ridge/Valley)")
plt.tight_layout()
```

## Expected Outputs
- Slope map highlighting steep mountain peaks and gentle valleys
- Hillshade revealing 3D terrain structure
- TPI identifying ridge lines and valley bottoms

## Alternative Approaches
1. **Sobel operators** for gradient computation (instead of central differences)
2. **RichDEM** or **TauDEM** for production hydrology
3. **PyVista** for 3D terrain visualization
4. **Viewshed analysis** for line-of-sight computation
