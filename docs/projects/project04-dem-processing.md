---
title: "Project 04 — Digital Elevation Model Processing"
---

# Project 04: Digital Elevation Model Processing

## Overview

Process a Digital Elevation Model (DEM) — a 2D grid of elevation values — to compute terrain derivatives including slope, aspect, hillshade, and contour lines. These products are fundamental to geomorphology, hydrology, civil engineering, and landscape visualization.

```{admonition} Real-World Context
:class: note
DEMs from the Shuttle Radar Topography Mission (SRTM, 30m resolution), ALOS PALSAR (12.5m), and Copernicus GLO-30 (30m) are widely used in GIS and remote sensing. Every terrain analysis operation — slope, aspect, hillshade — is a NumPy array operation at its core.
```

## Learning Objectives

- Apply convolution kernels (Sobel, gradient filters) to 2D NumPy arrays
- Compute slope and aspect from elevation gradients using trigonometric functions
- Generate hillshade rasters for terrain visualization
- Extract contour lines using `skimage.measure.find_contours` or NumPy-based approaches
- Perform multi-scale terrain analysis (TPI, TRI, roughness)

## Dataset Description

Synthetic DEM representing a mountainous region with a central peak, river valley, and ridge lines.

```python
import numpy as np

rng = np.random.default_rng(seed=42)

n_rows, n_cols = 300, 400
x = np.linspace(-5, 5, n_cols)
y = np.linspace(-5, 5, n_rows)
X, Y = np.meshgrid(x, y)

# Central mountain peak (gaussian)
peak1 = 2500 * np.exp(-((X - 1)**2 + (Y - 0.5)**2) / 1.5)

# Secondary peak
peak2 = 1800 * np.exp(-((X + 2)**2 + (Y + 1.5)**2) / 1.0)

# Ridge line along x = -1
ridge = 1200 * np.exp(-((X + 1)**2) / 0.3) * np.exp(-Y**2 / 4)

# Valley (river channel)
valley = -300 * np.exp(-((X - 0.5)**2 + (Y - 2)**2) / 0.5)

# General slope from NW to SE
regional_slope = -50 * X + 30 * Y

# Base elevation
base = 200

# Add fractal noise for realistic terrain
noise = np.zeros((n_rows, n_cols))
for scale in [100, 50, 25, 10]:
    freq = 1.0 / scale
    noise += 30 * scale * np.sin(2 * np.pi * freq * X) * np.cos(2 * np.pi * freq * Y)
    noise += 20 * scale * rng.normal(0, 1, (n_rows, n_cols))

# Combine
elevation = base + peak1 + peak2 + ridge + valley + regional_slope + noise
elevation = np.maximum(elevation, 0)  # No negative elevations

# Add a river channel
river_x = np.linspace(-0.5, 4.5, 100)
river_y = 2 + 0.5 * np.sin(river_x * 2)  # Meandering river
for rx, ry in zip(river_x, river_y):
    col = int((rx - x[0]) / (x[-1] - x[0]) * (n_cols - 1))
    row = int((ry - y[0]) / (y[-1] - y[0]) * (n_rows - 1))
    if 0 <= row < n_rows and 0 <= col < n_cols:
        rr, cc = np.ogrid[max(0, row - 3):min(n_rows, row + 4),
                           max(0, col - 3):min(n_cols, col + 4)]
        elevation[rr, cc] -= 150 * np.exp(-((rr - row)**2 + (cc - col)**2) / 4)

np.save("../../datasets/dem/elevation.npy", elevation)
np.save("../../datasets/dem/dem_coords.npy", np.column_stack([X.ravel(), Y.ravel()]))

print(f"DEM shape: {elevation.shape}")
print(f"Elevation range: {elevation.min():.0f} – {elevation.max():.0f} m")
```

## Step-by-Step Implementation Guide

### Step 1: Load and Inspect the DEM

```python
import numpy as np

elevation = np.load("../../datasets/dem/elevation.npy")

print(f"DEM shape: {elevation.shape}")
print(f"Elevation: min={elevation.min():.1f}m, max={elevation.max():.1f}m, "
      f"mean={elevation.mean():.1f}m, std={elevation.std():.1f}m")

# Basic statistics
from scipy import stats as sp_stats
print(f"Skewness: {sp_stats.skew(elevation.ravel()):.2f}")
print(f"Kurtosis: {sp_stats.kurtosis(elevation.ravel()):.2f}")
```

### Step 2: Compute Slope

Slope is the magnitude of the gradient vector at each cell, expressed in degrees.

$$ \text{slope} = \arctan\left(\sqrt{\left(\frac{\partial z}{\partial x}\right)^2 + \left(\frac{\partial z}{\partial y}\right)^2}\right) $$

```python
# Gradient using central differences
dzdx = np.zeros_like(elevation)
dzdy = np.zeros_like(elevation)

# Inner cells: central difference
dzdx[:, 1:-1] = (elevation[:, 2:] - elevation[:, :-2]) / 2
dzdy[1:-1, :] = (elevation[2:, :] - elevation[:-2, :]) / 2

# Edges: forward/backward difference
dzdx[:, 0] = elevation[:, 1] - elevation[:, 0]
dzdx[:, -1] = elevation[:, -1] - elevation[:, -2]
dzdy[0, :] = elevation[1, :] - elevation[0, :]
dzdy[-1, :] = elevation[-1, :] - elevation[-2, :]

# Slope in radians then degrees
slope_rad = np.arctan(np.sqrt(dzdx**2 + dzdy**2))
slope_deg = np.degrees(slope_rad)

print(f"Slope: mean={slope_deg.mean():.1f}°, max={slope_deg.max():.1f}°")

# Slope classification
def classify_slope(deg):
    if deg < 2:   return "Flat"
    if deg < 5:   return "Gentle"
    if deg < 10:  return "Moderate"
    if deg < 15:  return "Steep"
    if deg < 30:  return "Very Steep"
    return "Extreme"

for limit in [2, 5, 10, 15, 30]:
    print(f"  Area with slope > {limit}°: {(slope_deg > limit).mean() * 100:.1f}%")
```

### Step 3: Compute Aspect

Aspect is the compass direction of the slope (0° = north-facing, 90° = east-facing, etc.).

$$ \text{aspect} = \arctan2\left(-\frac{\partial z}{\partial y}, \frac{\partial z}{\partial x}\right) $$

```python
# Aspect in radians, then degrees
aspect_rad = np.arctan2(-dzdy, dzdx)
aspect_deg = np.degrees(aspect_rad)
aspect_deg = (aspect_deg + 360) % 360  # Convert to [0, 360)

# Aspect classification
def classify_aspect(deg):
    if deg >= 337.5 or deg < 22.5:  return "N"
    if deg >= 22.5 and deg < 67.5:  return "NE"
    if deg >= 67.5 and deg < 112.5: return "E"
    if deg >= 112.5 and deg < 157.5: return "SE"
    if deg >= 157.5 and deg < 202.5: return "S"
    if deg >= 202.5 and deg < 247.5: return "SW"
    if deg >= 247.5 and deg < 292.5: return "W"
    if deg >= 292.5 and deg < 337.5: return "NW"

# Count frequency of each aspect class
from collections import Counter
aspect_classes = np.array([classify_aspect(a) for a in aspect_deg.ravel()])
freq = Counter(aspect_classes)
for cls, count in freq.most_common():
    print(f"{cls}: {count / aspect_classes.size * 100:.1f}%")
```

### Step 4: Hillshade

Hillshade simulates illumination from a light source, creating a 3D visual effect.

$$ \text{hillshade} = \max\left(0, \cos(\theta_{\text{illum}}) \cdot \sin(s) + \sin(\theta_{\text{illum}}) \cdot \cos(s) \cdot \cos(\phi - a)\right) $$

```python
def hillshade(elevation, azimuth=315, altitude=45, scale=1.0):
    """
    Compute hillshade from elevation array.
    
    Parameters
    ----------
    elevation : 2D array
    azimuth : sun azimuth (degrees from north, clockwise)
    altitude : sun altitude (degrees above horizon)
    scale : vertical exaggeration factor
    
    Returns
    -------
    shade : 2D array (values 0-1)
    """
    # Convert sun position to radians
    az_rad = np.radians(360 - azimuth)
    alt_rad = np.radians(altitude)
    
    # Gradient
    dzdx, dzdy = np.gradient(elevation * scale)
    
    # Slope and aspect
    s = np.arctan(np.sqrt(dzdx**2 + dzdy**2))
    a = np.arctan2(-dzdy, dzdx)
    
    # Hillshade formula
    shade = (np.sin(alt_rad) * np.cos(s) +
             np.cos(alt_rad) * np.sin(s) * np.cos(az_rad - a))
    
    return np.maximum(shade, 0)

shade_default = hillshade(elevation, azimuth=315, altitude=45)
shade_low = hillshade(elevation, azimuth=180, altitude=20)  # Sunset lighting
print(f"Hillshade range: [{shade_default.min():.3f}, {shade_default.max():.3f}]")
```

### Step 5: Contour Extraction

Extract contour lines at specified elevation intervals.

```python
from skimage import measure

# Contour levels
contour_interval = 200
levels = np.arange(elevation.min() // contour_interval * contour_interval,
                    elevation.max() + contour_interval, contour_interval)

# Extract contours
contours = []
for level in levels:
    contours.extend(measure.find_contours(elevation, level=level))

print(f"Extracted {len(contours)} contour lines across {len(levels)} levels")

# Compute contour statistics
contour_lengths = [len(c) for c in contours]
print(f"Contour length: mean={np.mean(contour_lengths):.0f}, "
      f"min={np.min(contour_lengths)}, max={np.max(contour_lengths)} points")
```

### Step 6: Terrain Roughness and TPI

Compute Topographic Position Index (TPI) and Terrain Ruggedness Index (TRI).

```python
def focal_mean(data, radius):
    """Compute focal (moving window) mean."""

    from scipy.ndimage import uniform_filter
    return uniform_filter(data, size=2 * radius + 1, mode="reflect")

# Topographic Position Index (TPI): difference between cell and neighborhood mean
tpi_radius = 20
neighborhood_mean = focal_mean(elevation, tpi_radius)
tpi = elevation - neighborhood_mean

print(f"TPI: [{tpi.min():.1f}, {tpi.max():.1f}]")
print(f"Ridge cells (TPI > 50): {(tpi > 50).sum()} "
      f"({(tpi > 50).mean() * 100:.1f}%)")
print(f"Valley cells (TPI < -50): {(tpi < -50).sum()} "
      f"({(tpi < -50).mean() * 100:.1f}%)")

# Terrain Ruggedness Index (TRI): sqrt of mean squared deviation within window
tri = np.zeros_like(elevation)
radius = 3
for i in range(radius, elevation.shape[0] - radius):
    for j in range(radius, elevation.shape[1] - radius):
        window = elevation[i - radius:i + radius + 1, j - radius:j + radius + 1]
        tri[i, j] = np.sqrt(np.mean((window - window.mean())**2))

# Handle edges
tri[:radius] = tri[radius]
tri[-radius:] = tri[-radius - 1]
tri[:, :radius] = tri[:, [radius]]
tri[:, -radius:] = tri[:, [-radius - 1]]

print(f"TRI: mean={tri.mean():.1f}, max={tri.max():.1f}")
```

### Step 7: Vertical Exaggeration and Visualization

Create a visually appealing shaded relief map with color ramp.

```python
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

fig = plt.figure(figsize=(16, 12))

# 1. Elevation map
ax1 = plt.subplot(2, 3, 1)
im1 = ax1.imshow(elevation, cmap="terrain", aspect="auto")
plt.colorbar(im1, ax=ax1, label="Elevation (m)", shrink=0.8)
ax1.set_title("Digital Elevation Model")

# 2. Slope map
ax2 = plt.subplot(2, 3, 2)
im2 = ax2.imshow(slope_deg, cmap="YlOrRd", aspect="auto", vmin=0, vmax=30)
plt.colorbar(im2, ax=ax2, label="Slope (°)", shrink=0.8)
ax2.set_title("Slope")

# 3. Aspect map
ax3 = plt.subplot(2, 3, 3)
cmap_aspect = mcolors.ListedColormap(
    ["gray", "red", "orange", "yellow", "green", "cyan", "blue", "purple"])
bounds = np.linspace(0, 360, 9)
norm_aspect = mcolors.BoundaryNorm(bounds, cmap_aspect.N)
im3 = ax3.imshow(aspect_deg, cmap=cmap_aspect, norm=norm_aspect, aspect="auto")
plt.colorbar(im3, ax=ax3, label="Aspect", shrink=0.8, ticks=[22.5, 67.5, 112.5, 157.5,
              202.5, 247.5, 292.5, 337.5])
ax3.set_title("Aspect")

# 4. Hillshade
ax4 = plt.subplot(2, 3, 4)
ax4.imshow(shade_default, cmap="gray", aspect="auto")
ax4.set_title("Hillshade (Az=315°, Alt=45°)")

# 5. Shaded relief (elevation + hillshade blend)
ax5 = plt.subplot(2, 3, 5)
elev_norm = (elevation - elevation.min()) / (elevation.max() - elevation.min())
shaded = np.clip(elev_norm * 0.7 + shade_default * 0.3 * (1 - elev_norm), 0, 1)
ax5.imshow(shaded, cmap="terrain", aspect="auto")
ax5.set_title("Shaded Relief")

# 6. TPI classification
ax6 = plt.subplot(2, 3, 6)
tpi_class = np.zeros_like(tpi)
tpi_class[tpi > 50] = 2   # Ridge
tpi_class[tpi < -50] = 1  # Valley
ax6.imshow(tpi_class, cmap="coolwarm", aspect="auto", interpolation="nearest")
ax6.set_title("Topographic Position (Ridge/Valley)")

plt.tight_layout()
plt.savefig("../../docs/images/project04_dem_analysis.png", dpi=150)
plt.show()
```

### Step 8: Contour Overlay on Hillshade

Overlay contour lines on a hillshade background for a publication-quality terrain map.

```python
fig, ax = plt.subplots(figsize=(12, 10))

# Background: hillshade
ax.imshow(shade_default, cmap="gray", aspect="auto", alpha=0.7)

# Colored elevation overlay
elev_display = np.ma.masked_less(elevation, 0)
ax.imshow(elev_display, cmap="terrain", aspect="auto", alpha=0.4)

# Contour lines
for level, color in zip(levels, plt.cm.viridis(np.linspace(0, 1, len(levels)))):
    contour_lines = measure.find_contours(elevation, level=level)
    for c in contour_lines:
        ax.plot(c[:, 1], c[:, 0], color=color, lw=0.5, alpha=0.8)

# Contour labels (every other level)
for idx in range(0, len(levels), 2):
    contour_lines = measure.find_contours(elevation, levels[idx])
    for c in contour_lines:
        # Label at midpoint
        mid = len(c) // 2
        ax.text(c[mid, 1], c[mid, 0], f"{levels[idx]:.0f}m",
                fontsize=8, color="white", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.5))
        break  # Only label first contour per level

ax.set_title("Topographic Map with Contours")
ax.axis("off")
plt.tight_layout()
plt.savefig("../../docs/images/project04_contour_map.png", dpi=150)
plt.show()
```

### Step 9: Stream Network Extraction

Identify potential stream channels based on flow accumulation.

```python
def flow_accumulation(elevation):
    """Simple flow accumulation (D8 single-flow-direction)."""
    rows, cols = elevation.shape
    # Compute flow direction based on steepest descent
    dirs = np.zeros((rows, cols), dtype=int)
    
    for i in range(rows):
        for j in range(cols):
            # Check all 8 neighbors
            min_elev = elevation[i, j]
            min_dir = -1
            for di, dj, d in [(-1, -1, 1), (-1, 0, 2), (-1, 1, 3),
                              (0, -1, 4), (0, 1, 5),
                              (1, -1, 6), (1, 0, 7), (1, 1, 8)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < rows and 0 <= nj < cols:
                    if elevation[ni, nj] < min_elev:
                        min_elev = elevation[ni, nj]
                        min_dir = d
            dirs[i, j] = min_dir
    
    # Flow accumulation (number of upstream cells)
    acc = np.ones((rows, cols), dtype=np.int32)
    # Process cells in order of descending elevation
    sorted_indices = np.argsort(elevation, axis=None)[::-1]
    for idx in sorted_indices:
        i, j = np.unravel_index(idx, (rows, cols))
        d = dirs[i, j]
        if d != -1:
            di, dj = {1: (-1, -1), 2: (-1, 0), 3: (-1, 1),
                       4: (0, -1), 5: (0, 1),
                       6: (1, -1), 7: (1, 0), 8: (1, 1)}[d]
            ni, nj = i + di, j + dj
            if 0 <= ni < rows and 0 <= nj < cols:
                acc[ni, nj] += acc[i, j]
    
    return acc, dirs

# Note: For a 300×400 grid, this cell-by-cell approach is slow.
# For production, use a compiled method (e.g., RichDEM, TauDEM).
# Here we demonstrate the algorithm on a 50×50 subset.
subset = elevation[:50, :50]
acc_subset, dirs_subset = flow_accumulation(subset)

# Identify streams (cells with accumulation > threshold)
stream_threshold = 20
streams = acc_subset > stream_threshold
print(f"Stream cells: {streams.sum()} / {streams.size} ({streams.mean() * 100:.1f}%)")
```

### Step 10: Multi-Scale Analysis

Analyze elevation at multiple smoothing scales to separate landform components.

```python
from scipy.ndimage import gaussian_filter

scales = [1, 5, 20, 50, 100]  # Smoothing sigma values
smoothed_dems = {}

for sigma in scales:
    smoothed = gaussian_filter(elevation, sigma=sigma)
    smoothed_dems[sigma] = smoothed

# Difference between scales reveals features at different spatial extents
fine_features = elevation - smoothed_dems[5]     # Local relief (< ~15m)
meso_features = smoothed_dems[5] - smoothed_dems[50]  # Hillslopes
broad_features = smoothed_dems[50] - smoothed_dems[100]  # Valleys/ridges

print("Multi-scale decomposition:")
print(f"  Fine features (local relief): {fine_features.std():.1f}m")
print(f"  Meso features (hillslopes): {meso_features.std():.1f}m")
print(f"  Broad features (valleys/ridges): {broad_features.std():.1f}m")
```

## Expected Visualizations

| Visualization | Description |
|---------------|-------------|
| **Elevation Map** | Color-coded DEM with terrain colormap |
| **Slope Map** | Degree of slope with warm colormap, highlighting steep areas |
| **Aspect Map** | Circular color scheme showing slope direction |
| **Hillshade** | Grayscale shaded relief from multiple sun angles |
| **Shaded Relief** | Blend of elevation colors and hillshade for 3D effect |
| **TPI Classification** | Ridge (red) and valley (blue) identification |
| **Contour Map** | Elevation contour lines overlaid on hillshade background |
| **Multi-Scale Decomposition** | Three panels showing fine, meso, and broad landform components |

## Extension Ideas

1. **Viewshed Analysis**: Compute visible area from a given viewpoint using line-of-sight ray tracing.
2. **Solar Radiation**: Compute potential incoming solar radiation for each cell based on slope, aspect, and latitude.
3. **Landslide Susceptibility**: Combine slope, aspect, curvature, and proximity to streams to create a hazard map.
4. **Fill Sinks**: Implement a depression-filling algorithm (Wang & Liu) for hydrological correction.
5. **3D Visualization**: Use `mpl_toolkits.mplot3d` or `pyvista` to create 3D terrain flyovers.
6. **Topographic Wetness Index**: Compute TWI = ln(α / tan(β)) where α is upslope contributing area and β is slope.

## References

- Wilson, J.P. & Gallant, J.C. (2000) *Terrain Analysis: Principles and Applications*, Wiley
- Horn, B.K.P. (1981) "Hill shading and the reflectance map." *Proceedings of the IEEE* 69(1):14–47
- Tarboton, D.G. (1997) "A new method for the determination of flow directions and upslope areas in raster digital elevation models." *Water Resources Research* 33(2):309–319
- Farr, T.G. et al. (2007) "The Shuttle Radar Topography Mission." *Reviews of Geophysics* 45(2)
