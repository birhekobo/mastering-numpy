---
title: "Module 11: Scientific Applications"
---

# Module 11: Scientific Applications

## Learning Objectives

- [ ] Understand raster data concepts: grids, bands, coordinate reference systems (CRS)
- [ ] Process satellite imagery concepts using Landsat/Sentinel-2 data paradigms
- [ ] Compute NDVI and other spectral indices with NumPy
- [ ] Work with climate data: CHIRPS, ERA5, MODIS concepts
- [ ] Perform time series analysis with moving windows and trend detection
- [ ] Process Digital Elevation Models: slope, aspect, hillshade
- [ ] Build environmental monitoring workflows
- [ ] Generate and validate synthetic scientific datasets

---

## Introduction to Scientific Data Processing

Scientific data in environmental and Earth observation contexts is fundamentally array-based. Whether it's a satellite image (2D/3D array), a climate reanalysis (4D: time, level, lat, lon), or a DEM (2D), NumPy provides the computational foundation.

### Raster Data Concepts

Raster data represents the world as a regular grid of cells (pixels). Each cell has a value representing a measured or modeled quantity.

```python
import numpy as np

# A single-band raster: (height, width)
elevation = np.array([
    [120, 125, 130, 128, 122],
    [118, 123, 135, 132, 125],
    [115, 120, 128, 130, 126],
    [112, 118, 124, 126, 123],
    [110, 115, 120, 122, 119],
], dtype=np.float32)

print(f"Shape: {elevation.shape}")
print(f"Min: {elevation.min():.1f}, Max: {elevation.max():.1f}")
print(f"Mean: {elevation.mean():.1f}")
```

**Key raster properties:**
- **Grid**: Regular spacing in x (columns) and y (rows)
- **Bands**: Multiple layers per pixel (e.g., RGB, multispectral)
- **CRS**: Coordinate Reference System mapping grid to geographic coordinates
- **NoData**: Sentinel values indicating missing data (often -9999, 0, or NaN)

```{admonition} note
:class: note
In scientific computing, raster data dimensions are typically ordered as (bands, height, width) or (time, bands, height, width). NumPy's axis handling makes this natural: `array[band, row, col]` accesses a single pixel value.
```

### Multi-band Raster Structure

```python
# Simulate a 6-band satellite image (e.g., Sentinel-2)
n_bands, height, width = 6, 100, 100
rng = np.random.default_rng(42)

# Create synthetic bands with realistic correlations
satellite_image = np.zeros((n_bands, height, width), dtype=np.float32)

# Band 0: Coastal aerosol (0.443 um)
satellite_image[0] = rng.normal(0.05, 0.02, (height, width))
# Band 1: Blue (0.490 um)
satellite_image[1] = satellite_image[0] * 0.8 + rng.normal(0.02, 0.01, (height, width))
# Band 2: Green (0.560 um)
satellite_image[2] = satellite_image[1] * 0.9 + rng.normal(0.03, 0.015, (height, width))
# Band 3: Red (0.665 um)
satellite_image[3] = satellite_image[2] * 0.6 + rng.normal(0.01, 0.01, (height, width))
# Band 4: NIR (0.842 um)
satellite_image[4] = satellite_image[3] * 1.5 + rng.normal(0.15, 0.03, (height, width))
# Band 5: SWIR (1.610 um)
satellite_image[5] = satellite_image[4] * 0.3 + rng.normal(0.05, 0.01, (height, width))

# Clip to realistic reflectance range [0, 1]
satellite_image = np.clip(satellite_image, 0, 1)

band_names = ['Coastal', 'Blue', 'Green', 'Red', 'NIR', 'SWIR']
for i, name in enumerate(band_names):
    print(f"{name:10s}: mean={satellite_image[i].mean():.4f}, "
          f"std={satellite_image[i].std():.4f}")
```

```{admonition} tip
:class: tip
Real satellite data uses digital numbers (DN) that require conversion to top-of-atmosphere (TOA) reflectance or surface reflectance. The conversion coefficients are provided in the metadata. NumPy makes this band-by-band conversion trivial: `reflectance = dn * gain + offset`.
```

---

## Spectral Indices

Spectral indices are algebraic combinations of spectral bands designed to highlight specific surface properties. They are pure NumPy array operations.

### NDVI — Normalized Difference Vegetation Index

NDVI is the most widely used vegetation index, measuring the "greenness" of vegetation:

$$
\text{NDVI} = \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}}
$$

NDVI ranges from -1 to 1:
- Dense vegetation: 0.6 -- 0.9
- Sparse vegetation: 0.2 -- 0.5
- Bare soil: 0.1 -- 0.2
- Water: -0.3 -- 0.0

```python
def compute_ndvi(nir_band, red_band):
    """Compute NDVI from NIR and Red reflectance bands."""
    # Avoid division by zero
    denominator = nir_band + red_band
    denominator = np.where(denominator == 0, 1e-10, denominator)
    return (nir_band - red_band) / denominator

# Using our synthetic image
nir = satellite_image[4]  # Band 4
red = satellite_image[3]  # Band 3

ndvi = compute_ndvi(nir, red)

print(f"NDVI range: [{ndvi.min():.4f}, {ndvi.max():.4f}]")
print(f"NDVI mean: {ndvi.mean():.4f}")

# Classification
vegetation_dense = ndvi > 0.6
vegetation_sparse = (ndvi > 0.2) & (ndvi <= 0.6)
bare_soil = (ndvi > 0.1) & (ndvi <= 0.2)
water = ndvi <= 0.0

print(f"Dense vegetation: {vegetation_dense.sum()} pixels")
print(f"Sparse vegetation: {vegetation_sparse.sum()} pixels")
print(f"Bare soil: {bare_soil.sum()} pixels")
print(f"Water: {water.sum()} pixels")
```

### NDWI — Normalized Difference Water Index

NDWI highlights water bodies by leveraging the strong absorption of water in the NIR/SWIR:

$$
\text{NDWI} = \frac{\text{Green} - \text{NIR}}{\text{Green} + \text{NIR}}
$$

```python
def compute_ndwi(green_band, nir_band):
    """Compute NDWI for water body detection."""
    denom = green_band + nir_band
    denom = np.where(denom == 0, 1e-10, denom)
    return (green_band - nir_band) / denom

green = satellite_image[2]
ndwi = compute_ndwi(green, nir)

# Water pixels have NDWI > 0
water_mask = ndwi > 0.0
print(f"Water pixels detected: {water_mask.sum()} ({water_mask.sum()/water_mask.size*100:.1f}%)")
```

### EVI — Enhanced Vegetation Index

EVI corrects for atmospheric influences and soil background:

$$
\text{EVI} = 2.5 \times \frac{\text{NIR} - \text{Red}}{\text{NIR} + 6 \times \text{Red} - 7.5 \times \text{Blue} + 1}
$$

```python
def compute_evi(nir_band, red_band, blue_band):
    """Compute Enhanced Vegetation Index."""
    denom = nir_band + 6.0 * red_band - 7.5 * blue_band + 1.0
    denom = np.where(np.abs(denom) < 1e-10, 1e-10, denom)
    return 2.5 * (nir_band - red_band) / denom

blue = satellite_image[1]
evi = compute_evi(nir, red, blue)
print(f"EVI range: [{evi.min():.4f}, {evi.max():.4f}]")
```

### NDBI — Normalized Difference Built-up Index

NDBI highlights urban/built-up areas:

$$
\text{NDBI} = \frac{\text{SWIR} - \text{NIR}}{\text{SWIR} + \text{NIR}}
$$

```python
def compute_ndbi(swir_band, nir_band):
    """Compute Normalized Difference Built-up Index."""
    denom = swir_band + nir_band
    denom = np.where(denom == 0, 1e-10, denom)
    return (swir_band - nir_band) / denom

swir = satellite_image[5]
ndbi = compute_ndbi(swir, nir)

# Built-up pixels typically have NDBI > 0
urban_mask = ndbi > 0.0
print(f"Built-up pixels: {urban_mask.sum()} ({urban_mask.sum()/urban_mask.size*100:.1f}%)")
```

```{admonition} tip
:class: tip
All spectral indices are **purely element-wise array operations** in NumPy. This means you can compute them on entire satellite scenes (potentially billions of pixels) in a single vectorized call. A 10,000 × 10,000 pixel NDVI computation takes milliseconds.
```

---

## Climate Data Processing

Climate datasets like CHIRPS (rainfall), ERA5 (reanalysis), and MODIS (satellite) are typically stored as multi-dimensional arrays.

### CHIRPS Rainfall Data

CHIRPS (Climate Hazards Group InfraRed Precipitation with Station data) provides global rainfall estimates. Typical dimensions: (time, latitude, longitude).

```python
# Simulate CHIRPS-like monthly rainfall data (30 years, 20x30 grid)
n_years, n_lat, n_lon = 30, 20, 30
months_per_year = 12

rng = np.random.default_rng(42)

# Seasonal rainfall pattern with interannual variability
lat_vals = np.linspace(-10, 10, n_lat)  # degrees
lon_vals = np.linspace(30, 60, n_lon)

# Create monthly rainfall (mm/month)
rainfall = np.zeros((n_years * months_per_year, n_lat, n_lon))

for year in range(n_years):
    for month in range(months_per_year):
        t = year * months_per_year + month
        # Seasonal cycle (tropical: two rainy seasons)
        seasonal = 50 + 30 * np.sin(2 * np.pi * month / 12) ** 2
        # Spatial pattern: more rain near equator
        spatial = np.exp(-0.1 * lat_vals ** 2)[:, np.newaxis]
        # Random noise (interannual variability)
        noise = rng.normal(0, 10, (n_lat, n_lon))
        rainfall[t] = seasonal * spatial + noise

rainfall = np.maximum(rainfall, 0)  # no negative rainfall

print(f"Rainfall shape: {rainfall.shape}")
print(f"Monthly mean: {rainfall.mean():.1f} mm")
print(f"Annual mean: {rainfall.reshape(n_years, 12, n_lat, n_lon).mean(axis=1).mean():.1f} mm")
```

### ERA5 Reanalysis Concepts

ERA5 provides hourly estimates of atmospheric variables. Typical variables: temperature, pressure, humidity, wind at multiple pressure levels.

```python
# Simulate ERA5-like temperature data
# Dimensions: (time, pressure_level, lat, lon)
n_times = 365  # daily for 1 year
n_levels = 3   # e.g., 850, 500, 200 hPa
n_lat, n_lon = 40, 60

temperature = np.zeros((n_times, n_levels, n_lat, n_lon))

# Temperature profile with realistic lapse rate
levels_hpa = np.array([850, 500, 200])
lapse_rate = -6.5 / 1000  # K/m

for i, level in enumerate(levels_hpa):
    height = 8000 * (1 - (level / 1000) ** 0.190)  # approx height in m
    base_temp = 288.15  # K at surface
    temp_profile = base_temp + lapse_rate * height

    for t in range(n_times):
        # Seasonal cycle
        doy = t % 365
        seasonal = 10 * np.sin(2 * np.pi * doy / 365 - np.pi/2)
        lat_factor = np.cos(np.deg2rad(lat_vals[:n_lat]))[:, np.newaxis]
        temperature[t, i] = temp_profile + seasonal * lat_factor + rng.normal(0, 1, (n_lat, n_lon))

print(f"Temperature shape: {temperature.shape}")
print(f"Mean temp at 850 hPa: {temperature[:, 0].mean():.1f} K")
print(f"Mean temp at 200 hPa: {temperature[:, 2].mean():.1f} K")
```

### MODIS Data Concepts

MODIS provides land, ocean, and atmosphere products at various spatial and temporal resolutions. Common products: MOD13Q1 (NDVI 16-day), MOD11A2 (LST 8-day).

```python
# Simulate MODIS NDVI time series
n_timesteps = 23  # 16-day composites for ~1 year
ndvi_ts = np.zeros((n_timesteps, 100, 100))

for t in range(n_timesteps):
    # Vegetation phenology cycle
    doy = t * 16  # day of year
    phenology = 0.4 + 0.4 * np.sin(2 * np.pi * (doy - 80) / 365)
    phenology = np.clip(phenology, 0, 1)
    # Spatial heterogeneity
    ndvi_ts[t] = phenology + rng.normal(0, 0.05, (100, 100))
    # Add cloud contamination
    cloud_mask = rng.random((100, 100)) < 0.1
    ndvi_ts[t, cloud_mask] = np.nan

ndvi_ts = np.clip(ndvi_ts, -0.2, 1.0)

print(f"NDVI time series shape: {ndvi_ts.shape}")
print(f"Pixels with NaN (clouds): {np.isnan(ndvi_ts).sum()}")
```

```{admonition} warning
:class: warning
Real climate datasets are massive. A global ERA5 dataset at 0.25° resolution for a single year is ~300 GB. Always use appropriate dtypes (`float32` instead of `float64`) and consider chunked processing.

For CHIRPS: `pip install netcdf4` and access via `https://data.chc.ucsb.edu/products/CHIRPS-2.0/`
```

---

## Time Series Analysis with NumPy

### Moving Window Statistics

```python
def moving_window(arr, window_size, func=np.mean):
    """Apply a function over a moving window across the first axis."""
    n = arr.shape[0]
    result = np.zeros_like(arr)
    half = window_size // 2
    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        result[i] = func(arr[start:end], axis=0)
    return result

# Example: smoothing a pixel's NDVI time series
pixel_ndvi = ndvi_ts[:, 50, 50]  # single pixel
smoothed = moving_window(pixel_ndvi, 3)

# Using np.convolve for 1D smoothing
weights = np.hanning(5)
weights /= weights.sum()
pixel_smooth = np.convolve(np.nan_to_num(pixel_ndvi), weights, mode='same')
```

### Anomaly Detection

Anomalies are deviations from a climatological baseline:

$$
\text{Anomaly} = X_t - \bar{X}_{\text{climatology}}
$$

```python
# Reshape to (years, months, lat, lon) for climatology
rainfall_3d = rainfall.reshape(n_years, months_per_year, n_lat, n_lon)

# Monthly climatology (mean for each month across years)
climatology = np.nanmean(rainfall_3d, axis=0)  # (12, n_lat, n_lon)

# Anomalies for each month
anomalies = rainfall_3d - climatology[np.newaxis, :, :, :]

# Check for extreme anomalies (> 2 standard deviations)
rainfall_std = np.nanstd(rainfall_3d, axis=0)
extreme_mask = np.abs(anomalies) > 2 * rainfall_std[np.newaxis, :, :, :]

print(f"Total extreme anomalies: {extreme_mask.sum()}")
print(f"Fraction extreme: {extreme_mask.sum() / extreme_mask.size:.2%}")
```

### Trend Detection

Linear trend estimation using least squares:

```python
def compute_trend(data, axis=0):
    """Compute linear trend (slope) over time using least squares."""
    n = data.shape[axis]
    x = np.arange(n, dtype=np.float64)
    x_mean = x.mean()
    y_mean = data.mean(axis=axis, keepdims=True)

    # Center the data
    x_centered = x - x_mean
    y_centered = data - y_mean

    # Sum along time axis
    sum_xx = (x_centered ** 2).sum()
    sum_xy = np.tensordot(y_centered, x_centered, axes=(axis, 0))

    slope = sum_xy / sum_xx
    return slope

# Annual rainfall trend
annual_rainfall = rainfall_3d.mean(axis=1)  # (30, n_lat, n_lon)
trend = compute_trend(annual_rainfall, axis=0)
print(f"Rainfall trend range: [{trend.min():.2f}, {trend.max():.2f}] mm/year")

# Mann-Kendall significance test (simplified)
def mann_kendall_significance(data, axis=0):
    """Compute approximate significance of trend."""
    n = data.shape[axis]
    # Count concordant pairs (very simplified)
    trend_sign = np.sign(compute_trend(data, axis))
    z_score = trend_sign * np.sqrt(n)
    return z_score

z_scores = mann_kendall_significance(annual_rainfall)
print(f"Significant trends (|z| > 1.96): {(np.abs(z_scores) > 1.96).sum()} pixels")
```

```{admonition} note
:class: note
For rigorous trend analysis, consider specialized packages like `pymannkendall` or `scipy.stats.linregress`. The NumPy implementation here is educational and suitable for quick exploratory analysis.
```

---

## Digital Elevation Model Processing

A Digital Elevation Model (DEM) represents terrain elevation as a 2D raster grid. From a DEM, we can derive slope, aspect, and hillshade.

### Generating Synthetic DEM

```python
# Generate realistic terrain using perlin-like noise
def generate_terrain(nx, ny, scale=5.0, seed=42):
    """Generate synthetic terrain using multiple octaves of noise."""
    rng = np.random.default_rng(seed)
    x = np.arange(nx) / nx * 2 * np.pi
    y = np.arange(ny) / ny * 2 * np.pi
    X, Y = np.meshgrid(x, y, indexing='ij')

    elevation = np.zeros((nx, ny))
    for octave in range(4):
        freq = 2 ** octave
        phase_x = rng.uniform(0, 2 * np.pi)
        phase_y = rng.uniform(0, 2 * np.pi)
        amp = scale / (octave + 1)
        elevation += amp * (np.sin(freq * X + phase_x) * np.cos(freq * Y + phase_y)
                           + rng.normal(0, 0.1, (nx, ny)))

    return elevation - elevation.min()  # non-negative

dem = generate_terrain(200, 200, scale=50.0)
dem = dem / dem.max() * 500  # scale to 0-500m elevation

print(f"DEM shape: {dem.shape}")
print(f"Elevation range: [{dem.min():.1f}, {dem.max():.1f}] m")
```

### Slope Calculation

Slope is the rate of change in elevation, computed from the gradient:

$$
\text{Slope} = \arctan\left(\sqrt{\left(\frac{\partial z}{\partial x}\right)^2 + \left(\frac{\partial z}{\partial y}\right)^2}\right)
$$

```python
def compute_slope(dem, cellsize=30.0):
    """Compute slope in degrees from a DEM."""
    dy, dx = np.gradient(dem, cellsize, cellsize)
    slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
    return np.rad2deg(slope_rad)

slope = compute_slope(dem, cellsize=30.0)
print(f"Slope range: [{slope.min():.1f}, {slope.max():.1f}] degrees")
print(f"Mean slope: {slope.mean():.1f} degrees")
```

### Aspect Calculation

Aspect is the compass direction of the slope:

$$
\text{Aspect} = \arctan2\left(-\frac{\partial z}{\partial y}, \frac{\partial z}{\partial x}\right)
$$

```python
def compute_aspect(dem, cellsize=30.0):
    """Compute aspect in degrees (0-360, clockwise from north)."""
    dy, dx = np.gradient(dem, cellsize, cellsize)
    aspect_rad = np.arctan2(-dy, dx)
    aspect_deg = np.rad2deg(aspect_rad)
    return (450 - aspect_deg) % 360  # convert to compass bearing

aspect = compute_aspect(dem, cellsize=30.0)
print(f"Aspect range: [{aspect.min():.1f}, {aspect.max():.1f}] degrees")
```

### Hillshade

Hillshade simulates illumination for visual interpretation:

```python
def compute_hillshade(dem, azimuth=315, altitude=45, cellsize=30.0):
    """Compute hillshade for a DEM."""
    dy, dx = np.gradient(dem, cellsize, cellsize)
    slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
    aspect_rad = np.arctan2(-dy, dx)

    azimuth_rad = np.deg2rad(360 - azimuth + 90)
    altitude_rad = np.deg2rad(altitude)

    hillshade = (np.sin(altitude_rad) * np.cos(slope_rad)
                 + np.cos(altitude_rad) * np.sin(slope_rad)
                 * np.cos(azimuth_rad - aspect_rad))
    return np.clip(hillshade, 0, 1)

hillshade = compute_hillshade(dem, azimuth=315, altitude=45)
print(f"Hillshade range: [{hillshade.min():.4f}, {hillshade.max():.4f}]")
```

```{admonition} danger
:class: danger
Real DEM processing requires careful handling of:
- **NoData values**: Mask these before computing gradients (`np.gradient` does not handle NaN properly)
- **Coordinate systems**: Slope values depend on the CRS units. Geographic coordinates (degrees) must be converted to projected (meters) before computing slope
- **Scale dependency**: Slope values vary with spatial resolution. A 30m DEM will show different slopes than a 90m DEM
```

---

## Environmental Monitoring Workflows

### Multi-index Environmental Health Assessment

Combine multiple spectral indices to create a composite environmental health score:

```python
def environmental_health_score(ndvi, ndwi, evi, lst=None):
    """Compute composite environmental health score.
    
    Score components:
    - Vegetation health: NDVI and EVI
    - Water availability: NDWI
    - Thermal stress: LST (optional)
    """
    # Normalize each component to [0, 1]
    def normalize(arr):
        return (arr - arr.min()) / (arr.max() - arr.min() + 1e-10)

    ndvi_n = normalize(ndvi)
    ndwi_n = normalize(ndwi)
    evi_n = normalize(evi)

    score = 0.4 * ndvi_n + 0.3 * evi_n + 0.3 * ndwi_n

    if lst is not None:
        lst_n = 1 - normalize(lst)  # inverted: lower LST is better
        score = 0.3 * ndvi_n + 0.2 * evi_n + 0.2 * ndwi_n + 0.3 * lst_n

    return np.clip(score, 0, 1)

# Using our synthetic data
health = environmental_health_score(ndvi, ndwi, evi)
print(f"Environmental health: mean={health.mean():.3f}, std={health.std():.3f}")

# Classify health categories
categories = np.digitize(health, bins=[0.25, 0.5, 0.75])
labels = ['Degraded', 'Stressed', 'Moderate', 'Healthy']
for cat, label in enumerate(labels):
    count = (categories == cat).sum()
    print(f"  {label}: {count} pixels ({count/categories.size*100:.1f}%)")
```

### Change Detection

Detect changes between two time periods:

```python
# Simulate two NDVI timesteps
ndvi_t1 = ndvi_ts[0]
ndvi_t2 = ndvi_ts[-1]

# Difference image
delta_ndvi = ndvi_t2 - ndvi_t1

# Threshold-based change detection
threshold = 0.15
degradation = delta_ndvi < -threshold
improvement = delta_ndvi > threshold
stable = np.abs(delta_ndvi) <= threshold

print("Change detection results:")
print(f"  Degradation: {degradation.sum()} pixels ({degradation.sum()/degradation.size*100:.1f}%)")
print(f"  Stable:      {stable.sum()} pixels ({stable.sum()/stable.size*100:.1f}%)")
print(f"  Improvement: {improvement.sum()} pixels ({improvement.sum()/improvement.size*100:.1f}%)")
```

```{admonition} tip
:class: tip
For rigorous change detection, consider:
1. **Z-score normalization**: Standardize the difference by the temporal standard deviation
2. **CUSUM**: Cumulative sum charts for detecting subtle changes
3. **BFAST**: Breaks For Additive Seasonal and Trend (dedicated R/Python package)
```

---

## Example Scientific Datasets Reference

| Dataset | Type | Resolution | Variables | Access |
|---------|------|------------|-----------|--------|
| CHIRPS | Precipitation | 0.05° (~5km), daily | Rainfall | [CHIRPS](https://www.chc.ucsb.edu/data/chirps) |
| ERA5 | Reanalysis | 0.25° (~31km), hourly | T, P, Wind, Humidity | [CDS](https://cds.climate.copernicus.eu) |
| MODIS | Satellite | 250m-1km, daily-16day | NDVI, LST, Albedo | [LP DAAC](https://lpdaac.usgs.gov) |
| Landsat | Satellite | 30m, 16-day | 11 spectral bands | [USGS EarthExplorer](https://earthexplorer.usgs.gov) |
| Sentinel-2 | Satellite | 10m-60m, 5-day | 13 spectral bands | [Copernicus Open Access Hub](https://scihub.copernicus.eu) |

```{admonition} note
:class: note
All examples in this module use synthetic data generated within the code itself. When working with real datasets, the NumPy integration typically involves:
- `rasterio.open()` for GeoTIFF files
- `xarray.open_dataset()` for NetCDF files
- `h5py.File()` for HDF5 files (MODIS format)
- `np.fromfile()` for binary files
```

---

## Common Mistakes

1. **Not checking for NoData values**: Many scientific datasets use sentinel values like -9999 or 0. Always check statistics first, and mask invalid values before processing:
   ```python
   # BAD
   ndvi = (nir - red) / (nir + red)
   
   # GOOD
   mask = (nir != -9999) & (red != -9999) & (nir + red > 0)
   ndvi = np.full_like(nir, np.nan)
   ndvi[mask] = (nir[mask] - red[mask]) / (nir[mask] + red[mask])
   ```

2. **Ignoring dtype precision**: float32 is usually sufficient for satellite data and halves memory usage compared to float64.

3. **Not handling division by zero in spectral indices**: Always add a small epsilon or use `np.where` to handle `NIR + Red = 0`.

4. **Confusing row/column ordering**: Geographic arrays typically use (lat, lon) or (row, col) order. Know your convention.

5. **Applying gradient to geographic coordinates without projection**: Slope computed from unprojected degrees is meaningless. Always reproject to a projected CRS first.

6. **Forgetting that NaN propagates**: Most NumPy operations return NaN if any input is NaN. Use `np.nanmean`, `np.nansum`, etc., or fill NaN values first.

---

## Performance Tips

- **Use `float32` for satellite imagery**: Reduces memory by 50% with minimal precision loss for reflectance data.
- **Pre-compute denominators**: When computing multiple spectral indices, cache the common denominator:
  ```python
  nir_plus_red = nir + red
  ndvi = (nir - red) / nir_plus_red
  ndwi = (green - nir) / (green + nir)  # different denominator, don't reuse
  ```
- **Use `np.where` for conditional computation**: Avoid Python loops for per-pixel thresholds:
  ```python
  ndvi_masked = np.where(nir_plus_red > 0, (nir - red) / nir_plus_red, np.nan)
  ```
- **Stack indices into a 3D array**: Processing one multi-band array is faster than multiple single-band operations:
  ```python
  indices = np.stack([ndvi, ndwi, evi, ndbi], axis=0)  # (4, H, W)
  composite = indices.mean(axis=0)
  ```
- **Use `np.einsum` for complex array operations**:
  ```python
  # Weighted sum of bands
  weights = np.array([0.2, 0.3, 0.3, 0.2])
  weighted = np.einsum('b,bhw->hw', weights, satellite_image[:4])
  ```

---

## Review Questions

1. What are the three key properties of raster data? How do they affect NumPy array operations?
2. Write the formula for NDVI and explain why it ranges from -1 to 1.
3. What is the difference between NDVI, EVI, and NDBI? When would you use each?
4. How would you compute a monthly rainfall climatology from a 30-year CHIRPS dataset?
5. What is the purpose of the `np.gradient` function in DEM processing?
6. How does the Mann-Kendall test differ from simple linear regression for trend detection?
7. Why must DEMs be in a projected CRS before computing slope?
8. How would you handle missing data (NaN values) when computing a moving window average?

---

## Summary

In this module, you learned:

- **Raster data** is fundamentally NumPy array data -- grids, bands, and CRS concepts map directly to array dimensions
- **Spectral indices** (NDVI, NDWI, EVI, NDBI) are element-wise array operations that extract environmental information from satellite imagery
- **Climate data processing** with CHIRPS, ERA5, and MODIS demonstrates multi-dimensional array manipulation
- **Time series analysis** with moving windows, anomaly detection, and trend estimation using basic array operations
- **DEM processing**: slope, aspect, and hillshade derived from elevation gradients
- **Environmental monitoring**: multi-index composite scores and change detection
- **Best practices**: handling NoData, dtype selection, geographic projection considerations

---

## Practice Exercises

**Exercise 1:** Generate a synthetic 4-band satellite image (Blue, Green, Red, NIR) with 200×200 pixels. Compute all four spectral indices (NDVI, NDWI, EVI, NDBI) and create a classification map.

**Exercise 2:** Simulate 10 years of monthly temperature data for a region. Compute the monthly climatology, identify months with anomalies > 2 standard deviations, and estimate the linear warming trend.

**Exercise 3:** Create a 300×300 synthetic DEM with multiple terrain features (mountains, valleys, plains). Compute slope, aspect, and hillshade. Identify south-facing slopes with slope > 20 degrees.

**Exercise 4:** Implement a function `ndvi_time_series(band4_stack, band3_stack)` that computes NDVI for each timestep in a multi-temporal stack. Add a cloud masking step that replaces NDVI values where either band has a value > 0.8 (cloud proxy) with NaN.

**Exercise 5:** Compute a 3-month running mean for a CHIRPS-like rainfall dataset. Compare the original and smoothed time series for a single pixel. Identify the start and end of the rainy season based on a threshold of 50 mm/month.

**Exercise 6:** Write a function `compute_env_score(ndvi, ndwi, lst, weights)` that computes a weighted environmental health score. The function should normalize each input to [0, 1], apply weights, and return the composite score.

**Exercise 7:** Create a synthetic dataset with known trends (e.g., +0.5 NDVI/year in half the pixels, -0.3 NDVI/year in the other half). Apply the trend detection function and evaluate its accuracy. Add noise and determine the minimum detectable trend magnitude.
