# Module 15: Capstone Project — Exercises

## Exercise 1: Project Scope Definition
List 3 potential remote sensing projects that use NumPy. For each, describe:
- The input data (shape, dtype, source)
- The main NumPy operations needed
- The expected output

```{admonition} Tip
:class: tip
Think about NDVI analysis, land cover classification, time-series change detection, DEM analysis, or image fusion.
```

**Expected output:**
```
Project 1: NDVI Time Series
  Input: 20 Landsat images, shape (20, 1000, 1000), dtype=uint16
  Operations: band math, masking, statistics, anomaly detection
  Output: mean NDVI map, trend map

Project 2: Land Cover Classification
  Input: 6-band image, shape (1000, 1000, 6), dtype=float32
  Operations: feature scaling, clustering (k-means), confusion matrix
  Output: classified map, accuracy report

Project 3: DEM Slope Analysis
  Input: DEM file, shape (2000, 2000), dtype=float32
  Operations: gradient, arctan, histogram, watershed segmentation
  Output: slope map, aspect map, drainage network
```

## Exercise 2: Data Pipeline Design
Design a data pipeline for processing a stack of 50 satellite images. Write a NumPy-based pseudocode that includes:
- Loading images into a 3-D array `(50, H, W)`
- Cloud masking
- Computing the median composite
- Normalizing to [0, 1]

```{admonition} Tip
:class: tip
Use `np.stack()` to combine images, `np.median(axis=0)` for composite, min-max scaling.
```

**Expected output (pseudocode):**
```
1. Load images into list → stack into array of shape (50, H, W)
2. Create cloud mask using threshold: mask = stack > 0.8
3. Set masked pixels to NaN: stack[mask] = np.nan
4. Compute median composite: composite = np.nanmedian(stack, axis=0)
5. Normalize: norm = (composite - composite.min()) / (composite.max() - composite.min())
```

## Exercise 3: Performance Budget Estimation
For a 1000x1000x3 image (uint16), calculate:
- Total memory in MB
- Time estimate for computing NDVI (assuming 10 ms per million pixels)
- Memory reduction if converted to float32

```{admonition} Tip
:class: tip
Memory = `shape[0] * shape[1] * shape[2] * dtype.itemsize / (1024**2)`.
```

**Expected output:**
```
Image size: 1000 x 1000 x 3
dtype: uint16 → 2 bytes per pixel
Total memory: 5.72 MB
NDVI compute time: ~30 ms
float32 memory: 11.44 MB (increase)
```

## Exercise 4: Modular Function Design
Write a NumPy function template `landsat_ndvi(nir_band, red_band)` that:
- Validates input shapes match
- Handles division by zero
- Returns NDVI array with values in [-1, 1]

```{admonition} Tip
:class: tip
Use `np.seterr(divide='ignore', invalid='ignore')` or add epsilon.
```

**Expected output:**
```python
def landsat_ndvi(nir, red):
    assert nir.shape == red.shape, "Shapes must match"
    ndvi = (nir.astype(float) - red.astype(float)) / (nir + red + 1e-10)
    return np.clip(ndvi, -1, 1)
```

## Exercise 5: Test Case Design
Write 5 test cases for the `landsat_ndvi` function from Exercise 4:
1. All vegetation (NIR high, Red low)
2. All bare soil (NIR ≈ Red)
3. All water (NIR low, Red low)
4. Invalid shapes (should raise error)
5. Single pixel

```{admonition} Tip
:class: tip
Create small test arrays using `np.array()`. For example, all vegetation: `nir = np.array([0.5])`, `red = np.array([0.05])` → NDVI ≈ 0.82.
```

**Expected output:**
```
Test 1 — Vegetation: NDVI ≈ 0.82 → Pass
Test 2 — Bare soil: NDVI ≈ 0.0 → Pass
Test 3 — Water: NDVI ≈ -0.2 → Pass
Test 4 — Shape mismatch: AssertionError → Pass
Test 5 — Single pixel: NDVI = 0.5 → Pass
```

## Exercise 6: Capstone Step-by-Step Planning
Given a capstone project "Monitoring Urban Growth Using Landsat NDVI (2010-2020)", outline 5 implementation steps. For each step, specify the NumPy functions needed.

```{admonition} Tip
:class: tip
Break down: data loading → preprocessing → NDVI computation → trend analysis → visualization.
```

**Expected output:**
```
Step 1: Data Acquisition & Loading
  NumPy functions: np.load, np.memmap, np.stack
Step 2: Preprocessing & Cloud Masking
  NumPy functions: boolean indexing, np.where, np.nan
Step 3: NDVI Computation
  NumPy functions: element-wise arithmetic, np.clip
Step 4: Trend Analysis (per-pixel linear regression)
  NumPy functions: np.linalg.lstsq, np.cumsum, np.polyfit
Step 5: Change Detection & Visualization
  NumPy functions: np.histogram, np.percentile, np.diff
```

## Exercise 7: Error Handling Strategies
Given a noisy dataset with missing values (`np.nan`), infinite values (`np.inf`), and out-of-range values, write NumPy code to:
1. Count NaN and inf values
2. Replace NaN with the column mean
3. Replace inf with the column max
4. Clip outliers beyond 3 standard deviations

```{admonition} Tip
:class: tip
Use `np.isnan()`, `np.isinf()`, `np.nanmean()`, `np.nanmax()`, `np.clip()`.
```

**Expected output:**
```
NaN count: 23
Inf count: 5
After cleaning: shape preserved, no NaN, no Inf
Clipped 12 outliers
```

## Exercise 8: Data Export Plan
Given the final output of the capstone project — a 1000x1000 float32 NDVI composite — describe how to:
1. Save as a binary NumPy file (.npy)
2. Save as CSV (first 10 rows only)
3. Save as a GeoTIFF with georeferencing (conceptual)

```{admonition} Tip
:class: tip
`np.save()`, `np.savetxt()`, and `rasterio.open()` for GeoTIFF.
```

**Expected output:**
```
1. np.save('ndvi_composite.npy', ndvi)
   File size: 4 MB
2. np.savetxt('ndvi_sample.csv', ndvi[:10], delimiter=',')
3. With rasterio: profile.update(driver='GTiff', dtype='float32', count=1)
   rasterio.open('ndvi.tif', 'w', **profile).write(ndvi, 1)
```

## Exercise 9: Reproducibility Checklist
List 5 practices to ensure reproducibility in a NumPy-based remote sensing project.

```{admonition} Tip
:class: tip
Think about seeds, version control, documentation, file organization, and parameter files.
```

**Expected output:**
```
1. Set np.random.seed(42) for all random operations
2. Save all preprocessing parameters (thresholds, window sizes) in a config dict
3. Use np.save/np.load for intermediate results to enable checkpointing
4. Record NumPy version and platform in the project README
5. Use relative paths and a consistent directory structure (data/, src/, outputs/)
```

## Exercise 10: Challenge — Capstone Mini-Implementation
Implement a complete mini-pipeline that:
1. Creates a synthetic 10-year monthly NDVI dataset: `ndvi_stack = np.random.rand(120, 100, 100) * 0.6 + 0.2`
2. Adds seasonal pattern: `ndvi_stack[t] += 0.15 * np.sin(2 * np.pi * t / 12)`
3. Computes the annual mean NDVI for each year (group every 12 months)
4. Detects pixels with a significant positive trend (using `np.polyfit` on the annual means)
5. Counts pixels where trend > 0.01 per year

```{admonition} Tip
:class: tip
Reshape to `(10, 12, 100, 100)` for annual grouping. Use `np.polyfit` on the time axis `np.arange(10)`.
```

**Expected output (approximate):**
```
Annual means shape: (10, 100, 100)
Mean NDVI year 1: 0.52
Mean NDVI year 10: 0.58
Pixels with positive trend (>0.01/yr): 3245
```
