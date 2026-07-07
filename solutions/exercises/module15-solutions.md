# Module 15: Capstone Project — Solutions

## Exercise 1: Project Scope Definition
```python
projects = [
    {
        "name": "NDVI Time Series",
        "input": "20 Landsat images, shape (20, 1000, 1000), dtype=uint16",
        "operations": "band math, masking, statistics, anomaly detection",
        "output": "mean NDVI map, trend map"
    },
    {
        "name": "Land Cover Classification",
        "input": "6-band image, shape (1000, 1000, 6), dtype=float32",
        "operations": "feature scaling, clustering, confusion matrix",
        "output": "classified map, accuracy report"
    },
    {
        "name": "DEM Slope Analysis",
        "input": "DEM file, shape (2000, 2000), dtype=float32",
        "operations": "gradient, arctan, histogram, watershed",
        "output": "slope map, aspect map, drainage network"
    }
]
for p in projects:
    print(f"{p['name']}: {p['output']}")
```

## Exercise 2: Data Pipeline Design
```python
stack = np.stack([np.random.rand(100, 100) for _ in range(50)])
mask = stack > 0.8; stack[mask] = np.nan
composite = np.nanmedian(stack, axis=0)
norm = (composite - composite.min()) / (composite.max() - composite.min())
print(f"Pipeline output shape: {norm.shape}, range: [{norm.min():.2f}, {norm.max():.2f}]")
```

## Exercise 3: Performance Budget Estimation
```python
shape = (1000, 1000, 3); dtype = np.dtype(np.uint16)
mem_mb = shape[0] * shape[1] * shape[2] * dtype.itemsize / 1024**2
print(f"Memory (uint16): {mem_mb:.2f} MB")
print(f"NDVI compute time: ~30 ms (3M pixels * 10 ms/M)")
print(f"Memory (float32): {mem_mb * 2:.2f} MB (increase)")
```

## Exercise 4: Modular Function Design
```python
def landsat_ndvi(nir, red):
    assert nir.shape == red.shape, "Shapes must match"
    ndvi = (nir.astype(float) - red.astype(float)) / (nir + red + 1e-10)
    return np.clip(ndvi, -1, 1)
```

## Exercise 5: Test Case Design
```python
def test_landsat_ndvi():
    assert np.isclose(landsat_ndvi(np.array([0.5]), np.array([0.05])), 0.818, atol=0.01)
    assert np.isclose(landsat_ndvi(np.array([0.2]), np.array([0.2])), 0.0, atol=0.01)
    assert np.isclose(landsat_ndvi(np.array([0.05]), np.array([0.08])), -0.231, atol=0.01)
    try: landsat_ndvi(np.array([0.5]), np.array([0.1, 0.2]))
    except AssertionError: print("Test 4 — Shape mismatch: Pass")
    assert np.isclose(landsat_ndvi(np.array([0.6]), np.array([0.2])), 0.5, atol=0.01)
    print("All tests passed!")
test_landsat_ndvi()
```

## Exercise 6: Capstone Planning
- Step 1: `np.load, np.memmap, np.stack`
- Step 2: boolean indexing, `np.where`, `np.nan`
- Step 3: element-wise arithmetic, `np.clip`
- Step 4: `np.linalg.lstsq`, `np.polyfit`
- Step 5: `np.histogram`, `np.percentile`, `np.diff`

## Exercise 7: Error Handling
```python
data = np.random.rand(100, 5); data[0, 0] = np.nan; data[1, 1] = np.inf
print(f"NaN count: {np.isnan(data).sum()}, Inf count: {np.isinf(data).sum()}")
col_mean = np.nanmean(data, axis=0)
data = np.where(np.isnan(data), col_mean, data)
data = np.where(np.isinf(data), np.nanmax(data), data)
mean, std = np.nanmean(data), np.nanstd(data)
clipped = np.clip(data, mean - 3*std, mean + 3*std)
print(f"Clipped {np.sum(data != clipped)} outliers")
```

## Exercise 8: Data Export Plan
```python
ndvi = np.random.rand(1000, 1000).astype(np.float32)
np.save('ndvi_composite.npy', ndvi)
np.savetxt('ndvi_sample.csv', ndvi[:10], delimiter=',')
print("1. np.save → 4 MB binary file")
print("2. np.savetxt → CSV (first 10 rows)")
print("3. rasterio: profile.update(driver='GTiff', dtype='float32', count=1)")
```

## Exercise 9: Reproducibility Checklist
Set seed, save parameters in config dict, use np.save/np.load for checkpointing, record versions, use consistent directory structure.

## Exercise 10: Challenge — Capstone Mini-Implementation
```python
np.random.seed(42)
ndvi_stack = np.random.rand(120, 100, 100) * 0.6 + 0.2
t = np.arange(120); ndvi_stack += 0.15 * np.sin(2 * np.pi * t / 12)[:, None, None]
annual = ndvi_stack.reshape(10, 12, 100, 100).mean(axis=1)
trend_map = np.zeros((100, 100))
for i in range(100):
    for j in range(100):
        trend_map[i, j] = np.polyfit(np.arange(10), annual[:, i, j], 1)[0]
print(f"Pixels with positive trend (>0.01/yr): {(trend_map > 0.01).sum()}")
```
