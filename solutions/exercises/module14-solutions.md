# Module 14: NumPy in the Ecosystem — Solutions

## Exercise 1: NumPy ↔ Pandas Series
```python
import pandas as pd
arr = np.array([10, 20, 30, 40, 50])
series = pd.Series(arr)
print("Series:\n", series)
print("Back to array:", series.to_numpy())
```

## Exercise 2: NumPy ↔ Pandas DataFrame
```python
arr = np.random.rand(5, 3)
df = pd.DataFrame(arr, columns=['A', 'B', 'C'])
print("DataFrame:\n", df)
print("Column B as array:", df['B'].to_numpy())
```

## Exercise 3: SciPy — Sparse Matrix
```python
from scipy.sparse import csr_matrix
arr = np.zeros((10, 10)); arr[0, 0] = 1; arr[5, 3] = 2; arr[9, 9] = 3
sparse = csr_matrix(arr)
print(f"Non-zero elements: {sparse.nnz}")
print("Dense match:", np.allclose(arr, sparse.toarray()))
```

## Exercise 4: SciPy — Distance Matrix
```python
from scipy.spatial.distance import pdist, squareform
np.random.seed(42)
pts = np.random.rand(10, 2)
dmat = squareform(pdist(pts))
print(f"Shape: {dmat.shape}")
print(f"Distance (0,0): {dmat[0,0]:.1f}, (0,1): {dmat[0,1]:.2f}")
```

## Exercise 5: SciPy — Interpolation
```python
from scipy.interpolate import interp1d
x = np.array([0, 1, 2, 3, 4]); y = np.array([0, 1, 4, 9, 16])
f = interp1d(x, y, kind='linear')
print("Interpolated:", f(np.array([0.5, 1.5, 2.5, 3.5])))
```

## Exercise 6: xarray — DataArray from NumPy
```python
import xarray as xr
arr = np.random.rand(3, 4)
da = xr.DataArray(arr, dims=['lat', 'lon'], coords={'lat': [10, 20, 30], 'lon': [100, 110, 120, 130]})
print(da)
```

## Exercise 7: xarray — Select and Compute
```python
val = da.sel(lat=20, lon=120)
print(f"Value at (20, 120): {val.values:.3f}")
print("Mean across longitude:", da.mean(dim='lon').values)
```

## Exercise 8: rasterio — GeoTIFF Metadata
```python
transform = (30.0, 0.0, 500000.0, 0.0, -30.0, 4640000.0)
width, height = 1000, 1000
min_x = transform[2]; max_x = transform[2] + transform[0] * width
max_y = transform[5]; min_y = transform[5] + transform[4] * height
print(f"Extent: ({min_x:.0f}, {max_x:.0f}, {min_y:.0f}, {max_y:.0f})")
print(f"Width: {max_x - min_x:.0f}m, Height: {max_y - min_y:.0f}m")
```

## Exercise 9: rasterio — Reading Bands
```python
np.random.seed(42)
data = np.random.rand(3, 100, 100); red = data[0]
print(f"Red band mean: {red.mean():.2f}, std: {red.std():.2f}")
print(f"Red band range: [{red.min():.3f}, {red.max():.3f}]")
```

## Exercise 10: Challenge — Multi-library Pipeline
```python
from scipy.ndimage import gaussian_filter
x = y = np.linspace(-3, 3, 200)
X, Y = np.meshgrid(x, y); Z = np.exp(-(X**2 + Y**2))
Z_smooth = gaussian_filter(Z, sigma=1)
counts, edges = np.histogram(Z_smooth, bins=50)
print(f"Field shape: {Z.shape}, Smoothed: {Z_smooth.shape}")
print(f"Values range: [{Z_smooth.min():.1f}, {Z_smooth.max():.1f}]")
```
