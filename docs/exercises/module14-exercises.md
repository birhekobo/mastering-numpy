# Module 14: NumPy in the Ecosystem — Exercises

## Exercise 1: NumPy ↔ Pandas Series
Convert a NumPy array `arr = np.array([10, 20, 30, 40, 50])` to a pandas Series. Then convert it back to a NumPy array.

```{admonition} Tip
:class: tip
`pd.Series(arr)` then `.to_numpy()` or `.values`.
```

**Expected output:**
```
Series:
0    10
1    20
2    30
3    40
4    50
dtype: int64
Back to array: [10 20 30 40 50]
```

## Exercise 2: NumPy ↔ Pandas DataFrame
Create a 2-D NumPy array of shape `(5, 3)` with column names `['A', 'B', 'C']` and convert it to a DataFrame. Then extract column `'B'` as a NumPy array.

```{admonition} Tip
:class: tip
`pd.DataFrame(arr, columns=['A', 'B', 'C'])`; `df['B'].to_numpy()`.
```

**Expected output:**
```
DataFrame:
   A  B  C
0  ... ...
...
Column B as array: [...]
```

## Exercise 3: SciPy — Sparse Matrix
Create a dense 2-D array with mostly zeros: `arr = np.zeros((10, 10)); arr[0, 0] = 1; arr[5, 3] = 2; arr[9, 9] = 3`. Convert to a SciPy CSR sparse matrix and back.

```{admonition} Tip
:class: tip
`from scipy.sparse import csr_matrix`; then `sparse = csr_matrix(arr)`; `dense = sparse.toarray()`.
```

**Expected output:**
```
Sparse matrix shape: (10, 10)
Non-zero elements: 3
Dense match: True
```

## Exercise 4: SciPy — Distance Matrix
Given `points = np.random.rand(10, 2)`, compute the pairwise Euclidean distance matrix using `scipy.spatial.distance.pdist` and `squareform`.

```{admonition} Tip
:class: tip
`from scipy.spatial.distance import pdist, squareform`; `pdist(points)` returns condensed distances; `squareform(...)` expands to full matrix.
```

**Expected output:**
```
Full distance matrix shape: (10, 10)
Distance from point 0 to point 0: 0.0
Distance from point 0 to point 1: 0.45
```

## Exercise 5: SciPy — Interpolation
Given sparse data points `x = np.array([0, 1, 2, 3, 4])` and `y = np.array([0, 1, 4, 9, 16])`, use `scipy.interpolate.interp1d` to interpolate values at `x_new = np.array([0.5, 1.5, 2.5, 3.5])`.

```{admonition} Tip
:class: tip
`from scipy.interpolate import interp1d`; `f = interp1d(x, y, kind='linear')`; then `f(x_new)`.
```

**Expected output:**
```
Interpolated: [0.5 2.5 6.5 12.5]
```

## Exercise 6: xarray — DataArray from NumPy
Create an xarray DataArray from a 3x4 NumPy array with named dimensions `('lat', 'lon')` and coordinates `lat=[10, 20, 30]`, `lon=[100, 110, 120, 130]`.

```{admonition} Tip
:class: tip
`import xarray as xr`; `xr.DataArray(arr, dims=['lat', 'lon'], coords={'lat': [10,20,30], 'lon': [100,110,120,130]})`.
```

**Expected output:**
```
<xarray.DataArray (lat: 3, lon: 4)>
Coordinates:
  * lat      (lat) int64 10 20 30
  * lon      (lon) int64 100 110 120 130
```

## Exercise 7: xarray — Select and Compute
Given the DataArray from Exercise 6, select the value at `lat=20, lon=120` and compute the mean along the `lon` dimension.

```{admonition} Tip
:class: tip
`.sel(lat=20, lon=120)` and `.mean(dim='lon')`.
```

**Expected output (values will vary):**
```
Value at (20, 120): 0.654
Mean across longitude at each latitude:
[0.45, 0.52, 0.61]
```

## Exercise 8: rasterio — Understanding GeoTIFF Metadata
Given a GeoTIFF with shape `(1000, 1000)` and transform `(30.0, 0.0, 500000.0, 0.0, -30.0, 4640000.0)`, compute the geographic extent (min_x, max_x, min_y, max_y).

```{admonition} Tip
:class: tip
Use `rasterio.transform.xy` or manually: `min_x = transform[2]`; `max_x = transform[2] + transform[0] * width`; `min_y = transform[5] + transform[4] * height`; `max_y = transform[5]`.
```

**Expected output:**
```
Extent: (500000, 530000, 4610000, 4640000)
Width in meters: 30000
Height in meters: 30000
```

## Exercise 9: rasterio — Reading Bands
Simulate reading a 3-band GeoTIFF: create a 3-D array `data = np.random.rand(3, 100, 100)`. Extract the red band (index 0) and compute its statistics.

```{admonition} Tip
:class: tip
`red = data[0]`; compute `red.mean()`, `red.std()`, `red.min()`, `red.max()`.
```

**Expected output:**
```
Red band shape: (100, 100)
Red band mean: 0.50
Red band std: 0.29
Red band range: [0.001, 0.999]
```

## Exercise 10: Challenge — Multi-library Pipeline
Combine NumPy, SciPy, and matplotlib: generate a 2D Gaussian field using NumPy, smooth it with a SciPy Gaussian filter (`scipy.ndimage.gaussian_filter`), and compute the histogram of the smoothed field using NumPy.

```{admonition} Tip
:class: tip
Create grid: `x, y = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200))`; `z = np.exp(-(x**2 + y**2))`; then `from scipy.ndimage import gaussian_filter`; `z_smooth = gaussian_filter(z, sigma=1)`; histogram with `np.histogram`.
```

**Expected output:**
```
Field shape: (200, 200)
Smoothed field shape: (200, 200)
Histogram bins: 50
Values range: [0.0, 1.0]
```
