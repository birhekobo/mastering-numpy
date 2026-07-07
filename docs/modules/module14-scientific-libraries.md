---
title: "Module 14: Working with Scientific Libraries"
---

# Module 14: Working with Scientific Libraries

## Learning Objectives

- [ ] Create Pandas DataFrames/Series from NumPy arrays and perform vectorized operations
- [ ] Use SciPy modules: ndimage, signal, stats, optimize, integrate
- [ ] Work with xarray for labeled multidimensional arrays
- [ ] Perform geometric operations with GeoPandas on NumPy-backed data
- [ ] Read/write geospatial raster data with Rasterio
- [ ] Feed NumPy arrays into scikit-learn estimators and transformers
- [ ] Apply interoperability patterns between all these libraries
- [ ] Build example workflows combining multiple libraries

---

## NumPy as the Scientific Python Foundation

NumPy is the foundational array library upon which the entire scientific Python ecosystem is built. Every library in this module accepts NumPy arrays as input and returns NumPy arrays as output, making them seamlessly interoperable.

```python
import numpy as np
import pandas as pd
import scipy
from scipy import ndimage, signal, stats, optimize, integrate
import xarray as xr
import geopandas as gpd
import rasterio
from rasterio.transform import from_origin
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

print(f"NumPy: {np.__version__}")
print(f"Pandas: {pd.__version__}")
print(f"SciPy: {scipy.__version__}")
```

```{admonition} note
:class: note
The pattern is consistent across all libraries: NumPy arrays go in, transformed arrays come out. Each library adds specialized functionality on top of NumPy's fast C/Fortran core. Understanding NumPy is the key to using all of them effectively.
```

---

## Pandas Integration

Pandas provides labeled data structures built on NumPy arrays. A DataFrame's columns are NumPy arrays, and a Series is a labeled 1D NumPy array.

### Creating DataFrames from NumPy Arrays

```python
rng = np.random.default_rng(42)
n_samples = 1000

data = np.column_stack([
    rng.normal(0, 1, n_samples),
    rng.normal(15, 5, n_samples),
    rng.uniform(0, 360, n_samples),
    rng.exponential(5, n_samples),
])

df = pd.DataFrame(data, columns=['temp', 'precip', 'wind_dir', 'wind_speed'])
df['station'] = rng.choice(['A', 'B', 'C', 'D'], n_samples)
df['date'] = pd.date_range('2020-01-01', periods=n_samples, freq='D')

print(df.head())
print(f"DataFrame shape: {df.shape}")
print(f"Column types:\n{df.dtypes}")
```

### Vectorized Operations between NumPy and Pandas

```python
temp_np = df['temp'].values
print(f"Type of .values: {type(temp_np)}")

df['temp_celsius'] = df['temp'] * 1.0
df['temp_fahrenheit'] = df['temp'] * 9/5 + 32

df['temp_squared'] = np.square(df['temp'])
df['temp_abs'] = np.abs(df['temp'])
df['wind_speed_log'] = np.log1p(df['wind_speed'])

extreme_mask = np.abs(df['temp'].values) > 2
extreme_events = df[extreme_mask]
print(f"Extreme temperature events: {len(extreme_events)}")
```

### Groupby with NumPy Backend

```python
station_stats = df.groupby('station').agg({
    'temp': ['mean', 'std', 'min', 'max'],
    'precip': 'sum',
    'wind_speed': 'mean'
}).round(2)

print(station_stats)

grouped_means = df.groupby('station')['temp'].mean().values
print(f"Station mean temps (NumPy): {grouped_means}")
```

### Rolling Window Operations

```python
df['temp_sma_7'] = df['temp'].rolling(window=7).mean()
df['temp_expanding_mean'] = df['temp'].expanding().mean()
df['temp_rolling_std'] = df['temp'].rolling(window=30).std()

def rolling_cv(series, window=30):
    rolling_std = series.rolling(window).std()
    rolling_mean = series.rolling(window).mean()
    return (rolling_std / rolling_mean).values

df['temp_rolling_cv'] = rolling_cv(df['temp'], window=30)
print(f"Rolling CV range: [{df['temp_rolling_cv'].min():.3f}, "
      f"{df['temp_rolling_cv'].max():.3f}]")
```

```{admonition} tip
:class: tip
Access the underlying NumPy array with `.values` or `.to_numpy()`. Use `.to_numpy()` for new code as it provides more control over dtype and copy behavior. Pandas operations that apply NumPy ufuncs to Series will operate at C speed.
```

---

## SciPy Integration

SciPy builds on NumPy with specialized modules for scientific computing.

### scipy.ndimage: Multi-dimensional Image Processing

```python
from scipy import ndimage

def create_gaussian_peak(shape=(100, 100), center=(50, 50), sigma=10):
    y, x = np.ogrid[:shape[0], :shape[1]]
    return np.exp(-((x - center[1])**2 + (y - center[0])**2) / (2 * sigma**2))

image = np.zeros((200, 200))
centers = [(50, 50), (120, 80), (80, 150), (150, 130)]
for cx, cy in centers:
    image += create_gaussian_peak((200, 200), (cx, cy), sigma=15)

rng = np.random.default_rng(42)
image += rng.normal(0, 0.05, image.shape)

smoothed = ndimage.gaussian_filter(image, sigma=3)

edges_x = ndimage.sobel(image, axis=0)
edges_y = ndimage.sobel(image, axis=1)
edges_magnitude = np.hypot(edges_x, edges_y)

print(f"Original: {image.shape}, mean={image.mean():.4f}")
print(f"Smoothed: {smoothed.shape}, mean={smoothed.mean():.4f}")
print(f"Edges: {edges_magnitude.shape}, max edge={edges_magnitude.max():.4f}")

threshold = 0.5
labeled, n_features = ndimage.label(smoothed > threshold)
print(f"Connected components found: {n_features}")

slices = ndimage.find_objects(labeled)
centroids = [ndimage.center_of_mass(smoothed, labeled, i+1)
             for i in range(n_features)]
print(f"Feature centroids: {centroids[:4]}")
```

### scipy.signal: Signal Processing

```python
from scipy import signal

t = np.linspace(0, 10, 1000)
signal_clean = np.sin(2 * np.pi * 2 * t) + 0.5 * np.sin(2 * np.pi * 10 * t)
signal_noisy = signal_clean + rng.normal(0, 0.3, len(t))

sos = signal.butter(4, 8, 'low', fs=100, output='sos')
signal_filtered = signal.sosfilt(sos, signal_noisy)

shifted = np.roll(signal_clean, 50)
correlation = signal.correlate(signal_clean, shifted, mode='same')
lags = signal.correlation_lags(len(signal_clean), len(shifted), mode='same')
lag_detected = lags[np.argmax(correlation)]
print(f"Detected lag: {lag_detected} samples (expected: 50)")

peaks, properties = signal.find_peaks(signal_clean, height=0.5, distance=20)
print(f"Peaks found: {len(peaks)}")
```

### scipy.stats: Statistical Functions

```python
from scipy import stats

data_normal = rng.normal(5, 2, 1000)
data_skewed = rng.exponential(2, 1000)

descriptive = stats.describe(data_normal)
print(f"nobs={descriptive.nobs}, minmax={descriptive.minmax}, "
      f"mean={descriptive.mean:.3f}, variance={descriptive.variance:.3f}")

t_stat, p_ttest = stats.ttest_ind(data_normal, data_skewed)
print(f"t-test: t={t_stat:.4f}, p={p_ttest:.4f}")

stat_norm, p_norm = stats.normaltest(data_normal)
print(f"Normality: stat={stat_norm:.4f}, p={p_norm:.4f}")

params = stats.norm.fit(data_normal)
print(f"Fitted normal: mean={params[0]:.3f}, std={params[1]:.3f}")

ks_stat, ks_p = stats.kstest(data_normal, 'norm', args=params)
print(f"KS test: stat={ks_stat:.4f}, p={ks_p:.4f}")

groups = [rng.normal(5, 1, 50) for _ in range(3)]
f_stat, f_p = stats.f_oneway(*groups)
print(f"ANOVA: F={f_stat:.4f}, p={f_p:.4f}")
```

### scipy.optimize: Optimization

```python
from scipy import optimize

def rosenbrock(x):
    return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2

result = optimize.minimize(rosenbrock, x0=[0, 0], method='L-BFGS-B')
print(f"Rosenbrock: x={result.x.round(4)}, f(x)={result.fun:.6f}")

x_fit = np.linspace(0, 5, 100)
y_true = 3.0 * np.exp(-0.5 * x_fit) + 1.0
y_noisy = y_true + rng.normal(0, 0.2, len(x_fit))

def exp_model(x, a, b, c):
    return a * np.exp(-b * x) + c

popt, pcov = optimize.curve_fit(exp_model, x_fit, y_noisy, p0=[2, 0.5, 0])
print(f"Fitted: a={popt[0]:.3f}, b={popt[1]:.3f}, c={popt[2]:.3f}")
print(f"True:   a=3.0, b=0.5, c=1.0")
```

### scipy.integrate: Numerical Integration

```python
from scipy import integrate

def integrand(x):
    return np.sin(x) * np.exp(-x/5)

result, error = integrate.quad(integrand, 0, 10)
print(f"Integral = {result:.6f} +/- {error:.2e}")

def integrand_2d(y, x):
    return np.sin(x) * np.cos(y)

result_2d, error_2d = integrate.dblquad(integrand_2d, 0, np.pi,
                                         lambda x: 0, lambda x: np.pi)
print(f"Double integral = {result_2d:.6f}")

def lorenz(t, state, sigma=10, rho=28, beta=8/3):
    x, y, z = state
    return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]

sol = integrate.solve_ivp(lorenz, [0, 40], [1, 1, 1],
                          method='RK45', dense_output=True)
print(f"Lorenz ODE: shape={sol.y.shape}, time points={len(sol.t)}")
```

```{admonition} note
:class: note
SciPy's modules return NumPy arrays in all cases. Whether you're filtering an image, fitting a distribution, or solving an ODE, the result is always a NumPy array or a tuple containing them. This makes chaining operations across SciPy modules seamless.
```

---

## xarray Integration

xarray extends NumPy with labeled dimensions and coordinates, making multidimensional data self-describing.

### Creating DataArray and Dataset

```python
import xarray as xr

times = pd.date_range('2020-01-01', periods=365, freq='D')
lats = np.linspace(-90, 90, 50)
lons = np.linspace(-180, 180, 100)

temp_data = 15 - 20 * np.abs(lats[:, np.newaxis]) / 90
temp_data = (temp_data[:, np.newaxis, :]
             + 10 * np.sin(2 * np.pi * times.dayofyear.values / 365)[np.newaxis, :, np.newaxis])
temp_data += rng.normal(0, 1, (50, 365, 100))

da_temp = xr.DataArray(
    temp_data,
    dims=['latitude', 'time', 'longitude'],
    coords={
        'latitude': lats,
        'longitude': lons,
        'time': times,
    },
    name='temperature',
    attrs={'units': 'degC', 'long_name': 'Near-surface temperature'}
)

print(da_temp)
print(f"DataArray shape: {da_temp.shape}")
```

### Operations on Labeled Dimensions

```python
temps_july = da_temp.sel(time=slice('2020-07-01', '2020-07-31'))
temps_equator = da_temp.sel(latitude=0, method='nearest')

global_mean = da_temp.mean(dim=['latitude', 'longitude'])
zonal_mean = da_temp.mean(dim=['longitude'])
seasonal_mean = da_temp.groupby('time.season').mean()

print(f"Global mean temperature: {global_mean.mean().values:.2f} degC")
print(f"Zonal mean shape: {zonal_mean.shape}")
print(f"Seasonal means:\n{seasonal_mean}")

da_temp_kelvin = da_temp + 273.15
da_temp_anomaly = da_temp - da_temp.mean(dim='time')
```

### Converting between NumPy and xarray

```python
temp_numpy = da_temp.values
lats_numpy = da_temp.latitude.values
print(f"NumPy array shape: {temp_numpy.shape}")

np_array = np.random.randn(10, 20, 30)
da = xr.DataArray(
    np_array,
    dims=['x', 'y', 'z'],
    coords={'x': np.arange(10), 'y': np.arange(20), 'z': np.arange(30)}
)

rolling_mean_xr = da_temp.rolling(time=7).mean()
anomaly_xr = da_temp - da_temp.mean(dim='time')
```

```{admonition} tip
:class: tip
xarray is the standard for working with NetCDF data in climate science. A typical workflow:
1. `xr.open_dataset('era5.nc')` loads the data
2. `ds.temperature.sel(time='2020-01-01')` selects subsets
3. `ds.mean(dim='time')` computes climatologies
4. `.values` extracts NumPy arrays for custom computation
```

---

## GeoPandas Integration

GeoPandas extends Pandas with geometry operations, backed by NumPy arrays under the hood.

```python
import shapely.geometry as geom

n_stations = 50
lons_stations = rng.uniform(-180, 180, n_stations)
lats_stations = rng.uniform(-90, 90, n_stations)
temps_stations = rng.normal(15, 10, n_stations)

gdf = gpd.GeoDataFrame({
    'station_id': range(n_stations),
    'temperature': temps_stations,
    'elevation': rng.uniform(0, 4000, n_stations),
    'geometry': [geom.Point(lon, lat)
                 for lon, lat in zip(lons_stations, lats_stations)]
}, crs='EPSG:4326')

print(gdf.head())
print(f"GeoDataFrame shape: {gdf.shape}")

coords = np.array([(p.x, p.y) for p in gdf.geometry])
print(f"Coordinate array shape: {coords.shape}")

gdf['temp_normalized'] = (gdf['temperature'] - gdf['temperature'].mean()) / gdf['temperature'].std()
gdf['buffer_100km'] = gdf.geometry.buffer(1)
```

---

## Rasterio Integration

Rasterio provides read/write access to geospatial raster formats (GeoTIFF, etc.) with NumPy arrays.

```python
import rasterio
from rasterio.transform import from_origin

dem_data = np.random.default_rng(42).random((100, 100)).astype(np.float32)
dem_data = dem_data * 500

transform = from_origin(west=30.0, north=-10.0, xsize=0.05, ysize=0.05)

profile = {
    'driver': 'GTiff', 'height': 100, 'width': 100, 'count': 1,
    'dtype': dem_data.dtype, 'crs': 'EPSG:4326', 'transform': transform,
}

output_path = 'synthetic_dem.tif'
with rasterio.open(output_path, 'w', **profile) as dst:
    dst.write(dem_data, 1)

with rasterio.open(output_path) as src:
    dem_loaded = src.read(1)
    metadata = src.meta

print(f"Loaded DEM shape: {dem_loaded.shape}")
print(f"CRS: {metadata['crs']}")

dem_slope = np.gradient(dem_loaded, 0.05, 0.05)
print(f"Slope range: [{dem_slope[0].min():.2f}, {dem_slope[0].max():.2f}]")

import os; os.remove(output_path)
```

```{admonition} warning
:class: warning
Rasterio reads data as NumPy arrays with shape (bands, height, width). Always check the band order. When writing GeoTIFFs, ensure dtypes match between your array and the profile. Rasterio does not automatically cast dtypes.
```

---

## Scikit-learn Integration

scikit-learn accepts NumPy arrays as input and returns NumPy arrays as output.

### Data Processing Pipeline

```python
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.decomposition import PCA

rng_sk = np.random.default_rng(42)
X_sk = np.column_stack([
    rng_sk.normal(0, 1, 2000),
    rng_sk.normal(5, 2, 2000),
    rng_sk.uniform(0, 10, 2000),
    rng_sk.choice([0, 1, 2], 2000),
])
y_sk = 3 * X_sk[:, 0] + 0.5 * X_sk[:, 1] - 2 * X_sk[:, 2] + rng_sk.normal(0, 1, 2000)

X_train, X_test, y_train, y_test = train_test_split(X_sk, y_sk, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Linear Regression: MSE={mse:.4f}, R2={r2:.4f}")
print(f"Coefficients: {model.coef_}")

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_train_s)
print(f"PCA explained variance: {pca.explained_variance_ratio_}")
```

### Custom Transformers with NumPy

```python
from sklearn.base import BaseEstimator, TransformerMixin

class BandMathTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, index='ndvi'):
        self.index = index
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        nir, red = X[..., 3], X[..., 2]
        denom = nir + red
        denom = np.where(denom == 0, 1e-10, denom)
        if self.index == 'ndvi':
            return ((nir - red) / denom).reshape(-1, 1)
        return X
```

---

## Interoperability Patterns

### Pattern: NumPy -> xarray -> SciPy

```python
np_data = np.random.randn(50, 100, 200)
da = xr.DataArray(
    np_data,
    dims=['time', 'lat', 'lon'],
    coords={'time': np.arange(50), 'lat': np.linspace(-90, 90, 100),
            'lon': np.linspace(-180, 180, 200)}
)

detrended = xr.apply_ufunc(
    signal.detrend, da,
    input_core_dims=[['time']],
    kwargs={'axis': -1}
)
result_np = detrended.values
print(f"Detrended shape: {result_np.shape}")
```

### Pattern: Rasterio -> NumPy -> scikit-learn

```python
with rasterio.open(output_path, 'w', **profile) as dst:
    dst.write(dem_data, 1)

with rasterio.open(output_path) as src:
    raster_array = src.read(1)

feature_matrix = np.column_stack([
    raster_array.ravel(),
    np.gradient(raster_array)[0].ravel(),
    np.gradient(raster_array)[1].ravel(),
])

scaler = StandardScaler()
features_scaled = scaler.fit_transform(feature_matrix)
pca = PCA(n_components=3)
features_pca = pca.fit_transform(features_scaled)
print(f"PCA components: {pca.explained_variance_ratio_}")
os.remove(output_path)
```

### Pattern: Pandas -> NumPy -> GeoPandas

```python
df_geo = pd.DataFrame({
    'station': [f'S{i}' for i in range(100)],
    'temp': rng.normal(20, 5, 100),
    'precip': rng.exponential(3, 100),
    'lat': rng.uniform(-30, 30, 100),
    'lon': rng.uniform(-120, 120, 100),
})

temp_array = df_geo['temp'].values
precip_array = df_geo['precip'].values
aridity = temp_array / (precip_array + 0.1)

gdf = gpd.GeoDataFrame(
    df_geo.assign(aridity=aridity),
    geometry=gpd.points_from_xy(df_geo['lon'], df_geo['lat']),
    crs='EPSG:4326'
)

north = gdf[gdf.geometry.y > 0]
south = gdf[gdf.geometry.y <= 0]
print(f"North temp mean: {north['temp'].mean():.1f}")
print(f"South temp mean: {south['temp'].mean():.1f}")
```

---

## Common Mistakes

1. **Assuming Pandas `.values` returns a copy**: It returns a view when possible. Use `.to_numpy(copy=True)` to guarantee a copy.
2. **Forgetting xarray dimension order**: xarray uses (time, level, lat, lon) by convention. Always check `da.dims` before operating.
3. **SciPy functions mutating input arrays**: Functions like `signal.detrend` modify the input in-place by default.
4. **Not closing Rasterio files**: Always use `with rasterio.open(...) as src:` context managers.
5. **Mixing row-major and column-major**: Rasterio uses row-major. NumPy and scikit-learn use column-major for feature matrices.
6. **Ignoring CRS**: When combining GeoPandas and Rasterio data, always ensure matching CRS.
7. **Overlooking chunking**: Use `xr.open_dataset(..., chunks={})` for Dask-backed lazy loading.

---

## Performance Tips

- Use `.to_numpy()` over `.values` for safer Pandas to NumPy conversion
- Chain xarray operations lazily, call `.compute()` once at the end
- Prefer `scipy.ndimage` over manual loops for 10-100x speedup
- Set `n_jobs=-1` in scikit-learn for parallel processing
- Use `pd.read_csv(..., engine='pyarrow')` for faster I/O

---

## Review Questions

1. How do you convert a Pandas Series to a NumPy array?
2. What is the difference between `scipy.ndimage.gaussian_filter` and `np.convolve`?
3. How does xarray's labeled indexing differ from NumPy's integer-based indexing?
4. When reading a GeoTIFF with Rasterio, what shape does the array have?
5. Why is `fit_transform` used on training data but only `transform` on test data?
6. Describe a workflow using Pandas, NumPy, xarray, and scikit-learn together.

---

## Summary

In this module, you learned:

- **Pandas integration**: DataFrames built on NumPy arrays, vectorized operations
- **SciPy modules**: ndimage, signal, stats, optimize, integrate
- **xarray**: Labeled multidimensional arrays and dimension-aware operations
- **GeoPandas**: Geometric operations on NumPy-backed data
- **Rasterio**: Geospatial raster I/O with NumPy arrays
- **scikit-learn**: NumPy arrays as the universal ML data format
- **Interoperability patterns**: Seamless cross-library workflows

---

## Practice Exercises

**Exercise 1:** Create a Pandas DataFrame with 1000 rows of synthetic weather data. Convert to NumPy, compute z-scores, and add the results back as new columns.

**Exercise 2:** Use `scipy.ndimage` to apply a median filter to a synthetic image with salt-and-pepper noise. Compare with a Gaussian filter.

**Exercise 3:** Use `scipy.optimize.curve_fit` to fit $y(t) = A sin(2 pi f t + phi) + bt + c$ to synthetic data.

**Exercise 4:** Create an xarray Dataset with temperature and precipitation. Compute their correlation and extract as a NumPy array.

**Exercise 5:** Read a synthetic DEM (created with Rasterio), extract slope and aspect with NumPy, and create a scikit-learn feature matrix.

**Exercise 6:** Build a pipeline: generate synthetic satellite data with NumPy, add labels with xarray, smooth with SciPy, write to GeoTIFF, and compute zonal statistics with GeoPandas.
