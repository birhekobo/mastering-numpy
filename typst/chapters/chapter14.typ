#import "../macros.typ": code-block

== NumPy and pandas
pandas Series and DataFrames use NumPy arrays internally:
```python
import pandas as pd
series = pd.Series(np.array([10, 20, 30]))
df = pd.DataFrame(np.random.randn(5, 3), columns=['A', 'B', 'C'])
back_to_array = df['A'].to_numpy()
```

== NumPy and SciPy
SciPy extends NumPy with advanced algorithms:
```python
from scipy import linalg, signal, ndimage, stats
# Sparse matrices
from scipy.sparse import csr_matrix
# Interpolation
from scipy.interpolate import interp1d
# Distance matrices
from scipy.spatial.distance import pdist, squareform
```

== NumPy and scikit-image
Images are NumPy arrays:
```python
from skimage import io, filters, measure
img = io.imread('image.tif')
edges = filters.sobel(img)
contours = measure.find_contours(img, level=0.5)
```

== NumPy and xarray
xarray adds labeled dimensions:
```python
import xarray as xr
da = xr.DataArray(arr, dims=['lat', 'lon'],
                  coords={'lat': lat, 'lon': lon})
```

== NumPy and rasterio
Geospatial raster I/O:
```python
import rasterio
with rasterio.open('dem.tif') as src:
    elevation = src.read(1)  # NumPy array
```

== NumPy and scikit-learn
```python
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
```
