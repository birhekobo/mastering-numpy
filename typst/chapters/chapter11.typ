#import "../macros.typ": code-block

== Multispectral Image Processing
Satellite images are stored as 3D NumPy arrays: `(height, width, bands)`.

== Spectral Indices
NDVI (Normalized Difference Vegetation Index):
```python
ndvi = (nir - red) / (nir + red + 1e-10)
```

NDWI (Normalized Difference Water Index):
```python
ndwi = (green - nir) / (green + nir + 1e-10)
```

EVI (Enhanced Vegetation Index):
```python
evi = 2.5 * (nir - red) / (nir + 6*red - 7.5*blue + 1)
```

== DEM Processing
Slope and aspect from elevation:
```python
dzdx, dzdy = np.gradient(elevation)
slope = np.degrees(np.arctan(np.sqrt(dzdx**2 + dzdy**2)))
aspect = np.degrees(np.arctan2(-dzdy, dzdx))
```

== Time Series Analysis
```python
# Monthly means from daily data
monthly_mean = daily.reshape(12, 30).mean(axis=1)

# Moving average
smoothed = np.convolve(series, np.ones(30)/30, mode='valid')
```

== Cloud Masking
```python
clouds = image > 0.8    # threshold
image[clouds] = np.nan
clean_mean = np.nanmean(image)
```

== Multi-temporal Composites
```python
median_composite = np.median(image_stack, axis=0)
max_composite = image_stack.max(axis=0)
```
