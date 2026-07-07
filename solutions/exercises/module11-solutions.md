# Module 11: Remote Sensing and Geospatial Arrays — Solutions

## Exercise 1: Simulate a Multispectral Image
```python
np.random.seed(42)
img = np.random.randint(0, 256, (10, 10, 3))
print("Shape:", img.shape)
print("dtype:", img.dtype)
print("Sample pixel (0,0):", img[0, 0])
```

## Exercise 2: NDVI Computation
```python
np.random.seed(42)
red = np.random.rand(10, 10) * 0.4
nir = np.random.rand(10, 10) * 0.6 + 0.4
ndvi = (nir - red) / (nir + red + 1e-10)
print("NDVI shape:", ndvi.shape)
print("NDVI range:", f"[{ndvi.min():.2f}, {ndvi.max():.2f}]")
print("Mean NDVI:", f"{ndvi.mean():.2f}")
```

## Exercise 3: Band Math — EVI
```python
np.random.seed(42)
blue = np.random.rand(10, 10) * 0.2
red = np.random.rand(10, 10) * 0.3
nir = np.random.rand(10, 10) * 0.5 + 0.5
evi = 2.5 * (nir - red) / (nir + 6*red - 7.5*blue + 1)
print("EVI range:", f"[{evi.min():.2f}, {evi.max():.2f}]")
```

## Exercise 4: Climate Statistics — Monthly Means
```python
np.random.seed(42)
temps = np.random.normal(25, 5, 365)
monthly = temps[:360].reshape(12, 30).mean(axis=1)
print("Monthly means:", [f"{m:.1f}" for m in monthly])
```

## Exercise 5: DEM Slope
```python
np.random.seed(42)
elev = np.random.rand(100, 100) * 1000
dzdx, dzdy = np.gradient(elev, 30)
slope = np.arctan(np.sqrt(dzdx**2 + dzdy**2)) * 180 / np.pi
print(f"Mean slope: {slope.mean():.1f} deg, Max: {slope.max():.1f} deg")
```

## Exercise 6: Aspect from DEM
```python
aspect = np.arctan2(-dzdy, dzdx) * 180 / np.pi
print(f"Aspect range: [{aspect.min():.1f}, {aspect.max():.1f}] deg")
```

## Exercise 7: Image Stack — Multi-temporal Median
```python
np.random.seed(42)
images = np.random.rand(5, 100, 100)
composite = np.median(images, axis=0)
print("Composite range:", f"[{composite.min():.2f}, {composite.max():.2f}]")
```

## Exercise 8: Moving Average Smoothing
```python
np.random.seed(42)
ndvi = np.random.rand(1000) * 0.6 + 0.2
smoothed = np.convolve(ndvi, np.ones(30)/30, mode='valid')
print(f"Original: {len(ndvi)}, Smoothed: {len(smoothed)}")
print("First 5 smoothed:", np.round(smoothed[:5], 2))
```

## Exercise 9: Cloud Masking
```python
np.random.seed(42)
image = np.random.rand(10, 10)
clouds = np.random.rand(10, 10) > 0.7
print("Cloud pixels:", clouds.sum())
image[clouds] = np.nan
print("Mean without clouds:", f"{np.nanmean(image):.2f}")
```

## Exercise 10: Challenge — Land Surface Temperature
```python
np.random.seed(42)
TIR = np.random.rand(50, 50) * 30 + 290
emiss = np.random.rand(50, 50) * 0.05 + 0.95
lst = TIR / (emiss ** 0.25) - 273.15
print(f"Mean LST: {lst.mean():.1f} C, Min: {lst.min():.1f} C, Max: {lst.max():.1f} C")
```
