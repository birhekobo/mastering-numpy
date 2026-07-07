# Module 11: Remote Sensing and Geospatial Arrays — Exercises

## Exercise 1: Simulate a Multispectral Image
Create a simulated 10x10 RGB image (3 bands) with random integer values 0-255 for each band.

```{admonition} Tip
:class: tip
`np.random.randint(0, 256, (10, 10, 3))` produces a 3-band image.
```

**Expected output:**
```
Shape: (10, 10, 3)
dtype: int64
Sample pixel (0,0): [142  76 211]
```

## Exercise 2: NDVI Computation
Given simulated Red and NIR bands (10x10 each), compute the NDVI: `NDVI = (NIR - Red) / (NIR + Red + 1e-10)` to avoid division by zero.

```{admonition} Tip
:class: tip
Create `red = np.random.rand(10, 10) * 0.4` (low reflectance) and `nir = np.random.rand(10, 10) * 0.6 + 0.4` (high reflectance). NDVI ranges -1 to 1.
```

**Expected output (values will vary):**
```
NDVI shape: (10, 10)
NDVI range: [-0.43, 0.92]
Mean NDVI: 0.45
```

## Exercise 3: Band Math — EVI
Given Blue, Red, and NIR bands, compute the Enhanced Vegetation Index: `EVI = 2.5 * (NIR - Red) / (NIR + 6 * Red - 7.5 * Blue + 1)`.

```{admonition} Tip
:class: tip
Create random bands. Apply the formula element-wise — NumPy handles it naturally.
```

**Expected output (values will vary):**
```
EVI shape: (10, 10)
EVI range: [-0.21, 1.34]
Mean EVI: 0.56
```

## Exercise 4: Climate Statistics — Monthly Means
Given daily temperature data for a year: `temps = np.random.normal(25, 5, 365)`, compute the monthly means (assume 30 days per month for simplicity, last 5 days are extra).

```{admonition} Tip
:class: tip
Reshape first 360 days to `(12, 30)` then `.mean(axis=1)`. Handle the last 5 days separately or drop them.
```

**Expected output (approximate):**
```
Monthly means:
[23.4 24.1 25.2 26.8 25.5 24.3 23.9 25.1 26.2 25.8 24.7 23.8]
```

## Exercise 5: Digital Elevation Model (DEM) Slope
Given a DEM `elevation = np.random.rand(100, 100) * 1000` (heights in meters), compute the slope in the x-direction using `np.gradient`.

```{admonition} Tip
:class: tip
`dzdx, dzdy = np.gradient(elevation, 30)` (assuming 30m resolution). Slope = `np.arctan(np.sqrt(dzdx**2 + dzdy**2)) * 180 / np.pi`.
```

**Expected output (approximate):**
```
Slope shape: (100, 100)
Mean slope: 12.3 degrees
Max slope: 45.6 degrees
```

## Exercise 6: Aspect from DEM
From the same DEM and gradients, compute aspect (the direction of the steepest slope): `aspect = np.arctan2(-dzdy, dzdx) * 180 / np.pi`.

```{admonition} Tip
:class: tip
`np.arctan2(-dzdy, dzdx)` gives radians. Convert to degrees. Values range -180 to 180.
```

**Expected output (approximate):**
```
Aspect shape: (100, 100)
Aspect range: [-180.0, 180.0]
Mean aspect: 23.4 degrees
```

## Exercise 7: Image Stack — Multi-temporal
Create a stack of 5 cloud-free images: `images = np.random.rand(5, 100, 100)` (5 time steps). Compute the per-pixel median composite.

```{admonition} Tip
:class: tip
`np.median(images, axis=0)` computes the median across the time axis.
```

**Expected output:**
```
Composite shape: (100, 100)
Composite range: [0.01, 0.99]
```

## Exercise 8: Time Series — Moving Average Smoothing
Given a 1-D time series of 1000 daily NDVI values (`ndvi = np.random.rand(1000) * 0.6 + 0.2`), apply a 30-day moving average to smooth the series.

```{admonition} Tip
:class: tip
Use `np.convolve(ndvi, np.ones(30)/30, mode='valid')`.
```

**Expected output:**
```
Original length: 1000
Smoothed length: 971
First 5 smoothed values: [0.52 0.53 0.51 0.52 0.54]
```

## Exercise 9: Cloud Masking
Simulate a cloudy image: `image = np.random.rand(10, 10)` and a cloud mask `clouds = np.random.rand(10, 10) > 0.7`. Replace cloud pixels with `np.nan` and compute the mean of the valid pixels.

```{admonition} Tip
:class: tip
`image[clouds] = np.nan`; then `np.nanmean(image)`.
```

**Expected output:**
```
Cloud pixels: 32
Mean without clouds: 0.51
```

## Exercise 10: Challenge — Land Surface Temperature (LST) from Thermal Band
Given a simulated thermal infrared band `TIR = np.random.rand(50, 50) * 30 + 290` (brightness temperature in Kelvin) and emissivity `emiss = np.random.rand(50, 50) * 0.05 + 0.95`, compute LST: `LST = TIR / (emiss ** 0.25)`. Then compute the mean LST in Celsius (subtract 273.15).

```{admonition} Tip
:class: tip
Element-wise division. Convert to Celsius at the end.
```

**Expected output (approximate):**
```
LST (Celsius) shape: (50, 50)
Mean LST: 24.5 C
Min LST: 12.3 C
Max LST: 35.8 C
```
