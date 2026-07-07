---
title: "Module 15: Capstone Projects"
---

# Module 15: Capstone Projects

## Learning Objectives

- [ ] Apply NumPy skills to real-world scientific data processing problems
- [ ] Design and implement complete data analysis workflows
- [ ] Integrate multiple NumPy concepts across a unified project
- [ ] Generate synthetic datasets that mimic real scientific data
- [ ] Produce analysis outputs including statistics, indices, and visualizations
- [ ] Debug and validate scientific computing pipelines
- [ ] Document and present analysis results effectively

---

This module contains 10 comprehensive capstone projects that integrate all the skills learned in Modules 1-14. Each project is self-contained with synthetic data generation, so no external data files are required.

# Project 1: Climate Data Analysis Dashboard

## Problem Statement

Build a climate data analysis system that processes synthetic temperature and precipitation data, computes climatological statistics, detects anomalies, and identifies trends.

## Learning Objectives

- Generate realistic climate time series with seasonal cycles and noise
- Compute monthly, seasonal, and annual climatologies
- Detect extreme events using percentile thresholds
- Estimate and visualize long-term trends
- Create a multi-panel summary dashboard

## Dataset Requirements

```python
import numpy as np

def generate_climate_data(n_years=30, lat=0, lon=0, seed=42):
    rng = np.random.default_rng(seed)
    n_days = n_years * 365
    days = np.arange(n_days)
    seasonal = 15 * np.sin(2 * np.pi * days / 365 - np.pi/2)
    trend = 0.03 * days / 365
    temp = 20 + seasonal + trend + rng.normal(0, 2, n_days)
    precip_seasonal = 3 + 2 * np.sin(2 * np.pi * (days - 60) / 365)
    precip_prob = 0.2 + 0.15 * (precip_seasonal / precip_seasonal.max())
    rain_events = rng.random(n_days) < precip_prob
    precip = np.where(rain_events, rng.gamma(2, precip_seasonal / 2, n_days), 0)
    return temp, precip

temp, precip = generate_climate_data(n_years=30)
print(f'Temperature: mean={temp.mean():.1f}C')
print(f'Precipitation: mean={precip.mean():.1f}mm')
```

## Step-by-Step Implementation

1. Reshape data into (years, days) arrays
2. Compute monthly climatology by grouping 30-day periods
3. Calculate temperature anomalies relative to the 30-year mean
4. Detect heatwaves using the 90th percentile threshold
5. Compute 5-year running mean for trend visualization
6. Identify drought periods (30 consecutive days with < 1mm rain)
7. Calculate annual totals and trend statistics

## Expected Output

```python
def compute_dashboard(temp, precip):
    n_years = len(temp) // 365
    temp_yearly = temp[:n_years*365].reshape(n_years, 365)
    precip_yearly = precip[:n_years*365].reshape(n_years, 365)
    annual_mean_temp = temp_yearly.mean(axis=1)
    annual_total_precip = precip_yearly.sum(axis=1)
    x = np.arange(n_years)
    temp_trend = np.polyfit(x, annual_mean_temp, 1)[0]
    precip_trend = np.polyfit(x, annual_total_precip, 1)[0]
    return {
        'temp_trend_C_per_year': temp_trend,
        'precip_trend_mm_per_year': precip_trend,
        'warmest_year': annual_mean_temp.argmax(),
        'wettest_year': annual_total_precip.argmax(),
    }

dash = compute_dashboard(temp, precip)
for k, v in dash.items():
    print(f'  {k}: {v:.2f}')
```

## Extension Challenges

- Add a multi-decadal oscillation component (e.g., 20-year cycle)
- Compute the Palmer Drought Severity Index (PDSI) approximation
- Implement bootstrap confidence intervals for the trend estimate

# Project 2: Rainfall Trend Analysis with CHIRPS Data Concepts

## Problem Statement

Analyze synthetic CHIRPS-like rainfall data to identify spatial and temporal trends, seasonal patterns, and extreme event frequency.

## Learning Objectives

- Work with 3D rainfall arrays (time, lat, lon)
- Compute spatial climatologies and temporal anomalies
- Identify rainy seasons using cumulative rainfall thresholds
- Detect drought events using SPI (Standardized Precipitation Index)
- Map spatial trends across the domain

## Dataset Requirements

```python
def generate_chirps_like(n_years=35, n_lat=30, n_lon=40, seed=42):
    rng = np.random.default_rng(seed)
    n_months = n_years * 12
    lats = np.linspace(-15, 15, n_lat)
    lat_factor = np.exp(-0.5 * (lats / 5)**2)[:, np.newaxis]
    months = np.arange(n_months)
    seasonal = 0.5 + 0.5 * np.sin(2 * np.pi * (months % 12) / 12 - np.pi/2)
    trend_map = np.linspace(-0.5, 0.5, n_lat)[:, np.newaxis] * np.ones((1, n_lon))
    trend = trend_map[np.newaxis, :, :] * months[:, np.newaxis, np.newaxis] / 12
    rainfall = (100 * seasonal[:, np.newaxis, np.newaxis]
                * lat_factor[np.newaxis, :, :]
                + trend + rng.normal(0, 10, (n_months, n_lat, n_lon)))
    return np.maximum(rainfall, 0), lats

rainfall, lats = generate_chirps_like()
print(f'Rainfall shape: {rainfall.shape}')
print(f'Mean rainfall: {rainfall.mean():.1f} mm/month')
```

## Step-by-Step Implementation

1. Compute monthly climatology (12-month mean across all years)
2. Calculate SPI-3 and SPI-6 (3-month and 6-month standardized precipitation index)
3. Identify drought months (SPI < -1.0)
4. Compute annual rainfall totals and spatial trends
5. Detect onset and cessation of rainy season using cumulative rainfall
6. Map the trend in extreme event frequency

## Extension Challenges

- Implement SPEI using temperature data
- Compute the Mann-Kendall trend test for each grid cell
- Create seasonal probability maps for extreme rainfall

# Project 3: Temperature Analysis with Trend Detection

## Problem Statement

Process synthetic ERA5-like temperature data to analyze global warming signals, diurnal temperature range changes, and heatwave frequency trends.

## Learning Objectives

- Work with 3D temperature arrays (time, lat, lon)
- Compute and interpret spatial temperature gradients
- Detect and quantify warming trends
- Analyze diurnal temperature range (DTR)
- Identify heatwave events using multiple definitions

## Dataset Requirements

```python
def generate_temperature_data(n_years=40, n_lat=36, n_lon=72, seed=42):
    rng = np.random.default_rng(seed)
    n_days = n_years * 365
    lats = np.linspace(-90, 90, n_lat)
    base = 30 * np.cos(np.deg2rad(lats))[:, np.newaxis]
    days = np.arange(n_days)
    seasonal = 15 * np.sin(2 * np.pi * days / 365 - np.pi/2)
    warming_rate = 0.02 + 0.03 * np.abs(lats)[:, np.newaxis] / 90
    trend = warming_rate * days[:, np.newaxis, np.newaxis] / 365
    dtr_base = 5 + 8 * (1 - np.abs(lats) / 90)[:, np.newaxis]
    dtr = dtr_base * (1 + 0.3 * np.sin(2 * np.pi * days / 365))
    tmax = (base + seasonal[:, np.newaxis, np.newaxis]
            + trend + dtr / 2 + rng.normal(0, 1, (n_days, n_lat, n_lon)))
    tmin = (base + seasonal[:, np.newaxis, np.newaxis]
            + trend - dtr / 2 + rng.normal(0, 1, (n_days, n_lat, n_lon)))
    return tmax, tmin, lats

tmax, tmin, lats = generate_temperature_data()
dtr = tmax - tmin
print(f'Tmax: mean={tmax.mean():.1f}C')
print(f'DTR: mean={dtr.mean():.1f}C')
```

## Step-by-Step Implementation

1. Compute global mean temperature time series
2. Calculate linear warming trend per grid cell using least squares
3. Map the spatial pattern of warming (highlight polar amplification)
4. Analyze DTR trends (is the gap between max and min changing?)
5. Detect heatwaves using 3 consecutive days above the 95th percentile
6. Count heatwave frequency per year and analyze its trend
7. Compute seasonal temperature anomalies (DJF, MAM, JJA, SON)

## Expected Output

```python
def warming_pattern(tmax, lats):
    n_years = tmax.shape[0] // 365
    annual_mean = tmax[:n_years*365].reshape(n_years, 365, *tmax.shape[1:]).mean(axis=1)
    trends = np.zeros((tmax.shape[1], tmax.shape[2]))
    for i in range(tmax.shape[1]):
        for j in range(tmax.shape[2]):
            trends[i, j] = np.polyfit(np.arange(n_years), annual_mean[:, i, j], 1)[0]
    zonal_trend = trends.mean(axis=1)
    print(f'Global mean warming: {trends.mean():.3f} C/year')
    print(f'Tropics: {zonal_trend[:6].mean():.3f}, Poles: {zonal_trend[-6:].mean():.3f}')
    return trends

trends = warming_pattern(tmax, lats)
```

## Extension Challenges

- Implement Heat Wave Magnitude Index (HWMI)
- Compute urban heat island intensity for specific grid cells
- Project future warming based on the estimated trend

# Project 4: Digital Elevation Model Processing

## Problem Statement

Develop a complete DEM processing pipeline: generate synthetic terrain, compute derivatives (slope, aspect, hillshade), extract hydrological features, and perform terrain classification.

## Learning Objectives

- Generate realistic synthetic terrain using noise superposition
- Compute and interpret slope, aspect, and curvature
- Generate hillshade for visual interpretation
- Extract drainage networks using flow accumulation
- Classify terrain into landform classes

## Dataset Requirements

```python
def generate_dem(size=300, scale=500, seed=42):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 2*np.pi, size)
    y = np.linspace(0, 2*np.pi, size)
    X, Y = np.meshgrid(x, y, indexing='ij')
    dem = np.zeros((size, size))
    for octave in range(6):
        freq = 2**octave
        amp = scale / (octave + 1)
        px = rng.uniform(0, 2*np.pi)
        py = rng.uniform(0, 2*np.pi)
        dem += amp * np.sin(freq * X + px) * np.cos(freq * Y + py)
    ridge = 200 * np.exp(-((X - np.pi)**2) / 0.5)
    dem += ridge
    lake = -150 * np.exp(-((X - 4)**2 + (Y - 3)**2) / 0.3)
    dem += lake
    dem = dem - dem.min()
    dem = dem / dem.max() * scale
    return dem

dem = generate_dem(size=300)
print(f'DEM: shape={dem.shape}, range=[{dem.min():.0f}, {dem.max():.0f}] m')
```

## Step-by-Step Implementation

1. Compute slope (degrees) using np.gradient
2. Compute aspect (compass direction) and classify into 8 cardinal directions
3. Generate hillshade with adjustable sun azimuth and altitude
4. Compute profile curvature (second derivative along slope direction)
5. Calculate flow accumulation (D8 algorithm)
6. Extract stream network using threshold on flow accumulation
7. Classify terrain into slope classes (flat, gentle, moderate, steep, very steep)

## Expected Output

```python
def dem_derivatives(dem, cellsize=30):
    dy, dx = np.gradient(dem, cellsize, cellsize)
    slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
    slope_deg = np.rad2deg(slope_rad)
    aspect_rad = np.arctan2(-dy, dx)
    aspect_deg = (450 - np.rad2deg(aspect_rad)) % 360
    azimuth, altitude = 315, 45
    az_rad = np.deg2rad(360 - azimuth + 90)
    al_rad = np.deg2rad(altitude)
    hillshade = (np.sin(al_rad) * np.cos(slope_rad)
                 + np.cos(al_rad) * np.sin(slope_rad) * np.cos(az_rad - aspect_rad))
    hillshade = np.clip(hillshade, 0, 1)
    return slope_deg, aspect_deg, hillshade

slope, aspect, hillshade = dem_derivatives(dem)
print(f'Slope: mean={slope.mean():.1f} deg, max={slope.max():.1f} deg')

def classify_terrain(slope):
    classes = np.zeros_like(slope, dtype=np.int32)
    classes[slope < 2] = 0
    classes[(slope >= 2) & (slope < 8)] = 1
    classes[(slope >= 8) & (slope < 15)] = 2
    classes[(slope >= 15) & (slope < 30)] = 3
    classes[slope >= 30] = 4
    return classes

terrain = classify_terrain(slope)
labels = ['Flat', 'Gentle', 'Moderate', 'Steep', 'Very Steep']
for i, label in enumerate(labels):
    pct = (terrain==i).sum() / terrain.size * 100
    print(f'  {label}: {pct:.1f}%')
```

## Extension Challenges

- Implement a viewshed analysis
- Compute Topographic Position Index (TPI)
- Implement least-cost path analysis

# Project 5: Satellite Image Processing

## Problem Statement

Build a satellite image processing pipeline: simulate multispectral data, perform atmospheric correction concepts, compute band math, create false-color composites, and apply image enhancement.

## Learning Objectives

- Generate synthetic multispectral satellite imagery
- Apply dark object subtraction (atmospheric correction concept)
- Compute band ratios and indices
- Create true-color and false-color composites
- Apply image enhancement techniques (contrast stretching, histogram equalization)

## Dataset Requirements

```python
def generate_satellite_scene(size=200, seed=42):
    rng = np.random.default_rng(seed)
    bands = np.zeros((7, size, size))
    veg_mask = rng.random((size, size)) < 0.4
    water_mask = rng.random((size, size)) < 0.15
    urban_mask = rng.random((size, size)) < 0.2
    soil_mask = ~(veg_mask | water_mask | urban_mask)
    for b in range(7):
        bands[b] = rng.normal(0.1, 0.15, (size, size))
    veg_sig = np.array([0.03, 0.05, 0.08, 0.05, 0.40, 0.22, 0.10])
    bands[:, veg_mask] = veg_sig[:, None] + rng.normal(0, 0.01, (7, veg_mask.sum()))
    return np.clip(bands, 0, 1)

sat_image = generate_satellite_scene(size=200)
print(f'Satellite image: {sat_image.shape}')
```

## Step-by-Step Implementation

1. Apply dark object subtraction (subtract the minimum value per band)
2. Create true-color composite (bands 2, 1, 0 for RGB)
3. Create false-color composite (NIR, Red, Green for RGB)
4. Compute NDVI, NDWI, NDBI for the scene
5. Apply linear contrast stretch to each band (2% linear stretch)
6. Apply histogram equalization for image enhancement
7. Create a land cover classification using threshold-based rules

## Expected Output

```python
def enhance_image(band):
    p2, p98 = np.percentile(band, [2, 98])
    return np.clip((band - p2) / (p98 - p2), 0, 1)

def create_composite(bands, rgb_indices):
    composite = np.stack([bands[i] for i in rgb_indices], axis=-1)
    for b in range(3):
        composite[..., b] = enhance_image(composite[..., b])
    return composite

true_color = create_composite(sat_image, [2, 1, 0])
false_color = create_composite(sat_image, [4, 3, 2])
nir, red = sat_image[4], sat_image[3]
ndvi = np.where(nir + red > 0, (nir - red) / (nir + red), 0)
print(f'NDVI: mean={ndvi.mean():.3f}')
```

## Extension Challenges

- Implement pansharpening
- Add cloud detection using thermal band thresholding
- Create tasseled cap transformation

# Project 6: NDVI Time Series Computation and Analysis

## Problem Statement

Process a synthetic NDVI time series to monitor vegetation phenology, detect changes, and quantify vegetation health trends over multiple years.

## Learning Objectives

- Generate realistic NDVI time series with phenological cycles
- Apply smoothing techniques to remove noise and cloud contamination
- Extract phenological metrics (start/end of season, peak, length)
- Detect vegetation degradation or improvement
- Compute growing season integrals (time-integrated NDVI)

## Dataset Requirements

```python
def generate_ndvi_timeseries(n_years=10, n_pixels=100, seed=42):
    rng = np.random.default_rng(seed)
    n_days = n_years * 365
    base = rng.uniform(0.2, 0.8, (n_pixels, n_pixels))
    days = np.arange(n_days)
    doy = days % 365
    phenology = np.clip(np.sin(2 * np.pi * (doy - 80) / 220), 0, 1)
    amplitude = rng.uniform(0.3, 0.6, (n_pixels, n_pixels))
    ndvi = (base[np.newaxis, :, :]
            + amplitude[np.newaxis, :, :] * phenology[:, np.newaxis, np.newaxis]
            + rng.normal(0, 0.05, (n_days, n_pixels, n_pixels)))
    cloud_mask = rng.random((n_days, n_pixels, n_pixels)) < 0.05
    ndvi[cloud_mask] = np.nan
    return np.clip(ndvi, -0.2, 1.0)

ndvi_ts = generate_ndvi_timeseries(n_years=5, n_pixels=50)
print(f'NDVI time series: {ndvi_ts.shape}')
print(f'NaN fraction: {np.isnan(ndvi_ts).mean():.2%}')
```

## Step-by-Step Implementation

1. Fill NaN values using linear interpolation along the time axis
2. Apply Savitzky-Golay filter to smooth the time series
3. Extract annual maximum NDVI per pixel
4. Detect start of season (SOS) and end of season (EOS) using threshold method
5. Compute time-integrated NDVI (TI-NDVI) for each growing season
6. Calculate inter-annual trend in peak NDVI
7. Detect pixels with significant degradation (negative trend)

## Expected Output

```python
def fill_ndvi_nan(ndvi):
    n_days, h, w = ndvi.shape
    ndvi_filled = ndvi.copy()
    for i in range(h):
        for j in range(w):
            series = ndvi[:, i, j]
            mask = np.isnan(series)
            if mask.any():
                x = np.arange(n_days)
                series_filled = np.interp(x, x[~mask], series[~mask])
                ndvi_filled[:, i, j] = series_filled
    return ndvi_filled

def extract_phenology(ndvi_filled, threshold=0.25):
    n_days = ndvi_filled.shape[0]
    n_years = n_days // 365
    sos = np.zeros((n_years, *ndvi_filled.shape[1:]))
    eos = np.zeros_like(sos)
    for year in range(n_years):
        start, end = year * 365, (year + 1) * 365
        annual = ndvi_filled[start:end]
        sos[year] = np.argmax(annual > threshold, axis=0)
        eos[year] = 365 - np.argmax(annual[::-1] > threshold, axis=0)
    return sos, eos

ndvi_clean = fill_ndvi_nan(ndvi_ts)
sos, eos = extract_phenology(ndvi_clean)
print(f'Mean SOS: {sos.mean():.0f} DOY, Mean EOS: {eos.mean():.0f} DOY')
```

## Extension Challenges

- Implement the TIMESAT algorithm for robust phenology extraction
- Compute Vegetation Condition Index (VCI) for drought monitoring
- Detect land cover change using breakpoint analysis

# Project 7: Land Cover Classification Statistics

## Problem Statement

Generate synthetic reference data, perform land cover classification using spectral indices, compute accuracy statistics, and produce area estimates.

## Learning Objectives

- Generate training and validation data with known labels
- Implement a classification rule-set using spectral indices
- Compute confusion matrix and accuracy metrics
- Estimate class areas with confidence intervals
- Analyze classification uncertainty

## Dataset Requirements

```python
def generate_classification_data(size=150, seed=42):
    rng = np.random.default_rng(seed)
    bands = np.zeros((7, size, size))
    true_lc = rng.integers(0, 4, (size, size))
    signatures = {
        0: {'nir': 0.40, 'red': 0.05, 'green': 0.08},
        1: {'nir': 0.20, 'red': 0.18, 'green': 0.16},
        2: {'nir': 0.01, 'red': 0.02, 'green': 0.04},
        3: {'nir': 0.35, 'red': 0.10, 'green': 0.12},
    }
    for lc, sig in signatures.items():
        mask = true_lc == lc
        bands[2][mask] = sig['green'] + rng.normal(0, 0.02, mask.sum())
        bands[3][mask] = sig['red'] + rng.normal(0, 0.02, mask.sum())
        bands[4][mask] = sig['nir'] + rng.normal(0, 0.02, mask.sum())
    return np.clip(bands, 0, 1), true_lc

sat_data, true_labels = generate_classification_data()
print(f'True class distribution: {np.bincount(true_labels.ravel())}')
```

## Step-by-Step Implementation

1. Compute spectral indices (NDVI, NDBI, NDWI)
2. Define classification rules using index thresholds
3. Apply the rule-set to produce a classified map
4. Generate random validation points (10% of pixels)
5. Compute confusion matrix comparing classified vs true labels
6. Calculate overall accuracy, kappa coefficient, and class-wise F1 scores
7. Estimate class areas with 95% confidence intervals

## Expected Output

```python
def classify_spectral(bands):
    nir, red = bands[4], bands[3]
    ndvi = np.where(nir + red > 0, (nir - red) / (nir + red), 0)
    classified = np.full_like(ndvi, -1, dtype=np.int32)
    classified[(ndvi > 0.4)] = 0
    classified[(ndvi <= 0.4) & (ndvi > 0.2)] = 1
    classified[(ndvi <= 0.2) & (ndvi > -0.1)] = 2
    classified[(ndvi <= -0.1)] = 3
    return classified

classified = classify_spectral(sat_data)

def accuracy_metrics(true, predicted):
    valid = (true >= 0) & (predicted >= 0)
    cm = np.zeros((4, 4), dtype=np.int64)
    for t, p in zip(true[valid], predicted[valid]):
        cm[t, p] += 1
    overall = np.trace(cm) / cm.sum()
    class_acc = np.diag(cm) / cm.sum(axis=1).clip(1)
    return overall, cm, class_acc

overall_acc, cm, class_acc = accuracy_metrics(true_labels, classified)
print(f'Overall accuracy: {overall_acc:.2%}')
print(f'Per-class accuracy: {class_acc}')
```

## Extension Challenges

- Implement stratified random sampling for validation
- Apply a majority filter to smooth classification results
- Implement maximum likelihood classification

# Project 8: Hydrological Data Analysis

## Problem Statement

Build a hydrological analysis system that simulates rainfall-runoff processes, computes flow accumulation, delineates watersheds, and performs flood frequency analysis.

## Learning Objectives

- Generate synthetic rainfall and DEM data
- Compute flow direction and flow accumulation (D8 algorithm)
- Delineate watersheds for given outlet points
- Generate synthetic streamflow using a rainfall-runoff model
- Perform flood frequency analysis using extreme value theory

## Dataset Requirements

```python
def generate_hydrological_data(size=200, seed=42):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 3*np.pi, size)
    y = np.linspace(0, 3*np.pi, size)
    X, Y = np.meshgrid(x, y, indexing='ij')
    dem = (100 * np.sin(X/2) * np.cos(Y/3)
           + 50 * np.exp(-((X-4)**2 + (Y-5)**2) / 2)
           - 30 * np.exp(-((X-6)**2 + (Y-3)**2) / 1.5))
    dem = dem - dem.min() + 10
    n_hours = 8760
    rainfall = np.zeros(n_hours)
    rain_hours = rng.random(n_hours) < 0.08
    rainfall[rain_hours] = rng.exponential(5, rain_hours.sum())
    return dem, rainfall

dem_hydro, rainfall = generate_hydrological_data()
print(f'DEM: {dem_hydro.shape}, rainfall: {rainfall.sum():.0f} mm/yr')
```

## Step-by-Step Implementation

1. Compute flow direction using steepest descent (D8 algorithm)
2. Compute flow accumulation (number of upstream cells)
3. Extract stream network (threshold flow accumulation > 100 cells)
4. Delineate watershed for a given outlet point
5. Generate daily streamflow using a linear reservoir model
6. Compute flow duration curve
7. Fit Gumbel distribution to annual maxima for flood frequency analysis

## Expected Output

```python
def flow_accumulation(dem):
    h, w = dem.shape
    acc = np.ones((h, w))
    sorted_idx = np.argsort(dem.ravel())[::-1]
    rows, cols = np.unravel_index(sorted_idx, (h, w))
    for r, c in zip(rows, cols):
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < h and 0 <= nc < w:
                if dem[nr, nc] > dem[r, c]:
                    acc[nr, nc] += acc[r, c]
    return acc

fa = flow_accumulation(dem_hydro)
streams = fa > 100
print(f'Stream network: {streams.sum()} cells')

daily_flow = rainfall.reshape(-1, 24).mean(axis=1)
sorted_flow = np.sort(daily_flow)[::-1]
exceedance = np.arange(1, len(sorted_flow)+1) / (len(sorted_flow)+1) * 100
q95 = sorted_flow[np.searchsorted(exceedance, 95)]
print(f'Q95 (low flow): {q95:.1f} mm/day')
```

## Extension Challenges

- Implement full D8 algorithm with all 8 flow directions
- Compute Topographic Wetness Index (TWI)
- Implement NRCS Curve Number method for runoff estimation

# Project 9: Environmental Monitoring System

## Problem Statement

Create an integrated environmental monitoring system that combines multiple spectral indices, climate variables, and terrain attributes into a comprehensive environmental health assessment.

## Learning Objectives

- Integrate data from multiple sources (satellite, climate, terrain)
- Compute composite environmental health indices
- Detect environmental degradation hotspots
- Implement temporal change monitoring
- Generate automated summary reports

## Dataset Requirements

```python
def generate_monitoring_data(size=100, n_time=48, seed=42):
    rng = np.random.default_rng(seed)
    ndvi = np.zeros((n_time, size, size))
    ndwi = np.zeros_like(ndvi)
    lst = np.zeros_like(ndvi)
    trend_map = rng.uniform(-0.02, 0.02, (size, size))
    for t in range(n_time):
        seasonal = 0.3 * np.sin(2 * np.pi * t / 12)
        trend = trend_map * t
        ndvi[t] = np.clip(0.5 + seasonal + trend + rng.normal(0, 0.05, (size, size)), 0, 1)
        ndwi[t] = np.clip(0.3 + 0.2 * np.sin(2 * np.pi * (t - 3) / 12)
                  + rng.normal(0, 0.03, (size, size)), -0.5, 0.5)
        lst[t] = (25 + 5 * np.sin(2 * np.pi * (t + 6) / 12)
                  - 10 * ndvi[t] + rng.normal(0, 1, (size, size)))
    return {'ndvi': ndvi, 'ndwi': ndwi, 'lst': lst}

mon_data = generate_monitoring_data()
print(f'NDVI time series: {mon_data["ndvi"].shape}')
```

## Step-by-Step Implementation

1. Compute the Environmental Health Index (EHI) combining NDVI, NDWI, and LST
2. Detect degradation hotspots using EHI trend analysis
3. Compute Urban Heat Island intensity using LST and urban mask
4. Monitor vegetation water stress using NDWI anomalies
5. Generate change maps between early and late periods
6. Compile a summary report with key environmental indicators

## Expected Output

```python
def environmental_health_index(data):
    ndvi, ndwi, lst = data['ndvi'], data['ndwi'], data['lst']
    def norm(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-10)
    ndvi_n = norm(ndvi[-1])
    ndwi_n = norm(ndwi[-1])
    lst_inv = 1 - norm(lst[-1])
    ehi = 0.4 * ndvi_n + 0.3 * ndwi_n + 0.3 * lst_inv
    return np.clip(ehi, 0, 1)

def detect_degradation(ndvi_ts):
    n_time, h, w = ndvi_ts.shape
    trends = np.zeros((h, w))
    x = np.arange(n_time)
    for i in range(h):
        for j in range(w):
            y = ndvi_ts[:, i, j]
            if np.isnan(y).any():
                continue
            trends[i, j] = np.polyfit(x, y, 1)[0]
    degraded = trends < -0.005
    print(f'Degraded: {degraded.sum()} pixels')
    return degraded, trends

ehi = environmental_health_index(mon_data)
degraded, trends = detect_degradation(mon_data['ndvi'])
print(f'EHI: mean={ehi.mean():.3f}')
```

## Extension Challenges

- Implement Remote Sensing-based Ecological Index (RSEI)
- Add fire risk assessment using Fire Weather Index components
- Implement ML for early warning of environmental degradation

# Project 10: Machine Learning Data Preparation Pipeline

## Problem Statement

Build a complete ML data preparation pipeline that processes raw environmental data into a clean, feature-engineered dataset ready for scikit-learn modeling.

## Learning Objectives

- Extract features from raster and tabular data
- Handle missing values and outliers
- Engineer domain-specific features
- Create stratified train/test splits
- Build a reproducible preprocessing pipeline
- Export data in scikit-learn-compatible format

## Dataset Requirements

```python
def generate_ml_dataset(n_samples=5000, seed=42):
    rng = np.random.default_rng(seed)
    data = {
        'elevation': rng.normal(300, 200, n_samples),
        'slope': rng.exponential(10, n_samples),
        'aspect': rng.uniform(0, 360, n_samples),
        'ndvi_mean': rng.beta(2, 2, n_samples),
        'ndvi_std': rng.exponential(0.1, n_samples),
        'precip_annual': rng.gamma(10, 10, n_samples),
        'temp_mean': rng.normal(15, 8, n_samples),
        'distance_to_water': rng.exponential(500, n_samples),
        'population_density': rng.lognormal(3, 1, n_samples),
        'land_cover': rng.choice([0, 1, 2, 3], n_samples, p=[0.3, 0.2, 0.4, 0.1]),
    }
    X = np.column_stack(list(data.values()))
    missing_mask = rng.random(X.shape) < 0.05
    X[missing_mask] = np.nan
    y = (30 - 0.02 * np.abs(data['elevation'] - 500) + 5 * data['ndvi_mean']
         - 10 * data['ndvi_std'] + 0.5 * data['precip_annual'] / 100
         - 0.3 * np.abs(data['temp_mean'] - 20) + rng.normal(0, 5, n_samples))
    y = np.clip(y, 0, 100)
    return X, y, list(data.keys())

X_raw, y_raw, feat_names = generate_ml_dataset()
print(f'Raw data: {X_raw.shape}, features: {len(feat_names)}')
print(f'Missing: {np.isnan(X_raw).sum()} ({np.isnan(X_raw).mean():.1%})')
```

## Step-by-Step Implementation

1. Handle missing values (mean imputation for numerical, mode for categorical)
2. Detect and cap outliers using IQR method (1.5x IQR)
3. Create polynomial features (interactions and squares)
4. Add domain-specific features (e.g., heat load index from aspect, slope)
5. Encode categorical variables (one-hot encoding)
6. Scale features (StandardScaler)
7. Create stratified train/test split (using deciles of target)
8. Export final arrays as NumPy .npz file

## Expected Output

```python
from sklearn.base import BaseEstimator, TransformerMixin

class DataCleaningPipeline(BaseEstimator, TransformerMixin):
    def __init__(self, cat_features=None, iqr_multiplier=1.5):
        self.cat_features = cat_features or []
        self.iqr_mult = iqr_multiplier
    def fit(self, X, y=None):
        self.means_ = np.nanmean(X, axis=0)
        self.lower_bounds_ = np.zeros(X.shape[1])
        self.upper_bounds_ = np.zeros(X.shape[1])
        for i in range(X.shape[1]):
            col = X[:, i]
            q1, q3 = np.nanpercentile(col, [25, 75])
            iqr = q3 - q1
            self.lower_bounds_[i] = q1 - self.iqr_mult * iqr
            self.upper_bounds_[i] = q3 + self.iqr_mult * iqr
        return self
    def transform(self, X):
        X_clean = X.copy()
        for i in range(X.shape[1]):
            mask = np.isnan(X_clean[:, i])
            if mask.any():
                X_clean[mask, i] = self.means_[i]
            X_clean[:, i] = np.clip(X_clean[:, i],
                                    self.lower_bounds_[i], self.upper_bounds_[i])
        return X_clean

pipeline = DataCleaningPipeline()
X_clean = pipeline.fit_transform(X_raw)
print(f'NaN after cleaning: {np.isnan(X_clean).sum()}')

def engineer_features(X, feat_names):
    elev, slope, aspect = X[:, 0], X[:, 1], X[:, 2]
    ndvi_mean, ndvi_std = X[:, 3], X[:, 4]
    hli = ((1 - np.cos(np.deg2rad(aspect - 315))) / 2
           * np.tan(np.deg2rad(slope + 5)) / np.tan(np.deg2rad(45)))
    tri = np.abs(elev - elev.mean()) + slope
    ndvi_cv = np.where(ndvi_mean > 0, ndvi_std / ndvi_mean, 0)
    new_features = np.column_stack([hli, tri, ndvi_cv])
    new_names = ['heat_load_index', 'tri', 'ndvi_cv']
    return np.hstack([X, new_features]), feat_names + new_names

X_feat, all_names = engineer_features(X_clean, feat_names)
print(f'After feature engineering: {X_feat.shape}')
print(f'New features: {all_names[-3:]}')
```

## Extension Challenges

- Implement recursive feature elimination using correlation analysis
- Add spatial cross-validation (leave-location-out)
- Create a feature importance ranking using random forest
- Implement automated hyperparameter tuning with grid search
- Save the complete pipeline configuration for reproducibility

```{admonition} tip
:class: tip
All 10 capstone projects are designed to be completed using only NumPy and standard scientific Python libraries. Each project generates its own synthetic data, so no external files are required. Focus on the data processing logic, array manipulation, and algorithmic thinking rather than data loading.
```

---

## Certificate Completion Criteria

To receive a certificate of completion for the Mastering NumPy course, participants must:

### Core Requirements

1. Complete all 10 regular modules (Modules 1-10) with at least 70% of practice exercises completed satisfactorily.
2. Complete at least 3 capstone projects from Module 15 with working, documented code.
3. Pass the final assessment with a score of at least 80%.

### Capstone Project Submission Criteria

Each submitted project must include:

- **Documentation**: Clear problem statement, methodology, and results in a Jupyter notebook or Markdown report
- **Working code**: All code cells must execute without errors
- **Synthetic data generation**: Self-contained data generation within the notebook
- **Analysis outputs**: Relevant statistics, visualizations, and interpretations
- **Validation**: Verification of results (e.g., comparing with known values, cross-validation)
- **Extension**: At least one extension challenge attempted and documented

### Grading Rubric

| Criteria | Weight | Excellent (100%) | Satisfactory (70%) | Needs Improvement (40%) |
|----------|--------|-----------------|-------------------|------------------------|
| Code correctness | 30% | All outputs match | Minor discrepancies | Major errors |
| NumPy usage | 25% | Vectorized code | Some loops | Excessive loops |
| Documentation | 20% | Comprehensive | Adequate | Minimal/absent |
| Analysis depth | 15% | Insightful | Basic | No analysis |
| Extensions | 10% | Multiple | One | None attempted |

---

## Final Assessment Submission Guide

### Assessment Structure

The final assessment consists of two parts:

**Part A: Written Examination (40%)**
- 30 multiple-choice questions covering all 15 modules
- 5 short-answer questions on NumPy concepts
- 3 long-form questions requiring code writing

**Part B: Practical Project (60%)**
- Select one capstone project from Module 15
- Complete the implementation, analysis, and writeup
- Submit as a Jupyter notebook (.ipynb) or Python script (.py) with documentation

### Submission Checklist

```python
def submission_checklist():
    checklist = {
        'notebook_prepared': False,
        'all_cells_run': False,
        'synthetic_data_generated': False,
        'outputs_visible': False,
        'documentation_complete': False,
        'extensions_attempted': False,
        'numpy_only_verified': False,
        'errors_checked': False,
    }
    print('=== Final Assessment Submission Checklist ===')
    for item, status in checklist.items():
        mark = '[x]' if status else '[ ]'
        name = item.replace('_', ' ').title()
        print(f'{mark} {name}')
    n = sum(checklist.values())
    print(f'Progress: {n}/{len(checklist)} items complete')
    return n == len(checklist)

submission_checklist()
```

### Submission Format

Submit your final project as a single .zip file containing:

```
student_name_final_assessment/
    report.md or report.ipynb
    src/
        data_utils.py
        analysis.py
    requirements.txt
    README.md
```

### Evaluation Timeline

- Submissions accepted: Rolling basis
- Evaluation period: 2-3 weeks from submission
- Results and certificate: Within 4 weeks of submission
- Resubmission allowed: One free resubmission within 3 months

---

## Summary

The 10 capstone projects in this module cover:

1. **Climate Data Analysis Dashboard** - Temperature and precipitation trends, anomalies, extreme events
2. **Rainfall Trend Analysis** - SPI computation, drought detection, spatial trend mapping
3. **Temperature Analysis** - Global warming detection, DTR analysis, heatwave frequency
4. **DEM Processing** - Slope, aspect, hillshade, terrain classification
5. **Satellite Image Processing** - Composites, spectral indices, image enhancement
6. **NDVI Time Series** - Phenology extraction, trend analysis, vegetation monitoring
7. **Land Cover Classification** - Rule-based classification, accuracy assessment
8. **Hydrological Analysis** - Flow accumulation, watershed delineation, flood frequency
9. **Environmental Monitoring** - Multi-index health assessment, degradation detection
10. **ML Data Preparation** - Cleaning, feature engineering, pipeline construction

Each project reinforces NumPy fundamentals while introducing domain-specific applications in remote sensing, climate science, hydrology, and machine learning. Together they demonstrate the full power and flexibility of NumPy as the foundation of scientific Python computing.