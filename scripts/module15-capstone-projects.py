"""
Module 15: Capstone Projects
All 10 capstone projects in one script with synthetic data generation
"""
import numpy as np

print("=" * 70)
print("MODULE 15: CAPSTONE PROJECTS")
print("=" * 70)

# =============================================================================
# Project 1: Climate Data Analysis Dashboard
# =============================================================================
print("\n" + "=" * 70)
print("PROJECT 1: CLIMATE DATA ANALYSIS DASHBOARD")
print("=" * 70)

def generate_climate_data(n_years=30, seed=42):
    rng = np.random.default_rng(seed)
    n_days = n_years * 365
    days = np.arange(n_days)
    seasonal = 15 * np.sin(2 * np.pi * days / 365 - np.pi / 2)
    trend = 0.03 * days / 365
    temp = 20 + seasonal + trend + rng.normal(0, 2, n_days)
    precip_seasonal = 3 + 2 * np.sin(2 * np.pi * (days - 60) / 365)
    precip_prob = 0.2 + 0.15 * (precip_seasonal / precip_seasonal.max())
    rain_events = rng.random(n_days) < precip_prob
    precip = np.where(rain_events, rng.gamma(2, precip_seasonal / 2, n_days), 0)
    return temp, precip

temp, precip = generate_climate_data(n_years=30)
n_years = len(temp) // 365
temp_yearly = temp[:n_years * 365].reshape(n_years, 365)
precip_yearly = precip[:n_years * 365].reshape(n_years, 365)
annual_mean_temp = temp_yearly.mean(axis=1)
annual_total_precip = precip_yearly.sum(axis=1)
temp_trend = np.polyfit(np.arange(n_years), annual_mean_temp, 1)[0]
precip_trend = np.polyfit(np.arange(n_years), annual_total_precip, 1)[0]
print(f"Temperature trend: {temp_trend:.4f} C/year")
print(f"Precipitation trend: {precip_trend:.2f} mm/year")
print(f"Warmest year: {annual_mean_temp.argmax()}, mean: {annual_mean_temp.max():.1f}C")
print(f"Wettest year: {annual_total_precip.argmax()}, total: {annual_total_precip.max():.0f}mm")

heatwave_threshold = np.percentile(temp, 90)
heatwave_days = np.sum(temp > heatwave_threshold)
print(f"Heatwave days (>90th pctl): {heatwave_days}")

# =============================================================================
# Project 2: Rainfall Trend Analysis (CHIRPS-like)
# =============================================================================
print("\n" + "=" * 70)
print("PROJECT 2: RAINFALL TREND ANALYSIS")
print("=" * 70)

def generate_chirps_like(n_years=35, n_lat=30, n_lon=40, seed=42):
    rng = np.random.default_rng(seed)
    n_months = n_years * 12
    lats = np.linspace(-15, 15, n_lat)
    lat_factor = np.exp(-0.5 * (lats / 5)**2)[:, np.newaxis]
    months = np.arange(n_months)
    seasonal = 0.5 + 0.5 * np.sin(2 * np.pi * (months % 12) / 12 - np.pi / 2)
    trend_map = np.linspace(-0.5, 0.5, n_lat)[:, np.newaxis] * np.ones((1, n_lon))
    trend = trend_map[np.newaxis, :, :] * months[:, np.newaxis, np.newaxis] / 12
    rainfall = (100 * seasonal[:, np.newaxis, np.newaxis]
                * lat_factor[np.newaxis, :, :]
                + trend + rng.normal(0, 10, (n_months, n_lat, n_lon)))
    return np.maximum(rainfall, 0), lats

rainfall_chirps, lats = generate_chirps_like()
print(f"Rainfall shape: {rainfall_chirps.shape}")
print(f"Mean rainfall: {rainfall_chirps.mean():.1f} mm/month")

rainfall_3d = rainfall_chirps.reshape(35, 12, 30, 40)
climatology = np.nanmean(rainfall_3d, axis=0)
annual_rainfall = rainfall_3d.mean(axis=1)
trend_map = np.zeros((30, 40))
for i in range(30):
    for j in range(40):
        trend_map[i, j] = np.polyfit(np.arange(35), annual_rainfall[:, i, j], 1)[0]
print(f"Trend range: [{trend_map.min():.2f}, {trend_map.max():.2f}] mm/year")

# SPI-3 (simplified)
rainfall_flat = rainfall_chirps.reshape(35, 12, -1)
spi3 = (rainfall_flat[:, 2:].mean(axis=1) - rainfall_flat.mean(axis=(0, 1))) / rainfall_flat.std(axis=(0, 1))
drought_months = np.mean(spi3 < -1.0)
print(f"Drought months (SPI < -1): {drought_months:.1%}")

# =============================================================================
# Project 3: Temperature Analysis with Trend Detection
# =============================================================================
print("\n" + "=" * 70)
print("PROJECT 3: TEMPERATURE ANALYSIS")
print("=" * 70)

def generate_temperature_data(n_years=40, n_lat=36, n_lon=72, seed=42):
    rng = np.random.default_rng(seed)
    n_days = n_years * 365
    lats = np.linspace(-90, 90, n_lat)
    base = 30 * np.cos(np.deg2rad(lats))[:, np.newaxis]
    days = np.arange(n_days)
    seasonal = 15 * np.sin(2 * np.pi * days / 365 - np.pi / 2)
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
print(f"Tmax mean: {tmax.mean():.1f}C")
print(f"DTR mean: {dtr.mean():.1f}C")

n_years = tmax.shape[0] // 365
annual_mean = tmax[:n_years * 365].reshape(n_years, 365, *tmax.shape[1:]).mean(axis=1)
trends = np.zeros((tmax.shape[1], tmax.shape[2]))
for i in range(tmax.shape[1]):
    for j in range(tmax.shape[2]):
        trends[i, j] = np.polyfit(np.arange(n_years), annual_mean[:, i, j], 1)[0]
zonal_trend = trends.mean(axis=1)
print(f"Global mean warming: {trends.mean():.4f} C/year")
print(f"Tropics trend: {zonal_trend[:6].mean():.4f} C/year")
print(f"Poles trend: {zonal_trend[-6:].mean():.4f} C/year")

# DTR trend
dtr_annual = dtr[:n_years * 365].reshape(n_years, 365, *dtr.shape[1:]).mean(axis=1)
dtr_trend = np.polyfit(np.arange(n_years), dtr_annual.mean(axis=(1, 2)), 1)[0]
print(f"DTR trend: {dtr_trend:.4f} C/year")

# =============================================================================
# Project 4: Digital Elevation Model Processing
# =============================================================================
print("\n" + "=" * 70)
print("PROJECT 4: DEM PROCESSING")
print("=" * 70)

def generate_dem(size=300, scale=500, seed=42):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 2 * np.pi, size)
    y = np.linspace(0, 2 * np.pi, size)
    X, Y = np.meshgrid(x, y, indexing='ij')
    dem = np.zeros((size, size))
    for octave in range(6):
        freq = 2 ** octave
        amp = scale / (octave + 1)
        px = rng.uniform(0, 2 * np.pi)
        py = rng.uniform(0, 2 * np.pi)
        dem += amp * np.sin(freq * X + px) * np.cos(freq * Y + py)
    ridge = 200 * np.exp(-((X - np.pi)**2) / 0.5)
    dem += ridge
    lake = -150 * np.exp(-((X - 4)**2 + (Y - 3)**2) / 0.3)
    dem += lake
    dem = dem - dem.min()
    dem = dem / dem.max() * scale
    return dem

dem = generate_dem(size=300)
print(f"DEM: shape={dem.shape}, range=[{dem.min():.0f}, {dem.max():.0f}] m")

cellsize = 30.0
dy, dx = np.gradient(dem, cellsize, cellsize)
slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
slope_deg = np.rad2deg(slope_rad)
print(f"Slope: mean={slope_deg.mean():.1f}, max={slope_deg.max():.1f} deg")

# Terrain classification
classes = np.zeros_like(slope_deg, dtype=np.int32)
classes[slope_deg < 2] = 0
classes[(slope_deg >= 2) & (slope_deg < 8)] = 1
classes[(slope_deg >= 8) & (slope_deg < 15)] = 2
classes[(slope_deg >= 15) & (slope_deg < 30)] = 3
classes[slope_deg >= 30] = 4
labels = ['Flat', 'Gentle', 'Moderate', 'Steep', 'Very Steep']
for i, label in enumerate(labels):
    pct = (classes == i).sum() / classes.size * 100
    print(f"  {label}: {pct:.1f}%")

# =============================================================================
# Project 5: Satellite Image Processing
# =============================================================================
print("\n" + "=" * 70)
print("PROJECT 5: SATELLITE IMAGE PROCESSING")
print("=" * 70)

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
print(f"Satellite image: {sat_image.shape}")

nir, red = sat_image[4], sat_image[3]
ndvi = np.where(nir + red > 0, (nir - red) / (nir + red + 1e-10), 0)
print(f"NDVI: mean={ndvi.mean():.3f}")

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
print(f"True color shape: {true_color.shape}")
print(f"False color shape: {false_color.shape}")

# =============================================================================
# Project 6: NDVI Time Series Computation and Analysis
# =============================================================================
print("\n" + "=" * 70)
print("PROJECT 6: NDVI TIME SERIES ANALYSIS")
print("=" * 70)

def generate_ndvi_timeseries(n_years=5, n_pixels=50, seed=42):
    rng = np.random.default_rng(seed)
    n_days = n_years * 365
    base = rng.uniform(0.2, 0.8, (n_pixels, n_pixels))
    doy = np.arange(n_days) % 365
    phenology = np.clip(np.sin(2 * np.pi * (doy - 80) / 220), 0, 1)
    amplitude = rng.uniform(0.3, 0.6, (n_pixels, n_pixels))
    ndvi = (base[np.newaxis, :, :]
            + amplitude[np.newaxis, :, :] * phenology[:, np.newaxis, np.newaxis]
            + rng.normal(0, 0.05, (n_days, n_pixels, n_pixels)))
    cloud_mask = rng.random((n_days, n_pixels, n_pixels)) < 0.05
    ndvi[cloud_mask] = np.nan
    return np.clip(ndvi, -0.2, 1.0)

ndvi_ts = generate_ndvi_timeseries(n_years=5, n_pixels=50)
print(f"NDVI time series: {ndvi_ts.shape}")
print(f"NaN fraction: {np.isnan(ndvi_ts).mean():.2%}")

def fill_ndvi_nan(ndvi):
    n_days, h, w = ndvi.shape
    ndvi_filled = ndvi.copy()
    for i in range(h):
        for j in range(w):
            series = ndvi[:, i, j]
            mask = np.isnan(series)
            if mask.any():
                x = np.arange(n_days)
                ndvi_filled[:, i, j] = np.interp(x, x[~mask], series[~mask])
    return ndvi_filled

ndvi_clean = fill_ndvi_nan(ndvi_ts)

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

sos, eos = extract_phenology(ndvi_clean)
print(f"Mean SOS: {sos.mean():.0f} DOY, Mean EOS: {eos.mean():.0f} DOY")

# =============================================================================
# Project 7: Land Cover Classification Statistics
# =============================================================================
print("\n" + "=" * 70)
print("PROJECT 7: LAND COVER CLASSIFICATION")
print("=" * 70)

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
print(f"True class distribution: {np.bincount(true_labels.ravel())}")

def classify_spectral(bands):
    nir, red = bands[4], bands[3]
    ndvi = np.where(nir + red > 0, (nir - red) / (nir + red + 1e-10), 0)
    classified = np.full_like(ndvi, -1, dtype=np.int32)
    classified[(ndvi > 0.4)] = 0
    classified[(ndvi <= 0.4) & (ndvi > 0.2)] = 1
    classified[(ndvi <= 0.2) & (ndvi > -0.1)] = 2
    classified[(ndvi <= -0.1)] = 3
    return classified

classified = classify_spectral(sat_data)
valid = (true_labels >= 0) & (classified >= 0)
cm = np.zeros((4, 4), dtype=np.int64)
for t, p in zip(true_labels[valid], classified[valid]):
    cm[t, p] += 1
overall_acc = np.trace(cm) / cm.sum()
class_acc = np.diag(cm) / cm.sum(axis=1).clip(1)
print(f"Overall accuracy: {overall_acc:.2%}")
print(f"Per-class accuracy: {class_acc.round(3)}")

# =============================================================================
# Project 8: Hydrological Data Analysis
# =============================================================================
print("\n" + "=" * 70)
print("PROJECT 8: HYDROLOGICAL DATA ANALYSIS")
print("=" * 70)

def generate_hydrological_data(size=200, seed=42):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 3 * np.pi, size)
    y = np.linspace(0, 3 * np.pi, size)
    X, Y = np.meshgrid(x, y, indexing='ij')
    dem = (100 * np.sin(X / 2) * np.cos(Y / 3)
           + 50 * np.exp(-((X - 4)**2 + (Y - 5)**2) / 2)
           - 30 * np.exp(-((X - 6)**2 + (Y - 3)**2) / 1.5))
    dem = dem - dem.min() + 10
    n_hours = 8760
    rainfall = np.zeros(n_hours)
    rain_hours = rng.random(n_hours) < 0.08
    rainfall[rain_hours] = rng.exponential(5, rain_hours.sum())
    return dem, rainfall

dem_hydro, rainfall = generate_hydrological_data()
print(f"DEM shape: {dem_hydro.shape}, Rainfall total: {rainfall.sum():.0f} mm/yr")

def flow_accumulation(dem):
    h, w = dem.shape
    acc = np.ones((h, w))
    sorted_idx = np.argsort(dem.ravel())[::-1]
    rows, cols = np.unravel_index(sorted_idx, (h, w))
    for r, c in zip(rows, cols):
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w:
                if dem[nr, nc] > dem[r, c]:
                    acc[nr, nc] += acc[r, c]
    return acc

fa = flow_accumulation(dem_hydro)
streams = fa > 100
print(f"Stream network: {streams.sum()} cells")

daily_flow = rainfall.reshape(-1, 24).mean(axis=1)
sorted_flow = np.sort(daily_flow)[::-1]
exceedance = np.arange(1, len(sorted_flow) + 1) / (len(sorted_flow) + 1) * 100
q95 = sorted_flow[np.searchsorted(exceedance, 95)]
print(f"Q95 (low flow): {q95:.1f} mm/day")

# =============================================================================
# Project 9: Environmental Monitoring System
# =============================================================================
print("\n" + "=" * 70)
print("PROJECT 9: ENVIRONMENTAL MONITORING")
print("=" * 70)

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
print(f"NDVI time series: {mon_data['ndvi'].shape}")

data = mon_data
ndvi, ndwi, lst = data['ndvi'], data['ndwi'], data['lst']

def norm(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-10)

ndvi_n = norm(ndvi[-1])
ndwi_n = norm(ndwi[-1])
lst_inv = 1 - norm(lst[-1])
ehi = np.clip(0.4 * ndvi_n + 0.3 * ndwi_n + 0.3 * lst_inv, 0, 1)
print(f"EHI: mean={ehi.mean():.3f}, std={ehi.std():.3f}")

# Degradation detection
n_time, h, w = ndvi.shape
trends = np.zeros((h, w))
x = np.arange(n_time)
for i in range(h):
    for j in range(w):
        y = ndvi[:, i, j]
        if not np.isnan(y).any():
            trends[i, j] = np.polyfit(x, y, 1)[0]
degraded = trends < -0.005
print(f"Degraded pixels: {degraded.sum()} ({degraded.sum()/degraded.size:.1%})")

# =============================================================================
# Project 10: Machine Learning Data Preparation Pipeline
# =============================================================================
print("\n" + "=" * 70)
print("PROJECT 10: ML DATA PREPARATION PIPELINE")
print("=" * 70)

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
print(f"Raw data: {X_raw.shape}, features: {len(feat_names)}")
print(f"Missing: {np.isnan(X_raw).sum()} ({np.isnan(X_raw).mean():.1%})")

# Data cleaning pipeline
class DataCleaningPipeline:
    def __init__(self, iqr_multiplier=1.5):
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
            X_clean[:, i] = np.clip(X_clean[:, i], self.lower_bounds_[i], self.upper_bounds_[i])
        return X_clean

pipeline = DataCleaningPipeline()
X_clean = pipeline.fit_transform(X_raw)
print(f"NaN after cleaning: {np.isnan(X_clean).sum()}")

# Feature engineering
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
print(f"After feature engineering: {X_feat.shape}")
print(f"New features: {all_names[-3:]}")

# Train/test split with stratification
n = X_feat.shape[0]
n_test = int(n * 0.2)
rng = np.random.default_rng(42)
indices = rng.permutation(n)
test_idx = indices[:n_test]
train_idx = indices[n_test:]
X_train, X_test = X_feat[train_idx], X_feat[test_idx]
y_train, y_test = y_raw[train_idx], y_raw[test_idx]
print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

print("\n" + "=" * 70)
print("ALL 10 CAPSTONE PROJECTS COMPLETE")
print("=" * 70)
