"""
Module 11: Scientific Applications
Scientific: satellite imagery, climate, DEM, raster processing
"""
import numpy as np

print("="*60)
print("MODULE 11: SCIENTIFIC APPLICATIONS")
print("="*60)

rng = np.random.default_rng(42)

# 1. Multi-band satellite image simulation
print("\n--- Satellite Image Simulation ---")
n_bands, height, width = 6, 100, 100
satellite_image = np.zeros((n_bands, height, width), dtype=np.float32)
satellite_image[0] = rng.normal(0.05, 0.02, (height, width))
satellite_image[1] = satellite_image[0] * 0.8 + rng.normal(0.02, 0.01, (height, width))
satellite_image[2] = satellite_image[1] * 0.9 + rng.normal(0.03, 0.015, (height, width))
satellite_image[3] = satellite_image[2] * 0.6 + rng.normal(0.01, 0.01, (height, width))
satellite_image[4] = satellite_image[3] * 1.5 + rng.normal(0.15, 0.03, (height, width))
satellite_image[5] = satellite_image[4] * 0.3 + rng.normal(0.05, 0.01, (height, width))
satellite_image = np.clip(satellite_image, 0, 1)

band_names = ['Coastal', 'Blue', 'Green', 'Red', 'NIR', 'SWIR']
for i, name in enumerate(band_names):
    print(f"{name:10s}: mean={satellite_image[i].mean():.4f}, std={satellite_image[i].std():.4f}")

# 2. Spectral indices
print("\n--- Spectral Indices ---")
nir = satellite_image[4]
red = satellite_image[3]
green = satellite_image[2]

# NDVI
ndvi = np.where(nir + red > 0, (nir - red) / (nir + red + 1e-10), 0)
print(f"NDVI range: [{ndvi.min():.4f}, {ndvi.max():.4f}], mean: {ndvi.mean():.4f}")
dense_veg = (ndvi > 0.6).sum()
sparse_veg = ((ndvi > 0.2) & (ndvi <= 0.6)).sum()
print(f"Dense veg: {dense_veg}, Sparse veg: {sparse_veg}")

# NDWI
ndwi = np.where(green + nir > 0, (green - nir) / (green + nir + 1e-10), 0)
water_mask = ndwi > 0.0
print(f"Water pixels: {water_mask.sum()} ({water_mask.sum()/water_mask.size*100:.1f}%)")

# EVI
blue = satellite_image[1]
evi_denom = nir + 6.0 * red - 7.5 * blue + 1.0
evi = 2.5 * np.where(np.abs(evi_denom) > 1e-10, (nir - red) / evi_denom, 0)
print(f"EVI range: [{evi.min():.4f}, {evi.max():.4f}]")

# NDBI
swir = satellite_image[5]
ndbi = np.where(swir + nir > 0, (swir - nir) / (swir + nir + 1e-10), 0)
urban_mask = ndbi > 0.0
print(f"Built-up pixels: {urban_mask.sum()} ({urban_mask.sum()/urban_mask.size*100:.1f}%)")

# 3. Climate data processing
print("\n--- Climate Data Processing ---")
n_years, n_lat, n_lon = 30, 20, 30
months_per_year = 12
lat_vals = np.linspace(-10, 10, n_lat)

rainfall = np.zeros((n_years * months_per_year, n_lat, n_lon))
for year in range(n_years):
    for month in range(months_per_year):
        t = year * months_per_year + month
        seasonal = 50 + 30 * np.sin(2 * np.pi * month / 12) ** 2
        spatial = np.exp(-0.1 * lat_vals ** 2)[:, np.newaxis]
        noise = rng.normal(0, 10, (n_lat, n_lon))
        rainfall[t] = seasonal * spatial + noise
rainfall = np.maximum(rainfall, 0)
print(f"Rainfall shape: {rainfall.shape}")
print(f"Monthly mean: {rainfall.mean():.1f} mm")

# Climatology and anomalies
rainfall_3d = rainfall.reshape(n_years, months_per_year, n_lat, n_lon)
climatology = np.nanmean(rainfall_3d, axis=0)
anomalies = rainfall_3d - climatology[np.newaxis, :, :, :]
rainfall_std = np.nanstd(rainfall_3d, axis=0)
extreme_mask = np.abs(anomalies) > 2 * rainfall_std[np.newaxis, :, :, :]
print(f"Extreme anomalies: {extreme_mask.sum()} ({extreme_mask.sum()/extreme_mask.size:.2%})")

# 4. DEM processing
print("\n--- DEM Processing ---")

def generate_terrain(nx, ny, scale=50.0, seed=42):
    rng = np.random.default_rng(seed)
    x = np.arange(nx) / nx * 2 * np.pi
    y = np.arange(ny) / ny * 2 * np.pi
    X, Y = np.meshgrid(x, y, indexing='ij')
    elevation = np.zeros((nx, ny))
    for octave in range(4):
        freq = 2 ** octave
        phase_x = rng.uniform(0, 2 * np.pi)
        phase_y = rng.uniform(0, 2 * np.pi)
        amp = scale / (octave + 1)
        elevation += amp * (np.sin(freq * X + phase_x) * np.cos(freq * Y + phase_y)
                           + rng.normal(0, 0.1, (nx, ny)))
    return elevation - elevation.min()

dem = generate_terrain(200, 200, scale=50.0)
dem = dem / dem.max() * 500
print(f"DEM shape: {dem.shape}, range: [{dem.min():.1f}, {dem.max():.1f}] m")

# Slope
dy, dx = np.gradient(dem, 30.0, 30.0)
slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
slope_deg = np.rad2deg(slope_rad)
print(f"Slope: mean={slope_deg.mean():.1f}, max={slope_deg.max():.1f} deg")

# Aspect
aspect_rad = np.arctan2(-dy, dx)
aspect_deg = (450 - np.rad2deg(aspect_rad)) % 360
print(f"Aspect range: [{aspect_deg.min():.1f}, {aspect_deg.max():.1f}] deg")

# Hillshade
azimuth, altitude = 315, 45
az_rad = np.deg2rad(360 - azimuth + 90)
al_rad = np.deg2rad(altitude)
hillshade = (np.sin(al_rad) * np.cos(slope_rad)
             + np.cos(al_rad) * np.sin(slope_rad) * np.cos(az_rad - aspect_rad))
hillshade = np.clip(hillshade, 0, 1)
print(f"Hillshade range: [{hillshade.min():.4f}, {hillshade.max():.4f}]")

# 5. Environmental monitoring
print("\n--- Environmental Monitoring ---")

def environmental_health_score(ndvi, ndwi, evi):
    def normalize(arr):
        return (arr - arr.min()) / (arr.max() - arr.min() + 1e-10)
    ndvi_n = normalize(ndvi)
    ndwi_n = normalize(ndwi)
    evi_n = normalize(evi)
    score = 0.4 * ndvi_n + 0.3 * evi_n + 0.3 * ndwi_n
    return np.clip(score, 0, 1)

health = environmental_health_score(ndvi, ndwi, evi)
print(f"Environmental health: mean={health.mean():.3f}, std={health.std():.3f}")

categories = np.digitize(health, bins=[0.25, 0.5, 0.75])
labels = ['Degraded', 'Stressed', 'Moderate', 'Healthy']
for cat, label in enumerate(labels):
    count = (categories == cat).sum()
    print(f"  {label}: {count} pixels ({count/categories.size*100:.1f}%)")

# 6. Change detection
print("\n--- Change Detection ---")
ndvi_ts = np.zeros((23, 100, 100))
for t in range(23):
    doy = t * 16
    phenology = 0.4 + 0.4 * np.sin(2 * np.pi * (doy - 80) / 365)
    ndvi_ts[t] = np.clip(phenology + rng.normal(0, 0.05, (100, 100)), -0.2, 1.0)

delta_ndvi = ndvi_ts[-1] - ndvi_ts[0]
threshold = 0.15
degradation = (delta_ndvi < -threshold).sum()
improvement = (delta_ndvi > threshold).sum()
stable = (np.abs(delta_ndvi) <= threshold).sum()
total = delta_ndvi.size
print(f"Degradation: {degradation} ({degradation/total*100:.1f}%)")
print(f"Stable: {stable} ({stable/total*100:.1f}%)")
print(f"Improvement: {improvement} ({improvement/total*100:.1f}%)")

print("\nModule 11 complete!")
