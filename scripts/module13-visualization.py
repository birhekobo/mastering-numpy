"""
Module 13: Visualization with NumPy
Visualization with Matplotlib: line, hist, scatter, heatmap, surface, contour
"""
import numpy as np

print("="*60)
print("MODULE 13: VISUALIZATION WITH NUMPY")
print("="*60)

# Note: This script generates data for visualization but does not display plots
# when run non-interactively. The data is prepared and printed instead.

rng = np.random.default_rng(42)

# 1. Line chart data preparation
print("\n--- Line Chart Data ---")
days = np.arange(365)
temperature = 15 + 10 * np.sin(2 * np.pi * days / 365 - np.pi/2)
temperature += rng.normal(0, 2, 365)

# Moving average smoothing
window = 15
weights = np.ones(window) / window
smoothed = np.convolve(temperature, weights, mode='same')
print(f"Temperature range: [{temperature.min():.1f}, {temperature.max():.1f}]C")
print(f"Smoothed range: [{smoothed.min():.1f}, {smoothed.max():.1f}]C")

# Multiple mathematical functions
x = np.linspace(0, 4 * np.pi, 500)
print(f"sin(x) range: [{np.sin(x).min():.3f}, {np.sin(x).max():.3f}]")
print(f"cos(x) range: [{np.cos(x).min():.3f}, {np.cos(x).max():.3f}]")

# Phase-shifted waves
phases = np.linspace(0, np.pi, 6)
for phase in phases:
    y = np.sin(x + phase)
    print(f"  sin(x + {phase:.2f}): mean={y.mean():.3f}")

# 2. Histogram data
print("\n--- Histogram Data ---")
normal_data = rng.normal(0, 1, 10000)
exponential_data = rng.exponential(1, 10000)
uniform_data = rng.uniform(-2, 2, 10000)

counts, edges = np.histogram(normal_data, bins=30)
print(f"Histogram: {counts.sum()} points, {len(edges)-1} bins")
print(f"First bin: [{edges[0]:.2f}, {edges[1]:.2f}] = {counts[0]}")

# Freedman-Diaconis bins
def freedman_diaconis_bins(data):
    q25, q75 = np.percentile(data, [25, 75])
    iqr = q75 - q25
    bin_width = 2 * iqr / (len(data) ** (1/3))
    if bin_width == 0:
        return int(np.sqrt(len(data)))
    return int(np.ceil((data.max() - data.min()) / bin_width))

print(f"Freedman-Diaconis bins: {freedman_diaconis_bins(normal_data)}")

# 2D histogram
mean = [0, 0]
cov = [[1, 0.7], [0.7, 1]]
x_2d, y_2d = rng.multivariate_normal(mean, cov, 10000).T
hist_2d, x_edges, y_edges = np.histogram2d(x_2d, y_2d, bins=40)
print(f"2D histogram shape: {hist_2d.shape}, peak: {hist_2d.max()}")

# 3. Scatter plot data
print("\n--- Scatter Plot Data ---")
n_points = 500
cluster_1 = rng.multivariate_normal([2, 2], [[0.5, 0.3], [0.3, 0.5]], n_points // 3)
cluster_2 = rng.multivariate_normal([-2, -2], [[0.5, -0.3], [-0.3, 0.5]], n_points // 3)
cluster_3 = rng.multivariate_normal([3, -3], [[0.8, 0], [0, 0.8]], n_points // 3)
X_scatter = np.vstack([cluster_1, cluster_2, cluster_3])
labels = np.array([0]*(n_points//3) + [1]*(n_points//3) + [2]*(n_points//3))
print(f"Scatter data: {X_scatter.shape}, classes: {np.bincount(labels)}")

# Hexbin data
n_dense = 50000
x_dense = rng.normal(0, 1, n_dense)
y_dense = x_dense * 0.7 + rng.normal(0, 0.5, n_dense)
print(f"Hexbin data: {n_dense} points")

# 4. Heatmap data - correlation matrix
print("\n--- Heatmap Data ---")
n_features = 8
A = rng.normal(0, 1, (n_features, n_features))
corr_true = A.T @ A
corr_true /= np.max(np.abs(corr_true))
data_matrix = rng.multivariate_normal(np.zeros(n_features), corr_true, 500)
corr_sample = np.corrcoef(data_matrix, rowvar=False)
print("Correlation matrix:\n", corr_sample.round(2))

# Temperature field
lat = np.linspace(-90, 90, 100)
lon = np.linspace(-180, 180, 200)
LON, LAT = np.meshgrid(lon, lat)
temp_field = 30 * np.cos(np.deg2rad(LAT)) - 5 * np.sin(np.deg2rad(LON)) * np.cos(np.deg2rad(LAT))
print(f"Temperature field shape: {temp_field.shape}")
print(f"Temp range: [{temp_field.min():.1f}, {temp_field.max():.1f}]C")

# 5. Meshgrid and surface data
print("\n--- Surface/Contour Data ---")
x = np.linspace(-5, 5, 50)
y = np.linspace(-5, 5, 50)
X, Y = np.meshgrid(x, y)
R = np.sqrt(X**2 + Y**2)
Z = np.sinc(R / np.pi)
print(f"Meshgrid shapes: X={X.shape}, Y={Y.shape}, Z={Z.shape}")
print(f"Z range: [{Z.min():.4f}, {Z.max():.4f}]")

# Terrain for contour
x = np.linspace(-10, 10, 200)
y = np.linspace(-10, 10, 200)
X, Y = np.meshgrid(x, y)
Z_terrain = (5 * np.sin(X/3) * np.cos(Y/3)
             + 3 * np.sin(np.sqrt(X**2 + Y**2)/2)
             - 2 * np.exp(-((X-3)**2 + (Y+3)**2)/5)
             + 3 * np.exp(-((X+4)**2 + (Y-4)**2)/8))
print(f"Terrain range: [{Z_terrain.min():.1f}, {Z_terrain.max():.1f}]")

# 6. Spectral signatures
print("\n--- Spectral Signatures ---")
wavelengths = np.array([443, 490, 560, 665, 842, 1610, 2190])
vegetation = np.array([0.03, 0.05, 0.08, 0.05, 0.45, 0.25, 0.12])
water = np.array([0.08, 0.06, 0.04, 0.02, 0.01, 0.01, 0.005])
bare_soil = np.array([0.10, 0.12, 0.15, 0.18, 0.22, 0.28, 0.25])
urban = np.array([0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.20])

print("Spectral signatures:")
for name, sig in [("Vegetation", vegetation), ("Water", water),
                   ("Bare Soil", bare_soil), ("Urban", urban)]:
    print(f"  {name:10s}: {sig}")

print("\n--- To display plots, run in Jupyter or add plt.show() ---")
print("Example usage:")
print("  import matplotlib.pyplot as plt")
print("  plt.plot(days, temperature)")
print("  plt.show()")

print("\nModule 13 complete!")
