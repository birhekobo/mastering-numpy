---
title: "Module 13: Visualization with NumPy"
---

# Module 13: Visualization with NumPy

## Learning Objectives

- [ ] Generate line charts for time series and mathematical functions
- [ ] Create histograms with `np.histogram` and understand bin selection
- [ ] Build scatter plots with colormaps for 2D data visualization
- [ ] Construct heatmaps using 2D histograms and `imshow`
- [ ] Generate 3D surface plots with meshgrid
- [ ] Create contour plots for topographic and atmospheric data
- [ ] Integrate NumPy arrays with Plotly for interactive visualization
- [ ] Compose multi-panel figures with subplots
- [ ] Apply visualization best practices for scientific publication
- [ ] Produce temperature maps, elevation surfaces, and spectral signatures

---

## Line Charts

Line charts are the workhorse of scientific visualization. With NumPy generating the data and Matplotlib handling rendering, they form a powerful combination.

### Time Series Data

```python
import numpy as np
import matplotlib.pyplot as plt

# Generate synthetic temperature time series
rng = np.random.default_rng(42)
days = np.arange(365)

# Annual temperature cycle with noise
temperature = 15 + 10 * np.sin(2 * np.pi * days / 365 - np.pi/2)
temperature += rng.normal(0, 2, 365)

# Create the plot
plt.figure(figsize=(10, 5))
plt.plot(days, temperature, color='#E74C3C', linewidth=0.8, alpha=0.7)
plt.xlabel('Day of Year')
plt.ylabel('Temperature (°C)')
plt.title('Synthetic Daily Temperature Time Series')
plt.grid(True, alpha=0.3)

# Add a smoothed line using moving average
window = 15
weights = np.ones(window) / window
smoothed = np.convolve(temperature, weights, mode='same')
plt.plot(days, smoothed, color='#2C3E50', linewidth=2, label='15-day moving average')
plt.legend()
plt.tight_layout()
plt.show()
```

### Mathematical Functions

```python
# Generate data for multiple mathematical functions
x = np.linspace(0, 4 * np.pi, 500)

plt.figure(figsize=(10, 6))
plt.plot(x, np.sin(x), label='sin(x)', linewidth=2)
plt.plot(x, np.cos(x), label='cos(x)', linewidth=2)
plt.plot(x, np.sin(x) * np.exp(-x/10), label='sin(x)·exp(-x/10)', 
         linewidth=2, linestyle='--')
plt.axhline(y=0, color='gray', linewidth=0.5)
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Mathematical Functions')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

### Multiple Lines with Custom Styles

```python
# Generate data for multiple sine waves with phase shifts
x = np.linspace(0, 2 * np.pi, 200)
phases = np.linspace(0, np.pi, 6)
colors = plt.cm.viridis(np.linspace(0, 1, len(phases)))

plt.figure(figsize=(10, 5))
for phase, color in zip(phases, colors):
    y = np.sin(x + phase)
    plt.plot(x, y, color=color, label=f'φ = {phase:.2f}', linewidth=1.5)

plt.xlabel('x')
plt.ylabel('sin(x + φ)')
plt.title('Phase-Shifted Sine Waves')
plt.legend(loc='upper right', ncol=2)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

```{admonition} tip
:class: tip
Use `np.linspace` for generating x-values rather than `np.arange` to ensure you get exactly the number of points you want. For smooth curves, 500-1000 points is typically sufficient. For publication-quality figures, use vector formats (PDF/SVG) and set `dpi=300` for raster formats.
```

---

## Histograms

Histograms reveal the underlying distribution of data. NumPy's `np.histogram` computes binned counts, while Matplotlib's `plt.hist` handles both computation and plotting.

### Basic Histograms

```python
# Generate data from different distributions
rng = np.random.default_rng(42)
normal_data = rng.normal(0, 1, 10000)
exponential_data = rng.exponential(1, 10000)
uniform_data = rng.uniform(-2, 2, 10000)

# NumPy histogram
counts, edges = np.histogram(normal_data, bins=30)
print(f"First bin: [{edges[0]:.2f}, {edges[1]:.2f}] has {counts[0]} points")
print(f"Total points in histogram: {counts.sum()}")

# Plotting
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

datasets = [('Normal', normal_data, '#3498DB'),
            ('Exponential', exponential_data, '#E67E22'),
            ('Uniform', uniform_data, '#2ECC71')]

for ax, (name, data, color) in zip(axes, datasets):
    ax.hist(data, bins=30, color=color, alpha=0.7, edgecolor='white', linewidth=0.5)
    ax.set_title(f'{name} Distribution')
    ax.set_xlabel('Value')
    ax.set_ylabel('Frequency')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

### Understanding Bins

The choice of bin width dramatically affects histogram interpretation:

```python
# Freedman-Diaconis rule for optimal bin width
def freedman_diaconis_bins(data):
    """Calculate optimal number of bins using the Freedman-Diaconis rule."""
    q25, q75 = np.percentile(data, [25, 75])
    iqr = q75 - q25
    bin_width = 2 * iqr / (len(data) ** (1/3))
    if bin_width == 0:
        return int(np.sqrt(len(data)))
    return int(np.ceil((data.max() - data.min()) / bin_width))

data = rng.normal(0, 1, 1000)

# Compare different binning strategies
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

bins_options = [
    (5, 'Too few bins (5)'),
    (50, 'Too many bins (50)'),
    ('auto', 'Matplotlib auto'),
    (freedman_diaconis_bins(data), f'Freedman-Diaconis ({freedman_diaconis_bins(data)})')
]

for ax, (bins, title) in zip(axes.flat, bins_options):
    ax.hist(data, bins=bins, color='#3498DB', alpha=0.7, edgecolor='white')
    ax.set_title(title)
    ax.set_xlabel('Value')
    ax.set_ylabel('Frequency')

plt.tight_layout()
plt.show()
```

### 2D Histograms

```python
# Generate correlated 2D data
mean = [0, 0]
cov = [[1, 0.7], [0.7, 1]]
x_2d, y_2d = rng.multivariate_normal(mean, cov, 10000).T

# 2D histogram
hist_2d, x_edges, y_edges = np.histogram2d(x_2d, y_2d, bins=40)

plt.figure(figsize=(8, 6))
plt.imshow(hist_2d.T, origin='lower', extent=[x_edges[0], x_edges[-1], 
                                               y_edges[0], y_edges[-1]],
           cmap='viridis', aspect='auto')
plt.colorbar(label='Count')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('2D Histogram of Correlated Data')
plt.tight_layout()
plt.show()

print(f"2D histogram shape: {hist_2d.shape}")
print(f"Peak count: {hist_2d.max()}")
```

```{admonition} note
:class: note
The Freedman-Diaconis rule is a robust bin-width estimator that minimizes the difference between the histogram and the underlying distribution. It works well for most unimodal distributions. For multi-modal data, consider using kernel density estimation instead (`scipy.stats.gaussian_kde`).
```

---

## Scatter Plots

Scatter plots visualize relationships between two variables. NumPy arrays provide the coordinates, and Matplotlib maps them to visual channels.

### Basic Scatter with Colormaps

```python
# Generate data with clusters
rng = np.random.default_rng(42)
n_points = 500

# Three clusters
cluster_1 = rng.multivariate_normal([2, 2], [[0.5, 0.3], [0.3, 0.5]], n_points // 3)
cluster_2 = rng.multivariate_normal([-2, -2], [[0.5, -0.3], [-0.3, 0.5]], n_points // 3)
cluster_3 = rng.multivariate_normal([3, -3], [[0.8, 0], [0, 0.8]], n_points // 3)

X_scatter = np.vstack([cluster_1, cluster_2, cluster_3])
labels = np.array([0]*(n_points//3) + [1]*(n_points//3) + [2]*(n_points//3))

plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_scatter[:, 0], X_scatter[:, 1], 
                      c=labels, cmap='Set2', s=50, alpha=0.7,
                      edgecolors='black', linewidth=0.5)
plt.colorbar(scatter, label='Class')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('Scatter Plot with Color-Coded Clusters')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

### Size-Encoded Scatter

```python
# Generate synthetic data with three variables
n = 200
x_var = rng.uniform(0, 10, n)
y_var = 2 * x_var + rng.normal(0, 1, n)
size_var = np.abs(rng.normal(0, 1, n)) * 100  # point size
color_var = x_var * y_var  # color intensity

plt.figure(figsize=(10, 8))
scatter = plt.scatter(x_var, y_var, s=size_var, c=color_var, 
                      cmap='plasma', alpha=0.6, edgecolors='gray', linewidth=0.5)
plt.colorbar(scatter, label='X × Y Product')
plt.xlabel('Variable X')
plt.ylabel('Variable Y')
plt.title('Scatter Plot with Point Size and Color Encoding')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

### Hexbin Plot for Dense Data

```python
# For dense scatter plots, hexbin avoids overplotting
n_dense = 50000
x_dense = rng.normal(0, 1, n_dense)
y_dense = x_dense * 0.7 + rng.normal(0, 0.5, n_dense)

plt.figure(figsize=(10, 8))
hb = plt.hexbin(x_dense, y_dense, gridsize=40, cmap='inferno', 
                mincnt=1, edgecolors='none')
plt.colorbar(hb, label='Count')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Hexbin Plot (50000 points)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

```{admonition} tip
:class: tip
For scatter plots with >10,000 points, use `hexbin` or `rasterized=True` to avoid PDF/SVG files becoming huge. Alternatively, reduce point size to 1-2 pixels and set `alpha` low to show density patterns.
```

---

## Heatmaps

Heatmaps display matrix values as color-coded cells, ideal for correlation matrices, spatial data, and confusion matrices.

### Correlation Matrix Heatmap

```python
# Generate correlated features
n_features = 8
n_samples = 500

# Create a random correlation matrix
A = rng.normal(0, 1, (n_features, n_features))
corr_true = A.T @ A  # positive semi-definite
corr_true /= np.max(np.abs(corr_true))  # normalize

# Generate data with this correlation structure
data_matrix = rng.multivariate_normal(np.zeros(n_features), corr_true, n_samples)

# Compute sample correlation
corr_sample = np.corrcoef(data_matrix, rowvar=False)

# Create heatmap
plt.figure(figsize=(10, 8))
im = plt.imshow(corr_sample, cmap='RdBu_r', vmin=-1, vmax=1, aspect='equal')
plt.colorbar(im, label='Correlation', shrink=0.8)

# Add text annotations
for i in range(n_features):
    for j in range(n_features):
        plt.text(j, i, f'{corr_sample[i, j]:.2f}', 
                ha='center', va='center', fontsize=8,
                color='white' if np.abs(corr_sample[i, j]) > 0.5 else 'black')

plt.xticks(range(n_features), [f'F{i+1}' for i in range(n_features)])
plt.yticks(range(n_features), [f'F{i+1}' for i in range(n_features)])
plt.title('Correlation Matrix Heatmap')
plt.tight_layout()
plt.show()
```

### Spatial Data Heatmap (Temperature Map)

```python
# Generate synthetic temperature field
lat = np.linspace(-90, 90, 100)
lon = np.linspace(-180, 180, 200)
LON, LAT = np.meshgrid(lon, lat)

# Temperature = f(latitude) with zonal asymmetries
temp_field = 30 * np.cos(np.deg2rad(LAT)) - 5 * np.sin(np.deg2rad(LON)) * np.cos(np.deg2rad(LAT))
temp_field += rng.normal(0, 1, temp_field.shape)

plt.figure(figsize=(14, 6))
im = plt.imshow(temp_field, extent=[-180, 180, -90, 90], 
                cmap='coolwarm', aspect='auto', origin='lower')
plt.colorbar(im, label='Temperature (°C)', shrink=0.8)
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Synthetic Global Temperature Field')
plt.grid(False)
plt.tight_layout()
plt.show()
```

### Matrix Visualization

```python
# Visualize matrix structure
def visualize_matrix(matrix, title='Matrix Structure', cmap='viridis'):
    """Visualize a matrix with color mapping."""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, cmap=cmap, aspect='auto', interpolation='none')
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    ax.set_xlabel('Columns')
    ax.set_ylabel('Rows')
    plt.tight_layout()
    return fig

# Create a sparse-like matrix
sparse_matrix = np.zeros((50, 50))
sparse_matrix[rng.integers(0, 50, 100), rng.integers(0, 50, 100)] = rng.uniform(0, 1, 100)

visualize_matrix(sparse_matrix, 'Sparse Matrix Pattern', cmap='hot')
plt.show()
```

```{admonition} warning
:class: warning
When using `imshow` for heatmaps, pay attention to array orientation. `imshow` expects row=0 at the top by default. Use `origin='lower'` for geographic data or when row 0 should be at the bottom. For non-spatial heatmaps, `origin='upper'` (default) is usually correct.
```

---

## Surface and 3D Plots

### Meshgrid Generation

`np.meshgrid` creates coordinate matrices from 1D coordinate vectors, essential for 3D visualization:

```python
x = np.linspace(-5, 5, 50)
y = np.linspace(-5, 5, 50)
X, Y = np.meshgrid(x, y)

# Evaluate function on the grid
Z = np.sin(np.sqrt(X**2 + Y**2))

print(f"X shape: {X.shape}")
print(f"Y shape: {Y.shape}")
print(f"Z shape: {Z.shape}")
```

### 3D Surface Plot

```python
from mpl_toolkits.mplot3d import Axes3D

# Create more interesting surface
x = np.linspace(-3, 3, 100)
y = np.linspace(-3, 3, 100)
X, Y = np.meshgrid(x, y)

# Sombrero function
R = np.sqrt(X**2 + Y**2)
Z = np.sinc(R / np.pi)  # sin(x)/x in 2D

fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(X, Y, Z, cmap='viridis', 
                       linewidth=0, antialiased=True, alpha=0.9)
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Z value')
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Sombrero Function: $\\mathrm{sinc}(\\sqrt{X^2 + Y^2})$')
plt.tight_layout()
plt.show()
```

### Wireframe Plot

```python
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')
wire = ax.plot_wireframe(X, Y, Z, rstride=5, cstride=5, 
                         color='#3498DB', alpha=0.6, linewidth=0.5)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Wireframe Plot')
plt.tight_layout()
plt.show()
```

### 3D Scatter Plot

```python
# Generate 3D point cloud
n_3d = 500
theta = rng.uniform(0, 2*np.pi, n_3d)
phi = rng.uniform(0, np.pi, n_3d)

# Points on a sphere with noise
r = 1 + rng.normal(0, 0.1, n_3d)
x_sphere = r * np.sin(phi) * np.cos(theta)
y_sphere = r * np.sin(phi) * np.sin(theta)
z_sphere = r * np.cos(phi)

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(x_sphere, y_sphere, z_sphere, c=theta, cmap='viridis', 
                s=20, alpha=0.7)
fig.colorbar(sc, ax=ax, shrink=0.5, label='Angle θ')
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('3D Scatter: Noisy Sphere')
plt.tight_layout()
plt.show()
```

```{admonition} note
:class: note
`np.meshgrid` with `indexing='ij'` returns matrices aligned with matrix indexing (row, column), while `indexing='xy'` (default) returns Cartesian coordinates. For image processing, use 'ij'. For mathematical functions and 3D plots, use 'xy'.
```

---

## Contour Plots

Contour plots display 3D data as 2D slices with contour lines, essential for topographic and atmospheric data.

### Filled Contour Plot

```python
# Generate synthetic topographic data
x = np.linspace(-10, 10, 200)
y = np.linspace(-10, 10, 200)
X, Y = np.meshgrid(x, y)

# Create terrain with multiple features
Z_terrain = (5 * np.sin(X/3) * np.cos(Y/3) 
             + 3 * np.sin(np.sqrt(X**2 + Y**2)/2)
             - 2 * np.exp(-((X-3)**2 + (Y+3)**2)/5)
             + 3 * np.exp(-((X+4)**2 + (Y-4)**2)/8))

plt.figure(figsize=(12, 8))
contour_filled = plt.contourf(X, Y, Z_terrain, levels=20, cmap='terrain')
contour_lines = plt.contour(X, Y, Z_terrain, levels=10, colors='black', 
                           linewidths=0.5)
plt.clabel(contour_lines, inline=True, fontsize=8, fmt='%.1f')
plt.colorbar(contour_filled, label='Elevation')
plt.xlabel('X (km)')
plt.ylabel('Y (km)')
plt.title('Topographic Map with Contour Lines')
plt.tight_layout()
plt.show()
```

### Atmospheric Pressure Map

```python
# Simulate weather map with isobars
lat_range = np.linspace(25, 50, 100)
lon_range = np.linspace(-125, -65, 150)
LON2, LAT2 = np.meshgrid(lon_range, lat_range)

# Pressure field with high and low pressure systems
pressure = 1013.25  # mean sea-level pressure in hPa
pressure += 20 * np.exp(-((LON2 - (-100))**2 + (LAT2 - 35)**2) / 200)  # high
pressure -= 25 * np.exp(-((LON2 - (-80))**2 + (LAT2 - 28)**2) / 150)   # low
pressure += 10 * np.sin(LON2/10) * np.cos(LAT2/10)                      # waves

plt.figure(figsize=(12, 8))
contour = plt.contourf(LON2, LAT2, pressure, levels=20, cmap='RdYlBu_r')
iso = plt.contour(LON2, LAT2, pressure, levels=np.arange(990, 1040, 4), 
                  colors='black', linewidths=0.8)
plt.clabel(iso, inline=True, fontsize=8, fmt='%.0f')
plt.colorbar(contour, label='Pressure (hPa)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Synthetic Mean Sea-Level Pressure Map')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

### Multiple Axes Contour

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Different contour styles
titles = ['Filled (contourf)', 'Lines (contour)', 'Both Combined']
cmaps = ['viridis', None, 'terrain']

for ax, title in zip(axes, titles):
    if title == 'Lines (contour)':
        cs = ax.contour(X, Y, Z_terrain, levels=15, colors='#2C3E50', linewidths=0.8)
        ax.clabel(cs, inline=True, fontsize=8)
    elif title == 'Both Combined':
        ax.contourf(X, Y, Z_terrain, levels=15, cmap='terrain', alpha=0.7)
        cs = ax.contour(X, Y, Z_terrain, levels=8, colors='black', linewidths=0.5)
        ax.clabel(cs, inline=True, fontsize=8)
    else:
        ax.contourf(X, Y, Z_terrain, levels=15, cmap='terrain')
    
    ax.set_title(title)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_aspect('equal')

plt.tight_layout()
plt.show()
```

```{admonition} tip
:class: tip
Use `contourf` (filled) for continuous data like elevation or temperature, and `contour` (lines) for discrete intervals or when you need label annotations. For publication, combine both: filled contours for visual impact with overlaid labeled contour lines for precise values.
```

---

## Interactive Plotly Integration

Plotly creates interactive, web-based visualizations directly from NumPy arrays. Install with `pip install plotly`.

```python
import plotly.graph_objects as go
import plotly.express as px

# Line chart
x_plotly = np.linspace(0, 10, 200)
y_plotly = np.sin(x_plotly) * np.exp(-x_plotly/5)

fig_line = go.Figure()
fig_line.add_trace(go.Scatter(x=x_plotly, y=y_plotly, 
                             mode='lines', name='Damped sine',
                             line=dict(color='#E74C3C', width=2)))
fig_line.update_layout(title='Interactive Line Plot',
                      xaxis_title='X', yaxis_title='Y',
                      hovermode='x unified')
fig_line.show()
```

### Interactive Heatmap

```python
# Correlation matrix heatmap
corr_data = np.corrcoef(rng.standard_normal((500, 8)), rowvar=False)

fig_heatmap = go.Figure(data=go.Heatmap(
    z=corr_data,
    x=[f'F{i+1}' for i in range(8)],
    y=[f'F{i+1}' for i in range(8)],
    colorscale='RdBu_r',
    zmin=-1, zmax=1,
    text=np.round(corr_data, 2),
    texttemplate='%{text}',
    textfont=dict(size=10)))

fig_heatmap.update_layout(title='Interactive Correlation Matrix',
                         width=600, height=600)
fig_heatmap.show()
```

### Interactive 3D Surface

```python
x_3d = np.linspace(-5, 5, 100)
y_3d = np.linspace(-5, 5, 100)
X_3d, Y_3d = np.meshgrid(x_3d, y_3d)
Z_3d = np.sin(np.sqrt(X_3d**2 + Y_3d**2))

fig_surface = go.Figure(data=[go.Surface(z=Z_3d, x=x_3d, y=y_3d,
                                         colorscale='viridis')])
fig_surface.update_layout(title='Interactive 3D Surface',
                         scene=dict(xaxis_title='X',
                                   yaxis_title='Y',
                                   zaxis_title='Z'),
                         width=800, height=600)
fig_surface.show()
```

### Fast Interactive with Express

For quick exploratory plots:

```python
# Create DataFrame-like data
df_data = np.column_stack([
    np.random.normal(0, 1, 500),
    np.random.normal(2, 1.5, 500),
    np.random.choice(['A', 'B', 'C'], 500)
])

# Plotly Express scatter
fig = px.scatter(x=df_data[:, 0], y=df_data[:, 1], 
                 color=df_data[:, 2], 
                 title='Express Scatter Plot',
                 labels={'x': 'Feature 1', 'y': 'Feature 2', 'color': 'Category'})
fig.show()
```

```{admonition} note
:class: note
Plotly is particularly useful for:
- **Exploratory analysis**: Zoom, pan, and hover provide instant data inspection
- **Dashboard integration**: Plotly figures work natively in Dash, Jupyter, and HTML exports
- **Large datasets**: Use `plotly.graph_objects` with `scattergl` for WebGL-accelerated rendering of millions of points
```

---

## Subplots and Figure Composition

### Programmatic Subplot Layout

```python
# Create a 2x3 grid of subplots
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

# Generate data
x_sub = np.linspace(0, 2*np.pi, 100)
functions = [np.sin, np.cos, np.tan, np.sinc, np.exp, np.log]

for ax, func in zip(axes.flat, functions):
    y_sub = func(x_sub) if func != np.log else np.log(x_sub + 1)
    ax.plot(x_sub, y_sub)
    ax.set_title(func.__name__)
    ax.grid(True, alpha=0.3)

plt.suptitle('Function Explorer', fontsize=14, y=1.02)
plt.tight_layout()
plt.show()
```

### Shared Axes and Colorbar

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

x_shared = np.linspace(0, 10, 200)
for i, (ax, amp, freq) in enumerate(zip(axes, [1, 2, 3], [1, 0.5, 2])):
    y_shared = amp * np.sin(freq * x_shared) * np.exp(-x_shared/5)
    ax.plot(x_shared, y_shared)
    ax.set_title(f'amp={amp}, freq={freq}')
    ax.set_xlabel('X')
    if i == 0:
        ax.set_ylabel('Y')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

### Inset Plots

```python
fig, ax_main = plt.subplots(figsize=(10, 8))

# Main plot
x_main = np.linspace(-5, 5, 500)
y_main = np.sinc(x_main / np.pi)
ax_main.plot(x_main, y_main, 'b-', linewidth=2)
ax_main.set_xlabel('X')
ax_main.set_ylabel('sinc(x)')
ax_main.set_title('Main Plot with Zoomed Inset')
ax_main.grid(True, alpha=0.3)

# Inset: zoomed region
ax_inset = fig.add_axes([0.55, 0.55, 0.3, 0.3])
zoom_region = (x_main > -2) & (x_main < 2)
ax_inset.plot(x_main[zoom_region], y_main[zoom_region], 'r-', linewidth=2)
ax_inset.set_title('Zoomed Region', fontsize=10)
ax_inset.grid(True, alpha=0.3)

plt.show()
```

```{admonition} tip
:class: tip
For publication-quality scientific figures:
1. Use `plt.subplots` with `figsize` appropriate for the target journal width (typically 3.5 in for single-column, 7 in for double-column)
2. Use `constrained_layout=True` or `tight_layout()` to prevent label clipping
3. Set font sizes explicitly with `plt.rcParams.update({'font.size': 12, 'axes.labelsize': 12, 'axes.titlesize': 14})`
4. Save as PDF for most journals: `plt.savefig('figure.pdf', bbox_inches='tight', dpi=300)`
```

---

## Visualization Best Practices for Scientific Publication

### Color Palette Selection

```python
# Different colormap types and when to use them
fig, axes = plt.subplots(2, 3, figsize=(14, 8))

# Sequential (for ordered data from low to high)
data_seq = np.linspace(0, 1, 100).reshape(10, 10)
cmaps_seq = ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'Blues']

for ax, cmap in zip(axes.flat, cmaps_seq):
    ax.imshow(data_seq, cmap=cmap, aspect='auto')
    ax.set_title(cmap)
    ax.axis('off')

plt.suptitle('Sequential Colormaps (for continuous data)', y=1.02)
plt.tight_layout()
plt.show()

# Diverging (for data with a meaningful midpoint, e.g., anomalies)
fig, axes = plt.subplots(1, 3, figsize=(12, 3))
data_div = np.linspace(-1, 1, 100).reshape(10, 10)
cmaps_div = ['RdBu_r', 'PiYG', 'coolwarm']

for ax, cmap in zip(axes, cmaps_div):
    ax.imshow(data_div, cmap=cmap, aspect='auto', vmin=-1, vmax=1)
    ax.set_title(cmap)
    ax.axis('off')

plt.suptitle('Diverging Colormaps (for data with neutral midpoint)')
plt.tight_layout()
plt.show()
```

### Figure Sizing and Resolution

```python
# Configuring for publication
plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'figure.figsize': (7, 5),
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'lines.linewidth': 1.5,
    'grid.alpha': 0.3,
})
```

### Spectral Signatures Visualization

A key application in remote sensing: plotting reflectance vs. wavelength for different land cover types:

```python
# Simulated spectral signatures
wavelengths = np.array([443, 490, 560, 665, 842, 1610, 2190])  # nm

# Different land cover types
vegetation = np.array([0.03, 0.05, 0.08, 0.05, 0.45, 0.25, 0.12])
water = np.array([0.08, 0.06, 0.04, 0.02, 0.01, 0.01, 0.005])
bare_soil = np.array([0.10, 0.12, 0.15, 0.18, 0.22, 0.28, 0.25])
urban = np.array([0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.20])

plt.figure(figsize=(10, 6))
covers = [('Vegetation', vegetation, '#2ECC71'),
          ('Water', water, '#3498DB'),
          ('Bare Soil', bare_soil, '#8B4513'),
          ('Urban', urban, '#7F8C8D')]

for name, sig, color in covers:
    plt.plot(wavelengths, sig, 'o-', color=color, label=name, linewidth=2, markersize=8)

plt.xlabel('Wavelength (nm)')
plt.ylabel('Reflectance')
plt.title('Spectral Signatures of Major Land Cover Types')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(400, 2300)
plt.ylim(0, 0.5)

# Add atmospheric window annotations
plt.axvspan(450, 900, alpha=0.05, color='blue', label='VNIR')
plt.axvspan(900, 2300, alpha=0.05, color='red', label='SWIR')
plt.legend()
plt.tight_layout()
plt.show()
```

```{admonition} warning
:class: warning
Avoid using rainbow/jet colormaps in scientific publications. They are perceptually non-uniform and can create misleading visual artifacts. Use perceptually uniform colormaps like 'viridis', 'plasma', 'inferno' (sequential) or 'RdBu', 'coolwarm' (diverging).
```

---

## Common Mistakes

1. **Using `jet` or `rainbow` colormaps**: These create artificial boundaries and hide data. Use 'viridis' (sequential) or 'RdBu' (diverging).

2. **Overplotting in scatter plots**: >10,000 points with large markers become unreadable. Use alpha blending, hexbin, or downsampling.

3. **Forgetting to transpose `imshow` input**: `imshow` displays rows as Y-axis. If your data is (columns, rows), transpose it: `imshow(data.T)`.

4. **Not handling NaN data**: Most plotting functions leave NaN regions blank (white). This is correct, but can confuse readers. Use `cmap.set_bad('lightgray')` to make NaN regions visible.

5. **Ignoring aspect ratio**: Geographic data should use equal aspect ratios. Use `ax.set_aspect('equal')` or `plt.axis('equal')`.

6. **Using too few points for smooth curves**: For sine waves, 100+ points per cycle; for general functions, 500-1000 points minimum.

7. **Colorbar without label**: Always add `plt.colorbar(label='units')` -- a colorbar without a label is meaningless.

---

## Performance Tips

- **Use `rasterized=True`** for plots with many markers or filled regions to keep file sizes manageable:
  ```python
  plt.scatter(x, y, rasterized=True)
  ```
- **Downsample before plotting**: For 1M points, plot every 10th point or aggregate into bins:
  ```python
  step = max(1, len(x) // 10000)
  plt.plot(x[::step], y[::step])
  ```
- **Use `scattergl` in Plotly** for WebGL-accelerated rendering of large datasets.
- **Pre-compute histogram counts** when re-plotting the same data with different styles.
- **Use `plt.tight_layout()` automatically** or specify `constrained_layout=True` in `plt.subplots` to avoid manual position adjustments.

---

## Review Questions

1. What is the purpose of `np.meshgrid`? When would you use `indexing='ij'` vs `indexing='xy'`?
2. How does the number of bins affect histogram interpretation? What is the Freedman-Diaconis rule?
3. When should you use hexbin instead of scatter? What problem does it solve?
4. Compare `contour` and `contourf`. When would you use each?
5. Why are rainbow/jet colormaps discouraged? What are the alternatives?
6. How do you create an inset plot within a larger figure?
7. What is the advantage of Plotly over Matplotlib? When is Matplotlib still preferred?
8. How would you visualize a 4D dataset (x, y, z, value) using 2D plots?

---

## Summary

In this module, you learned:

- **Line charts** for time series and mathematical functions, with smoothing and multiple series
- **Histograms** with NumPy's bin computation and Matplotlib's rendering, including 2D histograms
- **Scatter plots** with color and size encoding, hexbin for dense data
- **Heatmaps** for correlation matrices, spatial fields, and matrix structure visualization
- **3D surface and wireframe plots** using meshgrid coordinates
- **Contour plots** for topographic maps and atmospheric pressure fields
- **Plotly integration** for interactive, web-based visualizations
- **Figure composition** with subplots, shared axes, and insets
- **Best practices** for color selection, sizing, and scientific publication output
- **Spectral signatures** as a domain-specific visualization example

---

## Practice Exercises

**Exercise 1:** Generate a figure with 4 subplots showing sine, cosine, tangent, and their sum on a single row. Use different colors and line styles, and add a shared legend.

**Exercise 2:** Create a histogram comparison of three different distributions (normal, exponential, chi-squared) with overlaid theoretical PDFs. Use the Freedman-Diaconis rule for bin selection.

**Exercise 3:** Using `np.meshgrid`, create a 3D surface plot of the function $f(x, y) = \cos(x^2 + y^2) \cdot \exp(-0.1(x^2 + y^2))$ with a contour plot underneath.

**Exercise 4:** Generate a synthetic elevation map with two peaks and one valley. Create a filled contour plot with labeled contour lines (every 50m) and a colorbar.

**Exercise 5:** Create an interactive Plotly scatter plot matrix (SPLOM) for a 5-dimensional synthetic dataset with 500 samples. Color points by a categorical variable.

**Exercise 6:** Design a publication-quality figure showing the spectral signatures of 5 land cover types (vegetation, water, soil, urban, snow) with proper axis labels, legend, and color scheme. Save as both PNG and PDF.

**Exercise 7:** Create a 2x3 grid of subplots showing the same mathematical function under different transformations (original, log, squared, absolute, derivative, integral approximation).
