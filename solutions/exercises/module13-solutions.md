# Module 13: Visualization with NumPy and Matplotlib — Solutions

## Exercise 1: sin and cos Plot
```python
x = np.linspace(0, 2*np.pi, 100)
y1, y2 = np.sin(x), np.cos(x)
print(f"x range: [{x.min():.2f}, {x.max():.2f}]")
print(f"sin range: [{y1.min():.1f}, {y1.max():.1f}]")
print(f"cos range: [{y2.min():.1f}, {y2.max():.1f}]")
```

## Exercise 2: Histogram of Normal Distribution
```python
np.random.seed(42)
data = np.random.normal(0, 1, 10000)
counts, edges = np.histogram(data, bins=30)
print(f"Bin edges: [{edges[0]:.1f}, {edges[1]:.1f}, ..., {edges[-2]:.1f}, {edges[-1]:.1f}]")
print(f"Counts: {counts[:6]} ...")
print(f"Total count: {counts.sum()}")
```

## Exercise 3: Cumulative Distribution Function
```python
sorted_data = np.sort(data)
y = np.linspace(0, 1, len(data))
# At x ≈ -1.96: y ≈ 0.025
print(f"At x=-1.96, y ≈ {y[np.searchsorted(sorted_data, -1.96)]:.3f}")
print(f"At x=0, y ≈ {y[np.searchsorted(sorted_data, 0)]:.3f}")
print(f"At x=1.96, y ≈ {y[np.searchsorted(sorted_data, 1.96)]:.3f}")
```

## Exercise 4: Heatmap from 2D Histogram
```python
np.random.seed(42)
x, y = np.random.randn(5000), np.random.randn(5000)
H, xedges, yedges = np.histogram2d(x, y, bins=20)
print(f"Histogram shape: {H.shape}")
print(f"Max count: {H.max()}, Min count: {H.min()}")
```

## Exercise 5: Scatter Plot Data Preparation
```python
np.random.seed(42)
x = np.random.rand(100); y = 2*x + np.random.normal(0, 0.1, 100)
print(f"Correlation: {np.corrcoef(x, y)[0, 1]:.3f}")
```

## Exercise 6: Contour Plot Data
```python
x = np.linspace(-3, 3, 100); y = np.linspace(-3, 3, 100)
X, Y = np.meshgrid(x, y); Z = np.sin(X) * np.cos(Y)
print(f"Z range: [{Z.min():.1f}, {Z.max():.1f}]")
```

## Exercise 7: 3D Surface Plot Data
```python
Z_gauss = np.exp(-(X**2 + Y**2))
print(f"Z at center (0,0): {Z_gauss[50, 50]:.1f}")
print(f"Z at edges: {Z_gauss[0, 0]:.4f}")
```

## Exercise 8: Bar Chart Data from NumPy
```python
np.random.seed(42)
cats = np.array(['A', 'B', 'C', 'D', 'E'])
vals = np.random.randint(10, 100, 5)
idx = np.argsort(vals)
print("Sorted categories:", cats[idx])
print("Sorted values:", vals[idx])
```

## Exercise 9: Color Mapping
```python
np.random.seed(42)
data = np.random.rand(10, 10)
normalized = (data - data.min()) / (data.max() - data.min())
grayscale = (normalized * 255).astype(np.uint8)
print(f"grayscale range: [{grayscale.min()}, {grayscale.max()}]")
print(f"grayscale dtype: {grayscale.dtype}")
```

## Exercise 10: Challenge — Animated Plot Data
```python
np.random.seed(42)
t = np.linspace(0, 4*np.pi, 100)
phases = np.random.rand(100) * 2*np.pi
wave_matrix = np.sin(t[np.newaxis, :] + phases[:, np.newaxis])
print(f"Wave matrix shape: {wave_matrix.shape}")
print(f"Mean of all waves at t=0: {wave_matrix[:, 0].mean():.2f}")
```
