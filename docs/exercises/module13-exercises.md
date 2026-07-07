# Module 13: Visualization with NumPy and Matplotlib — Exercises

## Exercise 1: sin and cos Plot
Create `x = np.linspace(0, 2*np.pi, 100)` and compute `y1 = np.sin(x)`, `y2 = np.cos(x)`. Describe how you would plot both on the same axes.

```{admonition} Tip
:class: tip
Use `plt.plot(x, y1)` and `plt.plot(x, y2)` on the same figure. Add `plt.legend()`.
```

**Expected output:**
```
x range: [0.0, 6.28]
sin range: [-1.0, 1.0]
cos range: [-1.0, 1.0]
```

## Exercise 2: Histogram of Normal Distribution
Generate 10,000 samples from `np.random.normal(0, 1, 10000)`. Compute a histogram with 30 bins using `np.histogram`. Print the bin counts.

```{admonition} Tip
:class: tip
`counts, bin_edges = np.histogram(data, bins=30)`.
```

**Expected output (approximate):**
```
Bin edges: [-3.5, -3.2, -2.9, ..., 2.9, 3.2, 3.5]
Counts: [5, 12, 28, 85, 210, 450, 780, 1150, 1400, 1500, 1400, ...]
Total count: 10000
```

## Exercise 3: Cumulative Distribution Function
From the same samples, compute and plot (conceptually) the empirical CDF using `np.sort`.

```{admonition} Tip
:class: tip
`sorted_data = np.sort(data)`; `y = np.linspace(0, 1, len(data))`; then `plt.plot(sorted_data, y)`.
```

**Expected output:**
```
At x=-1.96, y ≈ 0.025
At x=0, y ≈ 0.5
At x=1.96, y ≈ 0.975
```

## Exercise 4: Heatmap from 2D Histogram
Generate 5000 random (x, y) points: `x = np.random.randn(5000)`, `y = np.random.randn(5000)`. Compute a 2D histogram with `np.histogram2d`.

```{admonition} Tip
:class: tip
`H, xedges, yedges = np.histogram2d(x, y, bins=20)`. Then `plt.imshow(H.T, origin='lower')`.
```

**Expected output:**
```
Histogram shape: (20, 20)
Max count in a bin: 185
Min count in a bin: 0
```

## Exercise 5: Scatter Plot Data Preparation
Create `x = np.random.rand(100)` and `y = 2*x + np.random.normal(0, 0.1, 100)`. Compute the correlation coefficient.

```{admonition} Tip
:class: tip
`np.corrcoef(x, y)[0, 1]` gives the correlation.
```

**Expected output:**
```
Correlation: 0.985
```

## Exercise 6: Contour Plot Data
Create a grid using `x = np.linspace(-3, 3, 100)`, `y = np.linspace(-3, 3, 100)`, and `X, Y = np.meshgrid(x, y)`. Compute `Z = np.sin(X) * np.cos(Y)`.

```{admonition} Tip
:class: tip
`plt.contour(X, Y, Z, levels=20)` creates a contour plot.
```

**Expected output:**
```
X shape: (100, 100)
Y shape: (100, 100)
Z shape: (100, 100)
Z range: [-1.0, 1.0]
```

## Exercise 7: 3D Surface Plot Data
Using the same X, Y grid, compute `Z = np.exp(-(X**2 + Y**2))` (Gaussian function). Describe how to visualize it as a 3D surface.

```{admonition} Tip
:class: tip
Use `ax = plt.axes(projection='3d')` then `ax.plot_surface(X, Y, Z, cmap='viridis')`.
```

**Expected output:**
```
Z at center (0,0): 1.0
Z at edges: 0.0001
```

## Exercise 8: Bar Chart Data from NumPy
Given categories `['A', 'B', 'C', 'D', 'E']` and values `values = np.random.randint(10, 100, 5)`, sort the values and corresponding categories.

```{admonition} Tip
:class: tip
Use `idx = np.argsort(values)` to get sorted indices. Apply to both arrays.
```

**Expected output:**
```
Sorted categories: ['B', 'D', 'A', 'E', 'C']
Sorted values:     [23, 45, 67, 78, 92]
```

## Exercise 9: Color Mapping
Create `data = np.random.rand(10, 10)`. Normalize it to [0, 1] and map it to a grayscale integer in [0, 255].

```{admonition} Tip
:class: tip
`normalized = (data - data.min()) / (data.max() - data.min()); grayscale = (normalized * 255).astype(np.uint8)`.
```

**Expected output:**
```
data shape: (10, 10)
grayscale shape: (10, 10)
grayscale dtype: uint8
grayscale range: [0, 255]
```

## Exercise 10: Challenge — Animated Plot Data
Create a time series of 100 sine waves, each shifted by a random phase: `t = np.linspace(0, 4*np.pi, 100)`; `phases = np.random.rand(100) * 2*np.pi`; compute `wave_matrix = np.sin(t[np.newaxis, :] + phases[:, np.newaxis])`. Describe how you would animate this.

```{admonition} Tip
:class: tip
Shape is `(100, 100)` — each row is a wave. For animation, iterate over rows with `plt.clf()` or use `matplotlib.animation.FuncAnimation`.
```

**Expected output:**
```
Wave matrix shape: (100, 100)
First wave (phase 0): sin(t)
Mean of all waves at t=0: 0.0
```
