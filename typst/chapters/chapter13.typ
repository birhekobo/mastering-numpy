#import "../macros.typ": code-block

== Matplotlib Integration
NumPy arrays are the native data format for Matplotlib:
```python
import matplotlib.pyplot as plt
x = np.linspace(0, 2*np.pi, 100)
plt.plot(x, np.sin(x))
plt.plot(x, np.cos(x))
```

== Histograms
```python
data = np.random.normal(0, 1, 10000)
counts, edges = np.histogram(data, bins=30)
plt.hist(data, bins=30)
```

== 2D Plotting
```python
x = np.linspace(-3, 3, 100)
y = np.linspace(-3, 3, 100)
X, Y = np.meshgrid(x, y)
Z = np.sin(X) * np.cos(Y)
plt.contourf(X, Y, Z, levels=20)
plt.colorbar()
```

== Image Display
```python
plt.imshow(image_array, cmap='gray')
plt.colorbar()
```

== Empirical CDF
```python
sorted_data = np.sort(data)
y = np.linspace(0, 1, len(data))
plt.plot(sorted_data, y)
```

== Scatter Plots
```python
x = np.random.rand(100)
y = 2*x + np.random.normal(0, 0.1, 100)
plt.scatter(x, y, alpha=0.5)
```

== Color Mapping
```python
normalized = (data - data.min()) / (data.max() - data.min())
grayscale = (normalized * 255).astype(np.uint8)
```

== 3D Surface
```python
ax = plt.axes(projection='3d')
ax.plot_surface(X, Y, Z, cmap='viridis')
```
