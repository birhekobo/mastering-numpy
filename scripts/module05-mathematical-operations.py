"""
Module 5: Mathematical Operations
Math ops: arithmetic, broadcasting, ufuncs, aggregations, comparisons
"""
import numpy as np

print("="*60)
print("MODULE 5: MATHEMATICAL OPERATIONS")
print("="*60)

# 1. Basic arithmetic
print("\n--- Basic Arithmetic ---")
a = np.array([10, 20, 30, 40])
b = np.array([1, 2, 3, 4])
print("a + b:", a + b)
print("a - b:", a - b)
print("a * b:", a * b)
print("a / b:", a / b)
print("a // b:", a // b)
print("a ** 2:", a ** 2)
print("a % 3:", a % 3)
print("np.abs([-1,-2,3,-4]):", np.abs([-1, -2, 3, -4]))

# 2. Universal functions
print("\n--- Universal Functions ---")
angles = np.array([0, np.pi/6, np.pi/4, np.pi/3, np.pi/2])
print("sin:", np.sin(angles).round(3))
print("cos:", np.cos(angles).round(3))
print("tan:", np.tan(angles[:3]).round(3))

x = np.array([1, 2, 4, 10])
print("exp:", np.exp(x).round(3))
print("log:", np.log(x).round(3))
print("log10:", np.log10(x).round(3))
print("sqrt:", np.sqrt([4, 16, 25, 100]))
print("cbrt:", np.cbrt([8, 27, 64, 125]))

# Rounding
arr = np.array([1.23456, 2.78901, -3.45678, 4.99999])
print("round:", np.round(arr, 2))
print("floor:", np.floor(arr))
print("ceil:", np.ceil(arr))

# 3. Broadcasting
print("\n--- Broadcasting ---")
a = np.array([1, 2, 3])
b = np.array([[10, 20, 30], [40, 50, 60]])
print("a + b:\n", a + b)

col = np.array([[1], [2], [3]])
row = np.array([10, 20, 30, 40])
print("col + row:\n", col + row)

# Z-score broadcasting
data = np.random.randn(100, 5)
mean = data.mean(axis=0)
std = data.std(axis=0)
z_scores = (data - mean) / std
print("Z-scores shape:", z_scores.shape)
print("Z-scores mean (should be ~0):", z_scores.mean(axis=0).round(4))

# 4. Aggregations
print("\n--- Aggregations ---")
arr = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
print("sum:", arr.sum())
print("mean:", arr.mean())
print("min:", arr.min(), "max:", arr.max())
print("std:", arr.std())
print("var:", arr.var())
print("Column sums:", arr.sum(axis=0))
print("Row sums:", arr.sum(axis=1))
print("Mean with keepdims:\n", arr.mean(axis=1, keepdims=True))

# 5. Cumulative functions
print("\n--- Cumulative Functions ---")
arr = np.array([1, 2, 3, 4, 5])
print("cumsum:", np.cumsum(arr))
print("cumprod:", np.cumprod([2, 3, 4]))
print("diff:", np.diff([1, 4, 9, 16, 25]))
print("diff n=2:", np.diff([1, 4, 9, 16, 25], n=2))

# 6. Comparisons
print("\n--- Comparisons ---")
a = np.array([1, 5, 3, 8, 2])
b = np.array([2, 4, 3, 7, 5])
print("a > b:", a > b)
print("a == b:", a == b)
print("np.array_equal(a, b):", np.array_equal(a, b))
print("np.allclose([1.0,2.0], [1.0000001,1.9999999]):", np.allclose([1.0,2.0], [1.0000001,1.9999999]))

# 7. Complex numbers
print("\n--- Complex Numbers ---")
z = np.array([1+2j, 3+4j, 5+6j])
print("z:", z)
print("real:", np.real(z))
print("imag:", np.imag(z))
print("conj:", np.conj(z))
print("abs:", np.abs(z))
print("angle:", np.angle(z))

# 8. Scientific: NDVI computation
print("\n--- NDVI Computation ---")
rng = np.random.default_rng(42)
nir = rng.uniform(0.1, 0.8, (1000, 1000))
red = rng.uniform(0.05, 0.5, (1000, 1000))
ndvi = (nir - red) / (nir + red + 1e-10)

dense_veg = (ndvi > 0.5).sum() / ndvi.size * 100
sparse_veg = ((ndvi > 0.2) & (ndvi <= 0.5)).sum() / ndvi.size * 100
non_veg = (ndvi <= 0.2).sum() / ndvi.size * 100
print(f"Dense veg: {dense_veg:.1f}%, Sparse veg: {sparse_veg:.1f}%, Non-veg: {non_veg:.1f}%")

# 9. Land Surface Temperature example
print("\n--- Land Surface Temperature ---")
lst_data = rng.normal(loc=300, scale=10, size=(120, 100, 100))
lst_celsius = lst_data - 273.15
print(f"Mean temp: {lst_celsius.mean():.2f} C")
print(f"Max anomaly: {lst_celsius.max():.2f} C")

threshold = np.percentile(lst_celsius, 95)
heatwave_days = np.sum(lst_celsius > threshold, axis=0)
print(f"Mean heatwave days per pixel: {heatwave_days.mean():.1f}")

print("\nModule 5 complete!")
