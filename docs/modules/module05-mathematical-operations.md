---
title: "Module 5: Mathematical Operations"
---

# Module 5: Mathematical Operations

## Learning Objectives

- [ ] Perform element-wise arithmetic operations on arrays (+, -, *, /, **, %)
- [ ] Understand and apply Universal Functions (ufuncs) for trigonometric, exponential, and logarithmic operations
- [ ] Master NumPy's broadcasting rules for operations between arrays of different shapes
- [ ] Compute aggregations: sum, mean, min, max, prod, std, var
- [ ] Use cumulative functions: cumsum, cumprod
- [ ] Apply comparison operators and logical operations between arrays
- [ ] Work with complex numbers and their mathematical operations
- [ ] Perform scientific calculations on realistic environmental datasets

---

## Basic Arithmetic Operations

NumPy supports all standard arithmetic operators, applied **element-wise**:

```python
import numpy as np

a = np.array([10, 20, 30, 40])
b = np.array([1, 2, 3, 4])

# Addition
print(a + b)       # [11 22 33 44]
print(np.add(a, b))  # Equivalent ufunc

# Subtraction
print(a - b)       # [9 18 27 36]

# Multiplication
print(a * b)       # [10 40 90 160]

# Division
print(a / b)       # [10. 10. 10. 10.]

# Floor division
print(a // b)      # [10 10 10 10]

# Exponentiation
print(a ** 2)      # [100 400 900 1600]
print(np.power(a, 2))

# Modulus (remainder)
print(a % 3)       # [1 2 0 1]

# Negation
print(-a)          # [-10 -20 -30 -40]

# Absolute value
print(np.abs([-1, -2, 3, -4]))  # [1 2 3 4]
```

### Scalar-Array Operations

Scalars are **broadcast** across the entire array:

```python
arr = np.array([1, 2, 3, 4, 5])

print(arr + 10)    # [11 12 13 14 15]
print(arr * 2)     # [2 4 6 8 10]
print(arr ** 3)    # [1 8 27 64 125]
print(1 / arr)     # [1. 0.5 0.333 0.25 0.2]
```

### In-Place Operations

```python
arr = np.array([1, 2, 3, 4, 5])

arr += 10          # In-place: arr = arr + 10
arr *= 2           # In-place: arr = arr * 2
# arr now [22 24 26 28 30]
```

```{admonition} warning
:class: warning
In-place operations (`+=`, `*=`, etc.) modify the array **in place** when possible, without allocating new memory. However, if the dtype must change (e.g., `arr += 0.5` on an integer array), NumPy will upcast to float and you lose the in-place benefit.
```

---

## Universal Functions (ufuncs)

Universal functions (ufuncs) are **vectorized** functions that operate element-wise on arrays. They are implemented in C and are the primary mechanism for fast numerical operations in NumPy.

### What Makes ufuncs Special?

- **Element-wise execution** at C speed
- **Broadcasting** support for different-shaped inputs
- **Type casting** to appropriate output dtypes
- **Reduction operations** (accumulate, reduce, outer)
- **Optional `out` parameter** for in-place results

### Trigonometric Functions

```python
angles = np.array([0, np.pi/6, np.pi/4, np.pi/3, np.pi/2])

print(np.sin(angles))
# [0.    0.5   0.707 0.866 1.   ]

print(np.cos(angles))
# [1.    0.866 0.707 0.5   0.   ]

print(np.tan(angles[:3]))
# [0.    0.577 1.   ]

# Inverse trig
print(np.arcsin(0.5))     # 0.5236 (≈ π/6)
print(np.arccos(0.5))     # 1.0472 (≈ π/3)
print(np.arctan(1.0))     # 0.7854 (≈ π/4)

# Radians ↔ Degrees
deg = np.degrees(np.pi/3)    # 60.0
rad = np.radians(60)         # 1.0472 (π/3)

# Hyperbolic functions
print(np.sinh(0.5))
print(np.cosh(0.5))
print(np.tanh(0.5))
```

### Exponential and Logarithmic Functions

```python
x = np.array([1, 2, 4, 10])

# Exponential
print(np.exp(x))      # e^x: [2.718, 7.389, 54.598, 22026.466]
print(np.exp2(x))     # 2^x: [2, 4, 16, 1024]

# Natural log
print(np.log(x))      # ln(x): [0, 0.693, 1.386, 2.303]

# Log base 10
print(np.log10(x))    # [0, 0.301, 0.602, 1]

# Log base 2
print(np.log2(x))     # [0, 1, 2, 3.322]

# log1p — accurate log(1 + x) for small x
small = np.array([1e-10, 1e-15, 1e-20])
print(np.log1p(small))   # More accurate than np.log(1 + small)
```

### Power and Root Functions

```python
# Square / cube / arbitrary roots
print(np.sqrt([4, 16, 25, 100]))    # [2, 4, 5, 10]
print(np.cbrt([8, 27, 64, 125]))    # [2, 3, 4, 5]

# Hypot — Euclidean norm (sqrt(x² + y²))
print(np.hypot(3, 4))    # 5.0

# Power
print(np.power([2, 3, 4], [3, 2, 1]))  # [8, 9, 4]
```

### Rounding Functions

```python
arr = np.array([1.23456, 2.78901, -3.45678, 4.99999])

# Round to nearest integer
print(np.round(arr))           # [1. 3. -3. 5.]
print(np.rint(arr))            # Same

# Round to given decimals
print(np.round(arr, 2))        # [1.23 2.79 -3.46 5.]

# Floor (round down)
print(np.floor(arr))           # [1. 2. -4. 4.]

# Ceil (round up)
print(np.ceil(arr))            # [2. 3. -3. 5.]

# Truncate toward zero
print(np.trunc([-1.7, -0.5, 0.5, 1.7]))  # [-1. 0. 0. 1.]
```

### Special Functions

```{tab} SciPy Special
```python
# These live in scipy.special for more advanced needs
from scipy import special
print(special.erf([0, 0.5, 1.0]))    # Error function
print(special.gamma([1, 2, 3, 4]))   # Gamma function
print(special.beta(1, 2))            # Beta function
```
```

```{tab} NumPy Only
```python
# NumPy has some basic special functions
print(np.i0([0, 1, 2]))    # Modified Bessel function of first kind, order 0

# Polynomial evaluation
coeffs = [3, 2, 1]          # 3x² + 2x + 1
x = np.array([0, 1, 2])
print(np.polyval(coeffs, x))  # [1, 6, 17]
```
```

```{admonition} note
:class: note
NumPy includes ~60+ universal functions covering arithmetic, trig, hyperbolic, exponential, logarithmic, logical, comparison, and bitwise operations. For more specialized mathematical functions (Bessel, elliptic, gamma, erf, etc.), use `scipy.special`.
```

### Using the `out` Parameter

The `out` parameter allows writing results directly into an existing array, avoiding memory allocation:

```python
a = np.array([1.0, 2.0, 3.0, 4.0])
result = np.empty_like(a)

# Compute sin and store in result (no new allocation)
np.sin(a, out=result)
print(result)  # [0.842 0.909 0.141 -0.757]

# Reuse same output array for multiple operations
np.cos(a, out=result)
print(result)  # [0.540 -0.416 -0.990 -0.653]
```

```{admonition} tip
:class: tip
Use the `out` parameter when performing repeated operations on large arrays. It avoids allocating and garbage-collecting intermediate arrays, reducing memory pressure and improving cache utilization.
```

---

## Broadcasting

Broadcasting is NumPy's mechanism for performing operations between arrays of **different shapes**. Instead of reshaping or repeating arrays explicitly, NumPy **automatically** aligns dimensions following strict rules.

### Broadcasting Rules

```{admonition} note
:class: note
**The Three Rules of Broadcasting:**

1. If arrays have different numbers of dimensions, **prepend 1s** to the shape of the smaller array
2. Arrays are **compatible** along a dimension if they have the same size, **or** one of them has size **1**
3. After alignment, each dimension's output size is the **maximum** of the input sizes along that dimension
```

### Rule 1: Adding Dimensions

```python
# Shape (3,)          → viewed as (1, 3) when compared to (2, 3)
a = np.array([1, 2, 3])          # shape: (3,)
b = np.array([[10, 20, 30],
               [40, 50, 60]])    # shape: (2, 3)

result = a + b
print(result.shape)               # (2, 3)
print(result)
# [[11 22 33]
#  [41 52 63]]
```

### Rule 2: Size-1 Dimensions Broadcast

```python
# Column vector (3,1) + row vector (1,4) → (3,4)
col = np.array([[1], [2], [3]])    # shape: (3, 1)
row = np.array([10, 20, 30, 40])   # shape: (4,) → (1, 4)

result = col + row
print(result.shape)                 # (3, 4)
print(result)
# [[11 21 31 41]
#  [12 22 32 42]
#  [13 23 33 43]]
```

### Visualizing Broadcasting

```python
# Scalar + 2D array
# scalar (1,) vs array (3, 4)

# Scalar is broadcast across all elements:
# [42]  →  [[42, 42, 42, 42],
#           [42, 42, 42, 42],
#           [42, 42, 42, 42]]

np.ones((3, 4)) * 42
```

```
Example: Column (3,1) + Row (1,4)
         ┌───┐  ┌───┬───┬───┬───┐
         │ 1 │  │10 │20 │30 │40 │
         ├───┤  └───┴───┴───┴───┘
         │ 2 │
         ├───┤     ↓ Broadcast ↓
         │ 3 │
         └───┘
         ┌───┬───┬───┬───┐
         │11 │21 │31 │41 │    # 1+10 1+20 1+30 1+40
         ├───┼───┼───┼───┤
         │12 │22 │32 │42 │    # 2+10 2+20 2+30 2+40
         ├───┼───┼───┼───┤
         │13 │23 │33 │43 │    # 3+10 3+20 3+30 3+40
         └───┴───┴───┴───┘
```

### Broadcasting Failure

```python
a = np.ones((3, 4))
b = np.ones((4, 3))

# Attempt: (3, 4) vs (4, 3)
# Dimension 0: 3 vs 4 → NOT compatible (neither is 1)
# Dimension 1: 4 vs 4 → compatible

try:
    result = a + b
except ValueError as e:
    print(e)  # "operands could not be broadcast together with shapes (3,4) (4,3)"
```

### Practical Broadcasting Examples

```python
# Standardize data (z-score)
data = np.random.randn(100, 5)      # 100 samples, 5 features
mean = data.mean(axis=0)             # shape (5,)
std = data.std(axis=0)              # shape (5,)

# Broadcasting: (100, 5) - (5,) → (100, 5) / (5,) → (100, 5)
z_scores = (data - mean) / std

# Add bias term to each row
bias = np.array([1, 2, 3, 4, 5])   # shape (5,)
data_with_bias = data + bias         # (100, 5) + (5,) → (100, 5)

# Euclidean distance matrix (pairwise)
X = np.array([[1, 2], [3, 4], [5, 6]])  # shape (3, 2)
diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]  # (3, 1, 2) - (1, 3, 2) → (3, 3, 2)
dist = np.sqrt((diff ** 2).sum(axis=-1))           # (3, 3)
```

```{admonition} tip
:class: tip
`np.newaxis` (or `None`) is your best friend for explicit broadcasting. `arr[:, np.newaxis]` adds a dimension, converting a 1D array of shape `(N,)` into a column vector of shape `(N, 1)` for broadcasting.
```

---

## Aggregation Functions

Aggregation functions collapse one or more axes into scalar values.

### Global Aggregations (Entire Array)

```python
arr = np.array([[1, 2, 3, 4],
                 [5, 6, 7, 8],
                 [9, 10, 11, 12]])

arr.sum()         # 78 — total sum
arr.mean()        # 6.5 — arithmetic mean
arr.min()         # 1 — minimum value
arr.max()         # 12 — maximum value
arr.prod()        # 479001600 — product of all elements
arr.std()         # 3.452... — standard deviation
arr.var()         # 11.916... — variance
arr.ptp()         # 11 — peak-to-peak (max - min)
```

### Axis-Wise Aggregations

The `axis` parameter controls which dimension(s) to collapse:

```python
arr = np.array([[1, 2, 3, 4],
                 [5, 6, 7, 8],
                 [9, 10, 11, 12]])

# Sum along each column (collapse rows) → shape (4,)
print(arr.sum(axis=0))   # [15 18 21 24] — column sums

# Sum along each row (collapse columns) → shape (3,)
print(arr.sum(axis=1))   # [10 26 42] — row sums

# Keep dimensions (useful for broadcasting)
print(arr.sum(axis=1, keepdims=True))
# [[10]
#  [26]
#  [42]]

# Mean along specific axis
print(arr.mean(axis=0))  # Column means: [5. 6. 7. 8.]

# Min/max with axis
print(arr.min(axis=1))   # Row mins: [1 5 9]
print(arr.argmin(axis=1))  # Indices: [0 0 0]
```

### Multiple Axes (2D+)

```python
arr_3d = np.arange(24).reshape(2, 3, 4)

# Sum over last two axes (collapse rows & columns per depth)
print(arr_3d.sum(axis=(1, 2)))
# [sum of matrix 0, sum of matrix 1]
```

### Comparison of Aggregation Functions

| Function | Description | NaN-Safe Variant |
|---|---|---|
| `np.sum()` | Sum of elements | `np.nansum()` |
| `np.mean()` | Arithmetic mean | `np.nanmean()` |
| `np.std()` | Standard deviation | `np.nanstd()` |
| `np.var()` | Variance | `np.nanvar()` |
| `np.min()` / `np.max()` | Min / Max | `np.nanmin()` / `np.nanmax()` |
| `np.argmin()` / `np.argmax()` | Index of min / max | — |
| `np.ptp()` | Range (max - min) | — |
| `np.prod()` | Product of elements | `np.nanprod()` |
| `np.median()` | Median value | `np.nanmedian()` |
| `np.percentile()` | Percentile | `np.nanpercentile()` |

```{admonition} warning
:class: warning
NaN-aware functions (`np.nansum()`, `np.nanmean()`, etc.) are convenient but slower than their regular counterparts because they must check for NaN on every element. Only use them when you know NaN values are present. For production code, clean NaN values explicitly before aggregation.
```

---

## Cumulative Functions

### `np.cumsum()` — Cumulative Sum

```python
arr = np.array([1, 2, 3, 4, 5])

cumsum = np.cumsum(arr)
print(cumsum)  # [1, 3, 6, 10, 15]
# Explanation: [1, 1+2, 1+2+3, 1+2+3+4, 1+2+3+4+5]

# 2D cumulative sum along axis
matrix = np.array([[1, 2, 3],
                    [4, 5, 6]])
print(np.cumsum(matrix, axis=0))  # Along rows
# [[1 2 3]
#  [5 7 9]]
print(np.cumsum(matrix, axis=1))  # Along columns
# [[1 3 6]
#  [4 9 15]]
```

### `np.cumprod()` — Cumulative Product

```python
arr = np.array([2, 3, 4])

cumprod = np.cumprod(arr)
print(cumprod)  # [2, 6, 24]
# Explanation: [2, 2×3, 2×3×4]
```

### `np.diff()` — Discrete Differences

```python
arr = np.array([1, 4, 9, 16, 25])

# First-order differences: arr[i+1] - arr[i]
print(np.diff(arr))  # [3, 5, 7, 9]

# Second-order differences (n=2)
print(np.diff(arr, n=2))  # [2, 2, 2]

# 2D differences
matrix = np.array([[1, 2, 4, 7],
                    [2, 4, 7, 11]])
print(np.diff(matrix, axis=1))  # [[1, 2, 3], [2, 3, 4]]
```

```{admonition} tip
:class: tip
Cumulative functions are **essential for time series analysis** (cumulative returns, cumulative rainfall, cumulative case counts), **signal processing** (integrals, moving sums), and **financial calculations** (compound interest, amortization schedules).
```

---

## Comparison and Logical Operations

### Comparison Operators

Comparison operators return **boolean arrays** of the same shape:

```python
a = np.array([1, 5, 3, 8, 2])
b = np.array([2, 4, 3, 7, 5])

print(a > b)    # [False  True False  True False]
print(a >= b)   # [False  True  True  True False]
print(a < b)    # [ True False False False  True]
print(a <= b)   # [ True False  True False  True]
print(a == b)   # [False False  True False False]
print(a != b)   # [ True  True False  True  True]
```

### Array Equality

```python
# Element-wise equality returns array
print(a == b)    # [False False  True False False]

# Global equality — are two arrays identical?
print(np.array_equal(a, b))  # False
print(np.all(a == b))        # False (same but slower)

# Allclose — equality within tolerance (for floats)
x = np.array([1.0, 2.0, 3.0])
y = np.array([1.0000001, 1.9999999, 3.0000002])
print(np.allclose(x, y))     # True
print(np.isclose(x, y))      # [True True True] — element-wise
```

### Logical Operations

```python
a = np.array([True, True, False, False])
b = np.array([True, False, True, False])

# Element-wise logical operations
print(a & b)    # [True, False, False, False] — AND
print(a | b)    # [True, True, True, False]   — OR
print(~a)       # [False, False, True, True]  — NOT
print(a ^ b)    # [False, True, True, False]  — XOR

# Logical function equivalents
print(np.logical_and(a, b))
print(np.logical_or(a, b))
print(np.logical_not(a))
print(np.logical_xor(a, b))

# Check if any/all are True
print(np.any(a))    # True
print(np.all(a))    # False
```

### Combining Conditions

```python
arr = np.array([1, 5, 3, 8, 10, 2, 7])

# Values between 3 and 8 (inclusive)
mask = (arr >= 3) & (arr <= 8)
print(arr[mask])  # [5 3 8 7]

# Values less than 3 OR greater than 8
mask = (arr < 3) | (arr > 8)
print(arr[mask])  # [1 10 2]

# Using np.isin for set membership
print(np.isin(arr, [2, 5, 8]))  # [False True False True False True False]
```

---

## Complex Number Operations

NumPy has first-class support for complex numbers.

### Creating Complex Arrays

```python
# From complex literals
z = np.array([1+2j, 3+4j, 5+6j])

# From real and imaginary parts
real = np.array([1, 3, 5])
imag = np.array([2, 4, 6])
z = real + 1j * imag

# Using complex128 explicitly
z = np.array([1+2j, 3+4j], dtype=np.complex128)
```

### Complex Arithmetic

```python
z1 = np.array([1+2j, 3+4j])
z2 = np.array([5+6j, 7+8j])

# Basic arithmetic works element-wise
print(z1 + z2)   # [6+8j, 10+12j]
print(z1 * z2)   # [-7+16j, -11+56j]
print(z1 / z2)   # [0.256+0.033j, 0.274+0.023j]

# Complex-specific operations
print(np.real(z1))       # [1., 3.] — real parts
print(np.imag(z1))       # [2., 4.] — imaginary parts
print(np.conj(z1))       # [1-2j, 3-4j] — conjugate
print(np.abs(z1))        # [2.236, 5.] — magnitude
print(np.angle(z1))      # [1.107, 0.927] — phase angle in radians
```

### Applications: DFT and Signal Processing

```python
# Generate a signal with two frequencies
t = np.linspace(0, 1, 1000)
signal = np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)

# Compute DFT
spectrum = np.fft.fft(signal)
freqs = np.fft.fftfreq(len(t), d=t[1] - t[0])

# Magnitude and phase
magnitude = np.abs(spectrum)
phase = np.angle(spectrum)

# Only positive frequencies
pos_mask = freqs >= 0
print(f"Dominant frequencies: {freqs[pos_mask][np.argsort(magnitude[pos_mask])[-2:]]}")
```

```{admonition} note
:class: note
Complex numbers are fundamental in **signal processing** (Fourier transforms, filter design), **quantum mechanics** (wave functions, operators), **electrical engineering** (impedance, phasors), and **control theory** (transfer functions).
```

---

## Scientific Calculation Examples with Environmental Datasets

### Example 1: Land Surface Temperature Analysis

```python
import numpy as np

# Simulated monthly LST data (Kelvin) for 10 years, 3 regions
np.random.seed(42)
lst_data = np.random.normal(loc=300, scale=10, size=(120, 100, 100))

# Convert to Celsius (K - 273.15)
lst_celsius = lst_data - 273.15

# Annual mean temperature
annual_mean = lst_celsius.reshape(10, 12, 100, 100).mean(axis=1)

# Temperature anomaly (relative to 10-year mean)
climatology = lst_celsius.reshape(10, 12, 100, 100).mean(axis=0)  # 12-month mean over years
year_3 = lst_celsius.reshape(10, 12, 100, 100)[3, :, :]
anomaly = year_3 - climatology

print(f"Mean temperature: {lst_celsius.mean():.2f}°C")
print(f"Max anomaly: {anomaly.max():.2f}°C at year 4")

# Heatwave detection: days above 95th percentile
threshold = np.percentile(lst_celsius, 95)
heatwave_days = np.sum(lst_celsius > threshold, axis=0)
print(f"Mean heatwave days per pixel: {heatwave_days.mean():.1f}")
```

### Example 2: NDVI (Vegetation Index) Computation

```python
# Simulated satellite bands: NIR (Near-Infrared) and Red
np.random.seed(42)
nir = np.random.uniform(0.1, 0.8, (1000, 1000))
red = np.random.uniform(0.05, 0.5, (1000, 1000))

# NDVI formula: (NIR - Red) / (NIR + Red)
ndvi = (nir - red) / (nir + red + 1e-10)  # Small epsilon prevents division by zero

# Vegetation classification
dense_veg = ndvi > 0.5
sparse_veg = (ndvi > 0.2) & (ndvi <= 0.5)
non_veg = ndvi <= 0.2

# Fractional cover
total = ndvi.size
print(f"Dense vegetation: {dense_veg.sum() / total * 100:.1f}%")
print(f"Sparse vegetation: {sparse_veg.sum() / total * 100:.1f}%")
print(f"Non-vegetation: {non_veg.sum() / total * 100:.1f}%")
```

### Example 3: Water Quality Index

```python
np.random.seed(42)

# Water quality parameters for 500 monitoring stations
stations = {
    'DO': np.random.uniform(2, 12, 500),       # Dissolved oxygen (mg/L)
    'pH': np.random.uniform(6.0, 9.0, 500),    # pH
    'turbidity': np.random.uniform(0, 100, 500), # NTU
    'nitrates': np.random.uniform(0, 50, 500),  # mg/L
    'temp': np.random.uniform(10, 30, 500),     # °C
}

# Normalize each parameter to 0-1 scale
def normalize(data, min_val, max_val):
    return np.clip((data - min_val) / (max_val - min_val), 0, 1)

DO_norm = normalize(stations['DO'], 2, 12)
pH_norm = 1 - np.abs(stations['pH'] - 7.0) / 2.0  # Optimal pH = 7
turb_norm = 1 - normalize(stations['turbidity'], 0, 100)
nitr_norm = 1 - normalize(stations['nitrates'], 0, 50)

# Composite Water Quality Index
WQI = (DO_norm * 0.3 + pH_norm * 0.2 + turb_norm * 0.3 + nitr_norm * 0.2) * 100

# Classification
excellent = np.sum(WQI >= 80)
good = np.sum((WQI >= 60) & (WQI < 80))
fair = np.sum((WQI >= 40) & (WQI < 60))
poor = np.sum(WQI < 40)

print(f"Excellent: {excellent} | Good: {good} | Fair: {fair} | Poor: {poor}")
print(f"Mean WQI: {WQI.mean():.1f} ± {WQI.std():.1f}")
```

### Example 4: Evapotranspiration Calculation (Penman-Monteith Simplified)

```python
# Simplified daily ET calculation for a 30-day period
np.random.seed(42)

days = 30
stations = 100

# Environmental variables
Ta = np.random.normal(25, 5, (days, stations))    # Air temperature (°C)
Rn = np.random.uniform(5, 25, (days, stations))    # Net radiation (MJ/m²/day)
ws = np.random.uniform(1, 8, (days, stations))     # Wind speed (m/s)
ea = np.random.uniform(1, 4, (days, stations))     # Actual vapor pressure (kPa)

# Saturation vapor pressure (Magnus formula)
es = 0.6108 * np.exp(17.27 * Ta / (Ta + 237.3))

# Vapor pressure deficit
vpd = es - ea
vpd = np.clip(vpd, 0, None)  # No negative VPD

# Slope of saturation vapor pressure curve
delta = 4098 * es / (Ta + 237.3) ** 2

# Psychrometric constant
gamma = 0.0666  # kPa/°C (at standard conditions)

# Aerodynamic resistance
ra = 208 / np.clip(ws, 0.1, None)

# Simplified Penman-Monteith
ET = (0.408 * delta * Rn + gamma * 900 / (Ta + 273) * ws * vpd) / (delta + gamma * (1 + 0.34 * ws))
ET = np.clip(ET, 0, None)  # No negative ET

# Statistics
print(f"Mean daily ET: {ET.mean():.2f} mm/day")
print(f"Cumulative ET over 30 days: {ET.sum(axis=0).mean():.1f} mm")
print(f"Highest ET station: {ET.sum(axis=0).argmax()} ({ET.sum(axis=0).max():.1f} mm)")
```

```{admonition} tip
:class: tip
The examples above demonstrate a **complete scientific workflow** in NumPy: data generation/simulation → normalization → mathematical transformation → zonal statistics → classification — all using vectorized operations without a single Python loop. This is the NumPy way.
```

---

## Common Mistakes

### Mistake 1: Misunderstanding Broadcasting Shape Compatibility

```python
a = np.ones((4, 3))
b = np.ones((4, 1))

# OK: (4, 3) + (4, 1) → (4, 3)
c = a + b

# ERROR: (4, 3) + (1, 4) → dimension mismatch
d = np.ones((1, 4))
try:
    a + d
except ValueError as e:
    print(e)  # "shapes (4,3) (1,4) not aligned"
```

### Mistake 2: Using Python `sum()` Instead of `np.sum()`

```python
arr = np.array([1, 2, 3, 4, 5])

# SLOW — Python's built-in sum
total_slow = sum(arr)

# FAST — NumPy's vectorized sum
total_fast = np.sum(arr)  # or arr.sum()

# For 2D arrays, Python sum is VERY slow
big = np.random.randn(1000, 1000)
# DON'T: sum(sum(big))
# DO: big.sum()
```

### Mistake 3: Forgetting `axis` Parameter in Aggregations

```python
matrix = np.array([[1, 2, 3],
                    [4, 5, 6]])

# Sum of ALL elements
print(matrix.sum())          # 21

# Sum of each COLUMN (collapse rows)
print(matrix.sum(axis=0))    # [5, 7, 9]

# Sum of each ROW (collapse columns)
print(matrix.sum(axis=1))    # [6, 15]
```

### Mistake 4: Assuming `np.mean()` vs `np.average()` Are the Same

```python
# They differ when weights are provided
arr = np.array([1, 2, 3, 4, 5])
weights = np.array([0.5, 0.5, 0, 0, 0])

# np.mean — simple arithmetic mean
print(arr.mean())                          # 3.0

# np.average — can use weights
print(np.average(arr, weights=weights))    # 1.5 (weighted average)
```

### Mistake 5: Integer Overflow in Arithmetic

```python
# int8 can only hold -128 to 127
x = np.array([100, 100], dtype=np.int8)
print(x.sum())    # 200 → overflows! 200 - 256 = -56

# Fix: use larger dtype or cast before operation
x = x.astype(np.int16)
print(x.sum())    # 200
```

---

## Performance Tips

1. **Vectorize everything.** A single vectorized operation in C is 10–100x faster than a Python loop over array elements.

2. **Use the `out` parameter** to reuse memory and reduce allocation overhead:
   ```python
   result = np.empty_like(a)
   np.add(a, b, out=result)  # No new allocation
   ```

3. **Choose the right aggregation axis.** Summing along a contiguous axis is faster. For C-order arrays, `axis=-1` (innermost) is fastest.

4. **Prefer `np.add.reduce()` for custom reductions** `np.add.reduce(arr)` is faster than `arr.sum()` for simple cases; similarly for other ufuncs.

5. **Use `np.clip()` instead of `np.where()` for simple clipping.** `np.clip(data, -2, 2)` is faster and more readable than `np.where(data < -2, -2, np.where(data > 2, 2, data))`.

6. **Beware of unnecessary intermediate arrays.** Chain operations without creating named temporaries:
   - Good: `result = ((a + b) / c) * d` — one pass through memory
   - Better: `result = (a + b) * (d / c)` — fewer operations
   - For extreme cases, use `np.einsum()` for fused operations.

7. **Use `np.allclose()` for float comparisons** — never use `==` on floating-point arrays.

---

## Review Questions

1. What is a universal function (ufunc)? Give five examples.
2. State the three rules of broadcasting. Give an example of compatible and incompatible shapes.
3. What is the difference between `arr.sum()` and `arr.sum(axis=0)` on a 2D array?
4. How do `np.cumsum()` and `np.diff()` relate to each other? Show with an example.
5. How would you compute the element-wise square root of an array and store it in a pre-allocated array?
6. What is the difference between `&` and `and` when applied to NumPy arrays?
7. How do you compute the magnitude and phase of a complex array?
8. Why should you avoid Python's built-in `sum()` on large NumPy arrays?

---

## Summary

In this module, you learned:

- **Basic arithmetic**: `+`, `-`, `*`, `/`, `**`, `%` operate element-wise with broadcasting support
- **Universal functions**: sin, cos, exp, log, sqrt, and many more — all vectorized at C speed
- **Broadcasting**: automatic shape alignment following strict rules; eliminates manual array repetition
- **Aggregations**: sum, mean, min, max, prod, std, var — optionally along specific axes
- **Cumulative functions**: `cumsum()`, `cumprod()`, `diff()` for running totals and differences
- **Comparison and logic**: boolean arrays from comparison operators; `&`, `|`, `~` for compound logic
- **Complex numbers**: creation, arithmetic, magnitude, phase, and conjugate
- **Scientific applications**: LST analysis, NDVI, water quality indices, evapotranspiration — all using vectorized NumPy

You now have the mathematical foundation to tackle virtually any numerical computing task with NumPy.

---

## Practice Exercises

**Exercise 1:** Create two 1D arrays of length 1000: one from a uniform distribution [0, 1) and one from a standard normal. Compute:
```
a) Element-wise sum, difference, product, and quotient
b) Mean, standard deviation, and median of each
c) The 10th, 50th, and 90th percentiles of each
d) The correlation coefficient (hint: use std and covariance)
```

**Exercise 2:** Create a 100×100 matrix and compute:
```
a) Row-wise sum
b) Column-wise mean
c) Global standard deviation
d) Cumulative sum of each row (output shape 100×100)
e) First-order differences along axis=1
```

**Exercise 3:** Broadcasting practice. For shapes `(5, 1)` and `(1, 6)`:
```
a) Add them and print the resulting shape
b) Multiply them
c) Explain how broadcasting aligns the dimensions
```

**Exercise 4:** Simulate monthly temperature data (12 months) for 50 years at 200 locations (shape `(50, 12, 200)`). Compute:
```
a) Annual mean temperature (shape: `(50, 200)`)
b) Monthly climatology (shape: `(12, 200)`) — average across all years
c) Temperature anomaly for year 10 (shape: `(12, 200)`)
d) The 30-year running mean (window=30) using slicing and mean
```

**Exercise 5:** Write a function `standardize(arr, axis=0)` that returns z-scores along the specified axis using broadcasting. Test it on a 1000×10 array and verify that the standardized data has mean ≈ 0 and std ≈ 1 along the chosen axis.

**Exercise 6:** Generate a complex array of 100 elements with real parts uniformly distributed in [-1, 1] and imaginary parts uniformly distributed in [-1, 1]. Compute:
```
a) Magnitude of each element
b) Phase of each element
c) Number of elements with magnitude > 1
d) Mean magnitude
```
