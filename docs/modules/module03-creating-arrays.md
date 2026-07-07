---
title: "Module 3: Creating Arrays"
---

# Module 3: Creating Arrays

## Learning Objectives

- [ ] Create arrays from existing Python sequences using `np.array()`
- [ ] Use convenience functions: `zeros()`, `ones()`, `empty()`, `full()`
- [ ] Generate sequences with `arange()` and `linspace()`
- [ ] Build identity and diagonal matrices with `eye()` and `identity()`
- [ ] Generate random arrays from various probability distributions
- [ ] Create structured arrays with mixed data types
- [ ] Use masked arrays to handle missing or invalid data

---

## Creating Arrays from Existing Sequences

### `np.array()`

The most fundamental array creation function:

```python
import numpy as np

# From a list
arr = np.array([1, 2, 3, 4, 5])

# From a tuple
arr = np.array((10, 20, 30))

# From a list of lists (2D)
arr = np.array([[1, 2, 3], [4, 5, 6]])

# With explicit dtype
arr = np.array([1, 2, 3], dtype=np.float32)

# From a generator (materializes all elements)
arr = np.array(range(10))

# Nested mixed depths will be treated as object arrays
# or raise an error if ragged
```

```{admonition} warning
:class: warning
Ragged sequences (e.g., `[[1, 2], [3, 4, 5]]`) will create **object-dtype arrays** or raise `VisibleDeprecationWarning`. Ensure nested sequences have consistent lengths for multi-dimensional arrays.
```

### `np.asarray()` — Conversion Without Copy

```python
list_a = [1, 2, 3]
arr = np.asarray(list_a)  # Converts; shares memory if possible

# No copy if already an ndarray with matching dtype
arr2 = np.asarray(arr)    # arr2 is arr (no copy)
arr3 = np.array(arr)      # May or may not copy; use asarray for no-copy guarantee
```

```{admonition} tip
:class: tip
Use `np.asarray()` when you want to ensure an input is a NumPy array without incurring an unnecessary copy if it already is one. This is the standard idiom in library code.
```

### `np.fromiter()` — From Any Iterable

```python
def generate():
    for i in range(1000):
        yield i ** 2

arr = np.fromiter(generate(), dtype=np.float64, count=1000)
```

---

## Convenience Functions for Common Arrays

### `np.zeros()` — Arrays of Zeros

```python
# 1D
np.zeros(5)                 # array([0., 0., 0., 0., 0.])
np.zeros(5, dtype=int)      # array([0, 0, 0, 0, 0])

# 2D
np.zeros((3, 4))            # 3×4 matrix of zeros

# 3D
np.zeros((2, 3, 4))         # 2×3×4 tensor of zeros

# With order control
np.zeros((100, 100), order='F')  # Fortran-contiguous
```

### `np.ones()` — Arrays of Ones

```python
np.ones(5)                  # array([1., 1., 1., 1., 1.])
np.ones((3, 4), dtype=np.int32)  # 3×4 integer ones
np.ones((2, 2, 3))          # 3D tensor of ones
```

### `np.empty()` — Uninitialized Arrays

```{admonition} danger
:class: danger
`np.empty()` does **not** initialize memory — it contains whatever data was previously at that memory location. This is fast but dangerous. Always overwrite all elements before use.
```

```python
# Fast allocation — contents are unpredictable
arr = np.empty((1000, 1000))  # Uninitialized garbage values!
arr[:] = 0                    # Now safe — overwritten
```

```python
# Performance comparison
import time

n = 10_000_000

start = time.perf_counter()
z = np.zeros(n)
print(f"np.zeros:  {time.perf_counter() - start:.4f}s")

start = time.perf_counter()
e = np.empty(n)
print(f"np.empty:  {time.perf_counter() - start:.4f}s")
# Typically 2–10x faster for large arrays
```

### `np.full()` — Constant-Valued Arrays

```python
# Single fill value
np.full(5, 42)                      # array([42, 42, 42, 42, 42])
np.full((3, 4), 3.14)               # 3×4 matrix of 3.14

# Different fill values per row/column using broadcasting
np.full((3, 4), [1, 2, 3, 4])       # Each row has pattern [1,2,3,4]

# Complex fill values
np.full((2, 2), 1 + 2j, dtype=complex)  # array([[1+2j, 1+2j], [1+2j, 1+2j]])
```

---

## Sequence Generators

### `np.arange()` — Like Python's `range()`

`arange(start, stop, step, dtype=None)`

```python
# Simple range
np.arange(10)                    # [0 1 2 3 4 5 6 7 8 9]
np.arange(3, 10)                 # [3 4 5 6 7 8 9]
np.arange(0, 1, 0.2)             # [0.0  0.2  0.4  0.6  0.8]

# Floating-point caution
np.arange(0, 1, 0.1)             # [0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9]
# Note: may include endpoint due to floating-point error
```

```{admonition} warning
:class: warning
`arange()` with floating-point `step` can produce unexpected results due to floating-point rounding. Example: `np.arange(0, 1, 0.1)` should produce 10 elements, but floating-point error may produce 11. Use `linspace()` for precise control over floating-point sequences.
```

### `np.linspace()` — Evenly Spaced over Interval

`linspace(start, stop, num=50, endpoint=True, retstep=False, dtype=None)`

```python
# 5 evenly spaced points from 0 to 1 inclusive
np.linspace(0, 1, 5)             # [0.   0.25 0.5  0.75 1. ]

# Exclude endpoint
np.linspace(0, 1, 5, endpoint=False)  # [0.  0.2 0.4 0.6 0.8]

# Return step size
values, step = np.linspace(0, 10, 5, retstep=True)
# values: [ 0.   2.5  5.   7.5 10. ]
# step: 2.5

# Integer output (useful for indices)
np.linspace(0, 100, 5, dtype=int)  # [ 0 25 50 75 100]

# Log-spaced alternative
np.logspace(-3, 3, 7)    # [1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3]
```

### `arange()` vs `linspace()` — When to Use Each

| Function | Best For | Example |
|---|---|---|
| `arange()` | Fixed step size, integer or float | `np.arange(0, 360, 30)` — angles every 30° |
| `linspace()` | Fixed number of points over interval | `np.linspace(-5, 5, 1001)` — fine grid for plotting |

---

## Identity and Diagonal Matrices

### `np.eye()` — Identity with Flexible Shape

```python
# Square identity (N×N)
np.eye(4)
# [[1., 0., 0., 0.],
#  [0., 1., 0., 0.],
#  [0., 0., 1., 0.],
#  [0., 0., 0., 1.]]

# Rectangular (M×N) with diagonal offset
np.eye(3, 4)         # 3×4, diagonal starts at (0,0)
# [[1., 0., 0., 0.],
#  [0., 1., 0., 0.],
#  [0., 0., 1., 0.]]

np.eye(3, 4, k=1)    # k=1 shifts diagonal right
# [[0., 1., 0., 0.],
#  [0., 0., 1., 0.],
#  [0., 0., 0., 1.]]

np.eye(3, 4, k=-1)   # k=-1 shifts diagonal down
# [[0., 0., 0., 0.],
#  [1., 0., 0., 0.],
#  [0., 1., 0., 0.]]
```

### `np.identity()` — Strictly Square

```python
np.identity(4)
# Same as np.eye(4), but only supports square matrices
```

### `np.diag()` — Extract or Create Diagonal

```python
# Create diagonal matrix from 1D array
np.diag([1, 2, 3])
# [[1, 0, 0],
#  [0, 2, 0],
#  [0, 0, 3]]

# Extract diagonal from 2D array
mat = np.array([[1, 2, 3],
                 [4, 5, 6],
                 [7, 8, 9]])
np.diag(mat)  # [1, 5, 9]

# Off-diagonals
np.diag([1, 2], k=1)    # Upper diagonal
# [[0, 1, 0],
#  [0, 0, 2],
#  [0, 0, 0]]
```

---

## Random Array Creation

NumPy's `random` module provides a comprehensive suite of random number generators.

### Uniform Distributions

```python
# Seed for reproducibility
rng = np.random.default_rng(42)

# Uniform in [0, 1)
rng.random((3, 4))           # 3×4 of uniform [0,1)

# Uniform in [low, high)
rng.uniform(0, 10, size=(2, 3))

# Random integers in [low, high)
rng.integers(0, 100, size=10)

# Legacy API (still widely used but less flexible)
np.random.rand(3, 4)         # Uniform [0,1), 3×4
np.random.randint(0, 100, 10)  # Random integers
```

### Normal (Gaussian) Distributions

```python
# Standard normal (mean=0, std=1)
rng.normal(0, 1, size=(1000,))

# Custom mean and standard deviation
rng.normal(loc=5.0, scale=2.0, size=(100, 100))

# Legacy API
np.random.randn(3, 4)        # Standard normal, 3×4
```

```{admonition} tip
:class: tip
Use the new `Generator` API (`np.random.default_rng()`) over the legacy `np.random.*` functions. The new API is faster, has a cleaner interface, and uses the modern PCG64 or Philox algorithms instead of the older Mersenne Twister.
```

### Other Useful Distributions

```python
rng = np.random.default_rng(42)

# Binomial (n trials, p probability)
rng.binomial(n=10, p=0.5, size=100)

# Poisson (lambda rate parameter)
rng.poisson(lam=3.0, size=100)

# Exponential (1/beta scale)
rng.exponential(scale=1.0, size=100)

# Beta (alpha, beta)
rng.beta(a=2, b=5, size=100)

# Gamma (shape, scale)
rng.gamma(shape=2.0, scale=2.0, size=100)

# Chi-square (df degrees of freedom)
rng.chisquare(df=3, size=100)

# Multivariate normal
mean = [0, 0]
cov = [[1, 0.5], [0.5, 1]]
rng.multivariate_normal(mean, cov, size=100)
```

### Random Sampling

```python
# Random permutation
rng.permutation(10)                    # Shuffled array of 0..9
rng.permutation(np.array([10, 20, 30, 40]))

# Random choice with/without replacement
rng.choice(['a', 'b', 'c', 'd'], size=10, replace=True)
rng.choice(100, size=10, replace=False)  # Without replacement

# Weighted choice
rng.choice(['low', 'mid', 'high'], p=[0.3, 0.5, 0.2], size=100)
```

```{admonition} warning
:class: warning
Always set a **random seed** for reproducible results in scientific work. In the new API: `rng = np.random.default_rng(42)`. In legacy: `np.random.seed(42)`. Without a seed, results will differ every run.
```

---

## Structured Arrays

Structured arrays allow you to store **heterogeneous data types** in a single array — similar to a table or a database record.

### Defining a Structured dtype

```python
import numpy as np

# Define a structured dtype
dtype = np.dtype([
    ('name', 'U20'),      # Unicode string, max 20 chars
    ('age', 'i4'),         # 32-bit integer
    ('height', 'f8'),      # 64-bit float
    ('active', 'b'),       # byte (bool)
])

# Create structured array
people = np.array([
    ('Alice',   28, 1.65, True),
    ('Bob',     35, 1.80, False),
    ('Charlie', 22, 1.75, True),
], dtype=dtype)

print(people)
# [('Alice', 28, 1.65,  True)
#  ('Bob',   35, 1.80, False)
#  ('Charlie', 22, 1.75,  True)]

# Access by field name
print(people['name'])    # ['Alice' 'Bob' 'Charlie']
print(people['age'])     # [28 35 22]

# Record-level access
print(people[1])         # ('Bob', 35, 1.80, False)

# Advanced: multi-field indexing
print(people[['name', 'height']])
```

### Creating from a Dictionary

```python
people2 = np.array([
    {'name': 'Diana', 'age': 31, 'height': 1.72, 'active': True},
    {'name': 'Eve',   'age': 29, 'height': 1.68, 'active': False},
], dtype=dtype)
```

### Field Operations

```python
# Filtering on structured fields
tall_active = people[(people['height'] > 1.7) & (people['active'])]

# Adding computed fields
ages = people['age']
mean_age = np.mean(ages)

# Sorting by field
sorted_people = np.sort(people, order='age')  # Sort by age
```

### Nested dtypes

```python
nested_dtype = np.dtype([
    ('point', [('x', 'f8'), ('y', 'f8')]),
    ('label', 'U10'),
])

data = np.array([
    ((1.0, 2.0), 'A'),
    ((3.0, 4.0), 'B'),
], dtype=nested_dtype)

print(data['point']['x'])  # [1. 3.]
```

```{admonition} note
:class: note
Structured arrays are memory-efficient compared to Python dictionaries or lists of objects. Each record is a contiguous block of bytes. However, field access still involves a view or copy, so for very large datasets, consider columnar storage (e.g., pandas or Arrow).
```

---

## Masked Arrays

Masked arrays handle **missing or invalid data** gracefully — operations on masked values are simply skipped.

### Creating Masked Arrays

```python
import numpy as np
import numpy.ma as ma

# From existing array with mask
data = np.array([1.0, 2.0, -9999, 4.0, 5.0])
mask = (data == -9999)

masked_arr = ma.masked_array(data, mask=mask)
print(masked_arr)
# [1.0 2.0 -- 4.0 5.0]

# Using convenience functions
masked_arr2 = ma.masked_equal(data, -9999)  # Mask specific value
masked_arr3 = ma.masked_where(data < 0, data)  # Mask by condition
masked_arr4 = ma.masked_invalid([1.0, np.nan, np.inf, 4.0])
```

### Operations on Masked Arrays

```python
# Operations skip masked values
print(masked_arr.sum())     # 12.0  (sum of 1+2+4+5)
print(masked_arr.mean())    # 3.0
print(masked_arr.min())     # 1.0
print(masked_arr.max())     # 5.0

# Access the mask
print(masked_arr.mask)      # [False False  True False False]

# Access the original data
print(masked_arr.data)      # [1. 2. -9999. 4. 5.]

# Modify masked values
masked_arr[masked_arr.mask] = np.nan
```

### Use Case: Satellite Image with Cloud Mask

```python
# Simulated satellite data with cloud-masked pixels
satellite_band = np.random.normal(0.4, 0.1, (100, 100))
cloud_mask = np.random.random((100, 100)) > 0.8  # 20% cloud cover

# Apply mask
clean_band = ma.masked_array(satellite_band, mask=cloud_mask)

# Cloud-free statistics
print(f"Cloud-free pixels: {clean_band.count()}")
print(f"Mean reflectance:  {clean_band.mean():.3f}")
print(f"Std reflectance:   {clean_band.std():.3f}")
```

```{admonition} tip
:class: tip
Masked arrays are essential for **Earth observation, climate science, and sensor data** where missing values, cloud cover, or instrument errors are common. They propagate through calculations automatically — no need for manual NaN-handling.
```

---

## Summary of Creation Methods

| Function | Description | Dimensions | Custom dtype? |
|---|---|---|---|
| `np.array()` | From Python sequences | Any | Yes |
| `np.zeros()` | All zeros | Any | Yes |
| `np.ones()` | All ones | Any | Yes |
| `np.empty()` | Uninitialized (fast) | Any | Yes |
| `np.full()` | Constant fill value | Any | Yes |
| `np.arange()` | Range with step | 1D | Yes |
| `np.linspace()` | Evenly spaced over interval | 1D | Yes |
| `np.logspace()` | Log-spaced over interval | 1D | Yes |
| `np.eye()` / `np.identity()` | Identity matrix | 2D | Yes |
| `np.diag()` | Diagonal matrix or extract diagonal | 1D/2D | Yes |
| `np.random.*` | Various random distributions | Any | Yes |
| Structured dtype | Mixed-type records | 1D | Custom |
| `ma.masked_array()` | Missing/invalid data | Any | Yes |

---

## Common Mistakes

### Mistake 1: Using `np.empty()` Without Overwriting

```python
# WRONG — contains garbage values
data = np.empty(1000)
result = data * 2  # Multiplying garbage!

# RIGHT
data = np.empty(1000)
data[:] = some_values  # Always overwrite
```

### Mistake 2: Floating-Point Issues with `arange()`

```python
# WRONG — may include endpoint due to FP error
steps = np.arange(0, 1, 0.1)
print(len(steps))  # Might be 10 or 11!

# RIGHT — use linspace for exact count
steps = np.linspace(0, 1, 11, endpoint=False)
```

### Mistake 3: Forgetting `dtype` in Memory-Constrained Environments

```python
# Creates float64 by default (8 bytes per element)
big = np.zeros((10000, 10000))  # 800 MB!

# Use float32 (4 bytes per element)
big = np.zeros((10000, 10000), dtype=np.float32)  # 400 MB
```

### Mistake 4: Not Setting Random Seed

```python
# Results will differ every run
np.random.seed(42)  # Always set for reproducibility
data = np.random.randn(1000)
```

---

## Performance Tips

1. **Pre-allocate with `np.empty()`** when you will fill every element individually — avoids zero-initialization cost.

2. **Prefer `np.zeros()` over `np.empty()` + manual fill** when you need zeros — the C-level memset is heavily optimized.

3. **Use `np.fromiter()` for generator-based data** — it avoids building an intermediate list.

4. **For large random arrays, use the new Generator API** — `rng = np.random.default_rng()` is faster and more flexible than `np.random.*`.

5. **Match dtype to your precision requirements** — default `float64` doubles memory vs `float32`.

6. **Structured arrays are fast for field access** but adding/removing fields requires creating a new array.

---

## Review Questions

1. What is the difference between `np.ones()` and `np.full()`?
2. When would you use `np.linspace()` instead of `np.arange()`?
3. How do you create a 3×3 identity matrix in NumPy? How about a 3×5 rectangular identity?
4. What is the purpose of `np.empty()` and why is it faster than `np.zeros()`?
5. How do you create a reproducible sequence of random numbers?
6. What are structured arrays useful for? Give two examples.
7. How do masked arrays differ from regular arrays in handling of missing data?

---

## Summary

In this module, you learned:

- **From sequences**: `np.array()`, `np.asarray()`, `np.fromiter()` convert Python data to arrays
- **Convenience functions**: `zeros()`, `ones()`, `empty()`, `full()` create common arrays efficiently
- **Sequences**: `arange()` for fixed-step ranges; `linspace()` for fixed-count intervals; `logspace()` for logarithmic spacing
- **Identity/diagonal**: `eye()`, `identity()`, `diag()` for identity, rectangular identity, and diagonal extraction
- **Random arrays**: uniform, normal, and many other distributions via `np.random.default_rng()`
- **Structured arrays**: `dtype` with named fields for heterogeneous tabular data
- **Masked arrays**: `ma.masked_array()` for missing or invalid data management

In the next module, we'll explore array indexing and slicing — how to access, modify, and subset array data efficiently.

---

## Practice Exercises

**Exercise 1:** Create the following arrays without typing out all elements manually:

```
a) A 1D array: [0, 2, 4, 6, 8, 10]
b) A 5×5 matrix of all 7s
c) A 4×4 identity matrix
d) 1001 evenly spaced points from -π to π
e) A 3×4 matrix of uniform random values between -1 and 1
```

**Exercise 2:** Create a structured array for weather data with fields: `station_id` (string), `temperature` (float32), `humidity` (float32), `precipitation` (float32), and `timestamp` (int64). Populate it with 10 synthetic records.

**Exercise 3:** Create a random 1000-element array from a standard normal distribution. Compute the empirical mean and standard deviation. Compare to the theoretical values (0 and 1). Increase the sample size to 1,000,000 and observe convergence.

**Exercise 4:** Create a masked array from the following data: `[1, 2, -999, 4, -999, 6]`, masking -999 values. Compute the sum, mean, and standard deviation with and without the mask.

**Exercise 5:** Time the creation of a 10-million-element array using `np.empty()`, `np.zeros()`, and `np.ones()`. Which is fastest? Explain why.
