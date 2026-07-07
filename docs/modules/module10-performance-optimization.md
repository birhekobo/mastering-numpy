---
title: "Module 10: Performance Optimization"
---

# Module 10: Performance Optimization

## Learning Objectives

- [ ] Understand vectorization and replace explicit loops with array operations
- [ ] Apply broadcasting rules to write concise, fast code
- [ ] Optimize memory usage through dtype selection and in-place operations
- [ ] Use the `out` parameter in ufuncs to avoid reallocation
- [ ] Create arrays efficiently and avoid concatenation in loops
- [ ] Time code with `timeit`, `%timeit`, and `%%timeit`
- [ ] Benchmark NumPy vs pure Python on realistic tasks
- [ ] Use Numba for JIT-compiled NumPy code
- [ ] Profile memory usage and identify bottlenecks
- [ ] Follow a performance best-practices checklist

---

## The Performance Mindset

NumPy is fast — but only when used correctly. The key to NumPy performance is **moving computation from Python to C**. Every Python-level loop over array elements defeats NumPy's purpose.

```{admonition} note
:class: note
The NumPy mantra: **"If you're writing a loop over array elements, you're probably doing it wrong."** The goal is to push loops from slow Python into fast compiled C/Fortran code.
```

```python
import numpy as np
import timeit
```

---

## Vectorization vs Loops

### The Core Idea

Vectorization means applying operations to **entire arrays at once**, eliminating Python-level loops.

$$
\mathbf{c} = \mathbf{a} + \mathbf{b} \quad \text{(one C-level loop)}
$$

vs

```python
for i in range(n):
    c[i] = a[i] + b[i]   # n Python-level loops
```

### Speed Comparison

Let's measure the difference on a realistic task — computing the Euclidean distance matrix:

```python
def euclidean_loops(X):
    """Compute pairwise distances using Python loops."""
    n = X.shape[0]
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            diff = X[i] - X[j]
            D[i, j] = np.sqrt(np.dot(diff, diff))
    return D

def euclidean_vectorized(X):
    """Compute pairwise distances using vectorization."""
    # ||x_i - x_j||² = ||x_i||² + ||x_j||² - 2 x_i · x_j
    norm_sq = np.sum(X ** 2, axis=1)
    D_sq = norm_sq[:, np.newaxis] + norm_sq[np.newaxis, :] - 2 * X @ X.T
    np.maximum(D_sq, 0, out=D_sq)  # numerical safety
    return np.sqrt(D_sq)

# Test
rng = np.random.default_rng(42)
X = rng.standard_normal((200, 50))

# Time
loop_time = %timeit -o euclidean_loops(X)
vec_time = %timeit -o euclidean_vectorized(X)

print(f"Loops: {loop_time.best:.4f}s")
print(f"Vectorized: {vec_time.best:.4f}s")
print(f"Speedup: {loop_time.best / vec_time.best:.1f}x")
```

Typical output (your hardware may vary):

```
Loops: 1.2474s
Vectorized: 0.0189s
Speedup: 66.0x
```

```{admonition} warning
:class: warning
The vectorized version uses **broadcasting** (`norm_sq[:, None] + norm_sq[None, :]`) which creates an intermediate $n \times n$ array. For very large $n$, this may cause memory issues. The loop version uses O(n²) time but O(1) extra memory — sometimes you must trade memory for speed.
```

### When Looping Is Acceptable

Vectorization isn't always the answer. Loops are acceptable when:

1. The operation **cannot be expressed** in terms of array operations (e.g., recursive computation)
2. The data is **too large** to fit in memory (out-of-core computation)
3. The loop overhead is **negligible** compared to the work per iteration
4. You're using **Numba** to JIT-compile the loop

```python
# Example: cumulative product with a conditional (hard to vectorize)
def conditional_cumprod(arr, threshold):
    """Cumulative product that resets to 1 after exceeding threshold."""
    result = np.ones_like(arr)
    prod = 1.0
    for i, val in enumerate(arr):
        prod *= val
        if prod > threshold:
            prod = 1.0
        result[i] = prod
    return result

# This is genuinely hard to vectorize efficiently
```

```{admonition} tip
:class: tip
Profile first, optimize second. Don't assume a loop is slow — measure it. Many "optimizations" that make code harder to read provide negligible benefit. Focus on the **hot spots** — the 20% of code that takes 80% of time.
```

---

## Broadcasting in Practice

Broadcasting allows NumPy to perform operations between arrays of **different shapes** without creating explicit copies.

### Broadcasting Rules

1. **Align shapes** from the rightmost dimension
2. **Compare** each dimension: equal or one of them is 1
3. **If all dimensions satisfy rule 2**, broadcast works
4. **Size 1 dimensions** are "stretched" to match

$$
\text{Shape }A: \quad (3, \cancel{1}, 5) \\
\text{Shape }B: \quad (\cancel{1}, 4, 5) \\
\text{Result:} \quad (3, 4, 5)
$$

```python
# Broadcasting examples
a = np.ones((3, 1, 5))  # shape: (3, 1, 5)
b = np.ones((1, 4, 5))  # shape: (1, 4, 5)
c = a + b                # shape: (3, 4, 5)
print(f"Broadcast result shape: {c.shape}")

# Common patterns
arr = np.random.randn(100, 10)  # 100 samples, 10 features

# Center the data (subtract column means)
centered = arr - arr.mean(axis=0)  # (100, 10) - (10,) → broadcast

# Standardize (z-score)
standardized = (arr - arr.mean(axis=0)) / arr.std(axis=0)

# Add a row vector to every row
row_vector = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
result = arr + row_vector  # (100, 10) + (10,) → (100, 10)
```

### Advanced Broadcasting: Outer Operations

```python
# Outer sum via broadcasting
x = np.array([1, 2, 3])
y = np.array([4, 5, 6, 7])
outer_sum = x[:, np.newaxis] + y[np.newaxis, :]
print("Outer sum:")
print(outer_sum)

# Equivalent with np.newaxis
outer_sum = x[:, None] + y[None, :]
print("\nOuter sum (with None):")
print(outer_sum)

# All-pairs distance matrix
points = np.array([[1, 2], [3, 4], [5, 6]])
diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
distances = np.sqrt(np.sum(diff ** 2, axis=-1))
print("\nPairwise distance matrix:")
print(distances)
```

### Performance Impact of Broadcasting

Broadcasting avoids creating explicit expanded arrays, saving memory and time:

```python
# Without broadcasting (manual expansion)
a = np.random.randn(1000)
b = np.random.randn(1000, 1000)
a_expanded = np.tile(a, (1000, 1))  # explicitly replicate
result_slow = a_expanded + b

# With broadcasting (no copy)
result_fast = a + b  # broadcasts automatically

# Verify equivalence
print(f"Results match: {np.allclose(result_slow, result_fast)}")
```

```{admonition} note
:class: note
`np.tile` and `np.repeat` create explicit copies — avoid them when broadcasting suffices. Broadcasting is essentially **free** (zero memory overhead), while `tile` multiplies memory usage.
```

### Common Broadcasting Gotchas

```python
# Shape mismatch that LOOKS like it should work
a = np.random.randn(10, 3)  # (10, 3)
b = np.random.randn(10, 4)  # (10, 4)

# a + b  ← Error! Trailing dimensions 3 ≠ 4

# Fix: reshape to make it work
b = b[:, :3]  # trim to (10, 3)
c = a + b     # now works

# For matrix + vector, be explicit
arr = np.random.randn(100, 10)
vec = np.random.randn(10)

arr + vec      # OK — (100, 10) + (10,) → (100, 10)
arr + vec[:, None]  # ALSO OK — (100, 10) + (10, 1) → (100, 10) — different result!
```

---

## Memory Optimization

### Choosing the Right dtype

The single biggest memory optimization is choosing the smallest dtype that meets your precision needs:

```python
# Memory comparison
shapes = [(1000, 1000), (5000, 5000)]
dtypes = [np.float16, np.float32, np.float64]

for shape in shapes:
    print(f"\nShape: {shape} ({shape[0] * shape[1]:,} elements)")
    for dtype in dtypes:
        arr = np.ones(shape, dtype=dtype)
        print(f"  {str(dtype):10s}: {arr.nbytes / 1e6:.2f} MB")
```

Output:

```
Shape: (1000, 1000) (1,000,000 elements)
  float16   : 2.00 MB
  float32   : 4.00 MB
  float64   : 8.00 MB

Shape: (5000, 5000) (25,000,000 elements)
  float16   : 50.00 MB
  float32   : 100.00 MB
  float64   : 200.00 MB
```

```{admonition} tip
:class: tip
Guidelines for dtype selection:
- **float64**: Default, use for general scientific computing, high-precision requirements
- **float32**: Machine learning inference, image processing (8-bit precision is ~2-3 decimal digits)
- **float16**: GPU training, storage of large arrays where approximate values suffice
- **int8/uint8**: Image pixels (0-255), flags, categorical codes
- **int32**: Indexing arrays up to 2 billion elements
```

### In-Place Operations

In-place operations avoid allocating new memory:

```python
n = 10_000_000
arr = np.random.randn(n)

# Allocating (creates a new array)
b = arr + 1     # allocates new array
c = np.add(arr, 1)  # allocates new array

# In-place (reuses memory)
arr += 1        # modifies arr in place
np.add(arr, 1, out=arr)  # also in-place

# More examples
arr *= 2        # in-place multiply
np.multiply(arr, 2, out=arr)
arr **= 2       # in-place power
```

### Using `out` in Ufuncs

Every NumPy universal function (ufunc) accepts an `out` parameter:

```python
# Without out — allocates new memory
a = np.random.randn(1000)
b = np.random.randn(1000)
c = np.add(a, b)  # new allocation

# With out — reuses existing memory
result = np.empty_like(a)
np.add(a, b, out=result)  # reuses result

# Chained operations with out
np.add(a, b, out=result)
np.multiply(result, 2, out=result)
np.sqrt(result, out=result)

# Compare memory
import sys
print(f"Without out: ~{sys.getsizeof(c)} bytes")
print(f"With out: ~{sys.getsizeof(result)} bytes (plus result allocation)")
```

```{admonition} warning
:class: warning
The `out` parameter doesn't help if you create a new array for `out` each time. The benefit is **reusing** a pre-allocated buffer across many operations or iterations.
```

### Memory-Mapped Arrays

For datasets too large to fit in RAM, use `np.memmap`:

```python
# Create a memory-mapped array (writes to disk)
filename = 'large_data.dat'
mmap = np.memmap(filename, dtype='float32', mode='w+', shape=(100000, 1000))
mmap[:] = np.random.randn(100000, 1000)  # writes to disk
mmap.flush()

# Read without loading into RAM
mmap_read = np.memmap(filename, dtype='float32', mode='r', shape=(100000, 1000))
col_mean = mmap_read[:, 50].mean()  # only loads column 50
print(f"Column 50 mean: {col_mean}")

# Clean up
import os
os.remove(filename)
```

---

## Efficient Array Creation

### Avoid Concatenation in Loops

This is the single most common performance anti-pattern:

```python
def build_array_slow(n_chunks=1000, chunk_size=100):
    """SLOW — concatenation in a loop (quadratic)."""
    result = np.empty((0, 10))
    for i in range(n_chunks):
        chunk = np.random.randn(chunk_size, 10)
        result = np.concatenate([result, chunk])  # O(n²)!
    return result

def build_array_fast(n_chunks=1000, chunk_size=100):
    """FAST — pre-allocate or use a list."""
    # Method 1: Pre-allocate
    result = np.empty((n_chunks * chunk_size, 10))
    for i in range(n_chunks):
        result[i * chunk_size:(i + 1) * chunk_size] = np.random.randn(chunk_size, 10)
    return result

def build_array_fastest(n_chunks=1000, chunk_size=100):
    """FASTEST — generate all at once."""
    return np.random.randn(n_chunks * chunk_size, 10)

# Compare
n_chunks, chunk_size = 500, 100

# slow_time = %timeit -o build_array_slow(n_chunks, chunk_size)
fast_time = %timeit -o build_array_fast(n_chunks, chunk_size)
fastest_time = %timeit -o build_array_fastest(n_chunks, chunk_size)

print(f"Pre-allocate: {fast_time.best:.4f}s")
print(f"All at once:  {fastest_time.best:.4f}s")
# print(f"Slow (loop concat): {slow_time.best:.4f}s")
```

```{admonition} danger
:class: danger
Avoid `np.append` in loops at all costs! Each call creates a new copy of the entire array. The cost is O(n²) in the total number of elements. For a loop with 10,000 iterations, that's 50 million element-copy operations instead of 10,000.
```

### Pre-Allocation Strategies

```python
# Know the final size? Pre-allocate
n = 1_000_000
data = np.empty(n)  # uninitialized (fastest)
data = np.zeros(n)  # zero-initialized

# Don't know exact size? Collect in list
rows = []
for i in range(1000):
    row = np.random.randn(50)
    rows.append(row)
result = np.array(rows)  # single copy at the end

# Or use a generator for very large datasets
def data_generator(n_batches):
    for i in range(n_batches):
        yield np.random.randn(100, 50)

result = np.concatenate(list(data_generator(100)))
```

---

## Timing Code

### `timeit` Module

```python
import timeit

# Single expression
time = timeit.timeit('np.mean(np.random.randn(1000))',
                      setup='import numpy as np',
                      number=10000)
print(f"Time per call: {time / 10000 * 1e6:.2f} µs")

# Using timeit.repeat for best-of measurement
times = timeit.repeat('np.dot(a, b)',
                       setup='import numpy as np; a=np.random.randn(1000,1000); b=np.random.randn(1000,1000)',
                       repeat=5, number=100)
print(f"Best: {min(times) / 100:.4f}s, Worst: {max(times) / 100:.4f}s")
```

### Jupyter `%timeit` and `%%timeit`

```python
# %timeit — single line
# %timeit np.linalg.eig(np.random.randn(100, 100))

# %%timeit — entire cell
# %%timeit
# a = np.random.randn(1000, 1000)
# b = np.random.randn(1000, 1000)
# c = a @ b
```

```{admonition} tip
:class: tip
Always use `%timeit` instead of `%time` for reliable measurements. `%timeit` automatically determines the optimal number of iterations and runs multiple loops to account for variance.
```

### Writing Benchmarks

```python
def benchmark(func, *args, n_runs=10, label=None):
    """Benchmark a function with multiple runs."""
    # Warm-up
    for _ in range(3):
        func(*args)

    times = []
    for _ in range(n_runs):
        tic = timeit.default_timer()
        func(*args)
        toc = timeit.default_timer()
        times.append(toc - tic)

    times = np.array(times)
    label = label or func.__name__
    print(f"{label:30s}: {times.mean()*1000:8.3f} ms ± {times.std()*1000:.3f} ms")

# Usage
a = np.random.randn(5000, 5000)
b = np.random.randn(5000, 5000)

benchmark(lambda: a @ b, label="matmul (float64)")
benchmark(lambda: a.astype(np.float32) @ b.astype(np.float32), label="matmul (float32)")
```

---

## NumPy vs Pure Python Benchmarks

### Element-wise Operations

```python
n = 10_000_000
py_list = list(range(n))
np_arr = np.arange(n, dtype=np.int64)

# Python sum
py_time = %timeit -o sum(py_list)

# NumPy sum
np_time = %timeit -o np.sum(np_arr)

print(f"Python: {py_time.best:.4f}s")
print(f"NumPy:  {np_time.best:.4f}s")
print(f"Speedup: {py_time.best / np_time.best:.0f}x")
```

### Mathematical Operations

```python
def python_operations(x):
    """Pure Python math on list."""
    return [v**2 + 2*v + 1 for v in x]

def numpy_operations(x):
    """Vectorized NumPy operations."""
    return x**2 + 2*x + 1

py_list = list(range(1_000_000))
np_arr = np.arange(1_000_000, dtype=np.float64)

py_time = %timeit -o python_operations(py_list)
np_time = %timeit -o numpy_operations(np_arr)

print(f"Python: {py_time.best:.4f}s")
print(f"NumPy:  {np_time.best:.4f}s")
print(f"Speedup: {py_time.best / np_time.best:.0f}x")
```

### Matrix Operations

```python
n = 1000
A_list = [[float(i+j) for j in range(n)] for i in range(n)]
B_list = [[float(i-j) for j in range(n)] for i in range(n)]

A_np = np.array(A_list)
B_np = np.array(B_list)

def python_matmul(A, B):
    """Naive Python matrix multiplication (O(n³))."""
    n = len(A)
    C = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            s = 0.0
            for k in range(n):
                s += A[i][k] * B[k][j]
            C[i][j] = s
    return C

# Python matmul is extremely slow for n=1000 — don't run this!
# numpy matmul
np_time = %timeit -o A_np @ B_np
print(f"NumPy matmul (1000×1000): {np_time.best:.4f}s")
# NumPy uses optimized BLAS — typically 500-5000x faster than pure Python
```

```{admonition} note
:class: note
NumPy's matrix multiplication is implemented in optimized BLAS (Basic Linear Algebra Subprograms). For a 1000×1000 matrix, NumPy takes ~0.02 seconds while pure Python would take **minutes**. The gap widens dramatically with matrix size.
```

---

## Numba for JIT Compilation

[Numba](http://numba.pydata.org/) is a just-in-time (JIT) compiler that translates a subset of Python and NumPy code into fast machine code.

### Basic Numba

```python
from numba import jit, njit, vectorize

# Pure Python loop (slow)
def sum_2d_python(arr):
    """Sum elements with Python loop."""
    m, n = arr.shape
    total = 0.0
    for i in range(m):
        for j in range(n):
            total += arr[i, j]
    return total

# Numba JIT-compiled (fast!)
@njit
def sum_2d_numba(arr):
    """Same loop, but JIT-compiled."""
    m, n = arr.shape
    total = 0.0
    for i in range(m):
        for j in range(n):
            total += arr[i, j]
    return total

arr = np.random.randn(1000, 1000)

# Warm-up JIT
_ = sum_2d_numba(arr)

# Benchmark
py_time = %timeit -o sum_2d_python(arr)
nb_time = %timeit -o sum_2d_numba(arr)

print(f"Python: {py_time.best:.4f}s")
print(f"Numba:  {nb_time.best:.4f}s")
print(f"Speedup: {py_time.best / nb_time.best:.0f}x")
```

```{admonition} tip
:class: tip
Numba can make Python loops **as fast as C** — often 100-1000x speedups. It's especially useful when:
1. Your algorithm can't be easily vectorized
2. You need fine-grained control over memory access patterns
3. You're writing a loop that NumPy's vectorized primitives can't express
```

### Numba with NumPy Functions

```python
@njit
def black_scholes_numba(S, K, T, r, sigma):
    """Black-Scholes option pricing — Numba accelerated."""
    N = len(S)
    C = np.empty(N)
    for i in range(N):
        d1 = (np.log(S[i] / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        from numba import jit, njit, vectorize  # Use scipy.stats.norm.cdf equivalent
    return C

# Numba supports many NumPy functions natively:
# np.sum, np.mean, np.std, np.dot, np.sqrt, np.exp, np.log, np.sin, etc.
```

### Vectorized Functions with Numba

```python
@vectorize(['float64(float64, float64)'], target='parallel')
def hw_function(x, y):
    """Element-wise function, automatically parallelized."""
    if x > 0:
        return np.sqrt(x**2 + y**2)
    else:
        return np.abs(x - y)

# Apply to arrays (automatically parallel)
a = np.random.randn(10_000_000)
b = np.random.randn(10_000_000)
result = hw_function(a, b)
```

### Numba Limitations

```{admonition} warning
:class: warning
Numba doesn't support all NumPy features:
- No `np.linalg` functions (except `np.dot`)
- Limited support for object arrays and structured dtypes
- No support for `np.nditer` or advanced indexing with boolean arrays
- Python objects and dictionaries are very limited
- First call is slow (compilation overhead)

Use `@njit` (short for `@jit(nopython=True)`) to ensure no Python object mode fallback.
```

---

## Profiling Memory Usage

### Tracking Array Memory

```python
import sys

# Basic memory info
arr = np.random.randn(10000, 10000)
print(f"Array nbytes: {arr.nbytes / 1e6:.2f} MB")

# Total including overhead
print(f"Array size (sys): {sys.getsizeof(arr) / 1e6:.2f} MB")

# For views — only the view object is new, data is shared
view = arr[:5000, :5000]
print(f"View nbytes: {view.nbytes / 1e6:.2f} MB")
print(f"View shares memory: {np.shares_memory(arr, view)}")

copy = arr[:5000, :5000].copy()
print(f"Copy nbytes: {copy.nbytes / 1e6:.2f} MB")
```

### `memory_profiler` Usage

```python
# Install: pip install memory_profiler psutil

# In a script, decorate functions:
# @profile
# def my_function():
#     ...

# Run: python -m memory_profiler my_script.py

# Programmatic usage
import psutil
import os

def get_memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1e6  # MB

before = get_memory_usage()
arr = np.random.randn(10000, 10000)
after = get_memory_usage()
print(f"Memory increase: {after - before:.2f} MB")
```

### Finding Memory Bottlenecks

```python
# Common memory-heavy patterns
def memory_intensive():
    """Demonstrates memory-heavy operations to avoid."""
    X = np.random.randn(10000, 1000)

    # BAD — creates intermediate (10000, 10000) array
    pairwise = X @ X.T  # 800 MB for 10000×10000 float64

    # BAD — explicit expansion via tile
    expanded = np.tile(X.sum(axis=0), (X.shape[0], 1))  # duplicates data

    # GOOD — uses broadcasting, no copy
    centered = X - X.mean(axis=0)

    return centered

# Check if operations create copies
arr = np.random.randn(100, 50)
a = arr.sum(axis=0)
b = np.broadcast_to(a, (100, 50))
print(f"Broadcast view shares memory: {np.shares_memory(b, a)}")
```

---

## Performance Best Practices Checklist

### Before Writing Code

- [ ] **Profile first** — identify the actual bottleneck before optimizing
- [ ] **Know your data size** — will it fit in RAM? What dtype is sufficient?
- [ ] **Choose the right algorithm** — O(n log n) beats O(n²) regardless of optimization

### Writing Code

- [ ] **Vectorize all element-wise operations** — no explicit loops over array elements
- [ ] **Use broadcasting** instead of `tile`, `repeat`, or manual expansion
- [ ] **Pre-allocate results** — avoid `np.append` and `np.concatenate` in loops
- [ ] **Choose the smallest sufficient dtype** — `float32` instead of `float64` when appropriate
- [ ] **Use `out` parameter** in ufuncs for repeated operations
- [ ] **Use in-place operators** (`+=`, `*=`, etc.) when the original array is no longer needed
- [ ] **Avoid copying** — prefer views over copies (check with `np.shares_memory`)
- [ ] **Minimize Python-level loops** — use NumPy's built-in functions

### Large Data

- [ ] **Use generators** for streaming data processing
- [ ] **Use `np.memmap`** for data too large for RAM
- [ ] **Chunk computations** — process in blocks instead of all at once
- [ ] **Use `np.einsum`** for complex tensor contractions (optimal memory access)

### Profiling and Tuning

- [ ] **Use `%timeit`** for reliable timing measurements
- [ ] **Benchmark against alternatives** — don't assume which approach is faster
- [ ] **Consider Numba** for loops that can't be vectorized
- [ ] **Check BLAS backend** — MKL can be 2-5x faster than default OpenBLAS on Intel

### Quick Reference: Common Optimizations

| Pattern | Slow (Avoid) | Fast (Use) | Speedup |
|---|---|---|---|
| Element-wise op | `for i: c[i] = a[i] + b[i]` | `c = a + b` | 10-100x |
| Accumulation | `result = []; for ...: result.append(x)` | Pre-allocate or list comprehension | 2-10x |
| Concatenation in loop | `for: arr = np.concat([arr, x])` | Collect list, concat once | 10-1000x |
| Explicit expansion | `np.tile(a, (n, 1)) + b` | `a + b` (broadcasting) | 2-10x + memory |
| Iterating rows | `for i: row_sum(arr[i])` | `arr.sum(axis=1)` | 10-100x |
| dtype | Always `float64` | Appropriate smallest dtype | 2x memory + speed |
| BLAS ops | NumPy without MKL | NumPy with MKL/OpenBLAS | 2-5x on Intel |

### Final Example: Putting It All Together

```python
def process_large_dataset_optimized(data, window_size=100):
    """
    Optimized processing pipeline demonstrating best practices.
    
    Args:
        data: (n_samples, n_features) array
        window_size: rolling window size
    """
    # 1. Use appropriate dtype
    data = data.astype(np.float32)

    # 2. Vectorized centering and scaling (broadcasting)
    mean = data.mean(axis=0, keepdims=True)
    std = data.std(axis=0, keepdims=True)
    std[std == 0] = 1  # avoid division by zero
    normalized = (data - mean) / std

    # 3. Efficient rolling statistics (cumulative sum)
    cumsum = np.cumsum(np.concatenate([
        np.zeros((1, data.shape[1])), normalized
    ], axis=0), axis=0)
    rolling_mean = (cumsum[window_size:] - cumsum[:-window_size]) / window_size

    # 4. Matrix operation with optimal dtype
    cov = (normalized.T @ normalized) / (normalized.shape[0] - 1)
    eigenvalues = np.linalg.eigvalsh(cov.astype(np.float64))  # preserve precision

    # 5. In-place final transformation
    normalized **= 2

    return {
        'normalized': normalized,
        'rolling_mean': rolling_mean,
        'eigenvalues': eigenvalues,
        'memory_mb': normalized.nbytes / 1e6,
    }

# Test with realistic data
rng = np.random.default_rng(42)
large_data = rng.standard_normal((50000, 100))
%timeit -o process_large_dataset_optimized(large_data)
```

---

## Review Questions

1. What is vectorization and why is it faster than explicit Python loops?
2. Explain the three rules of NumPy broadcasting. Give an example where broadcasting fails.
3. How does choosing a smaller dtype improve performance? What are the tradeoffs?
4. Why is `np.concatenate` in a loop slow? How should you build arrays incrementally?
5. What is the difference between `%time` and `%timeit` in Jupyter? Which is more reliable?
6. When would you use Numba instead of vectorized NumPy? Give a concrete example.
7. How can you check whether two arrays share memory? Why does this matter for performance?
8. What is the `out` parameter in ufuncs? When does it help?

---

## Summary

In this module, you learned:

- **Vectorization** is the foundation of NumPy performance — replace explicit loops with array operations
- **Broadcasting** allows operations on different-shaped arrays without memory copies
- **Memory optimization** through dtype selection, in-place operations, and the `out` parameter
- **Efficient array creation**: pre-allocate or collect in lists, never concatenate in loops
- **Timing and benchmarking** with `timeit`, `%timeit`, and custom benchmark functions
- **NumPy vs Python**: vectorized operations are typically 10-100x faster, with matrix operations reaching 1000x+
- **Numba JIT compilation** accelerates Python loops to near-C speeds when vectorization isn't possible
- **Memory profiling** identifies bottlenecks and unexpected copies
- **Best practices checklist** for writing performant NumPy code

You've completed all 10 modules of this NumPy course. You now have a solid foundation in array creation, manipulation, statistics, linear algebra, random simulation, and performance optimization — everything you need for scientific computing, data analysis, and machine learning with Python.

---

## Practice Exercises

**Exercise 1:** Write three versions of a function that computes the sum of squares of the elements in a 2D array: (a) Python double loop, (b) NumPy vectorized, (c) Numba `@njit`. Benchmark all three for a 5000×5000 array.

**Exercise 2:** Given an array of shape (10000, 100), compute the pairwise Euclidean distance matrix using broadcasting. Measure the memory usage. How large can the input be before you run out of memory?

**Exercise 3:** Write a benchmark that compares `np.dot`, `np.matmul`, and the `@` operator for various matrix sizes (100, 500, 1000, 2000). Plot or tabulate the results.

**Exercise 4:** Optimize a moving average function using cumulative sums. Compare the speed against a naive loop and `sliding_window_view.mean(axis=1)` for a 10-million element array with a 100-step window.

**Exercise 5:** Create a function `safe_downcast(arr, target_dtype)` that converts an array to a smaller dtype only if no precision/range is lost. Demonstrate it with float64 data that can and cannot be safely converted to float32.

**Exercise 6:** Use `np.memmap` to compute the column-wise mean and standard deviation of a dataset that is too large to fit in memory (e.g., simulate a 200000×1000 float32 array ≈ 800 MB). Process it in chunks of 10000 rows.

**Exercise 7:** Profile the memory usage of three approaches to centering a 20000×500 float64 array: (a) `X - X.mean(axis=0)`, (b) `X - np.tile(X.mean(axis=0), (X.shape[0], 1))`, (c) a manual loop. Measure both time and peak memory.

**Exercise 8:** Using Numba's `@vectorize`, implement a piecewise function: $f(x) = \sin(x)$ if $x > 0$, $f(x) = \cos(x)$ if $x \leq 0$. Apply it to a 10-million element array and compare with a manually vectorized `np.where` approach.
