---
title: "Module 2: NumPy Arrays in Depth"
---

# Module 2: NumPy Arrays in Depth

## Learning Objectives

- [ ] Understand the ndarray object: its structure, memory model, and design philosophy
- [ ] Create and reason about 1D, 2D, and 3D arrays
- [ ] Use all key array attributes: `shape`, `ndim`, `size`, `dtype`, `itemsize`, `nbytes`, `strides`
- [ ] Differentiate between NumPy's numeric data types and choose appropriate ones
- [ ] Understand C (row-major) vs Fortran (column-major) memory layout
- [ ] Convert between data types using `astype()`
- [ ] Build matrices and explore array dimensions interactively

---

## The ndarray Object

The **ndarray** (N-dimensional array) is the core data structure of NumPy. It is a **homogeneous, multidimensional array** of fixed-size elements.

### What Makes ndarray Special?

```{admonition} note
:class: note
The ndarray is not just a "better list" — it is a **typed memory block** with metadata describing its shape, stride pattern, and data type. This design enables zero-copy views, strided access, and C/Fortran interop.
```

Conceptually, an ndarray consists of:

1. **A pointer to data** — a raw block of memory (a contiguous segment of RAM)
2. **Data type (dtype)** — describes how to interpret each element (e.g., 4-byte signed integer)
3. **Shape (shape)** — a tuple of integers specifying the size along each dimension
4. **Strides (strides)** — a tuple of integers specifying the number of bytes to skip to move to the next element along each axis

```
┌─────────────────────────────────────────────────────┐
│                   ndarray                           │
├─────────────────────────────────────────────────────┤
│  data (void*): ───────┐                            │
│                        │                            │
│  dtype: float64       │                            │
│  shape: (3, 4)       │                            │
│  strides: (32, 8)    │                            │
│  flags: C_CONTIGUOUS │                            │
└──────────────────────│──────────────────────────────┘
                       ▼
        ┌────┬────┬────┬────┐
        │ 0  │ 1  │ 2  │ 3  │
        ├────┼────┼────┼────┤
        │ 4  │ 5  │ 6  │ 7  │
        ├────┼────┼────┼────┤
        │ 8  │ 9  │10  │11  │
        └────┴────┴────┴────┘
```

```{admonition} tip
:class: tip
Understanding strides is the key to understanding advanced slicing, transpose, and broadcasting. Most NumPy users never explicitly set strides, but knowing they exist helps debug memory issues and optimize performance.
```

---

## 1D, 2D, and 3D Arrays

### 1D Arrays (Vectors)

A one-dimensional array is a simple sequence of values — analogous to a mathematical vector.

```python
import numpy as np

# 1D array with shape (5,)
vector = np.array([10, 20, 30, 40, 50])
print(f"1D array:      {vector}")
print(f"Shape:         {vector.shape}")     # (5,)
print(f"Dimensions:    {vector.ndim}")      # 1
print(f"Size:          {vector.size}")      # 5
print(f"Strides:       {vector.strides}")   # (8,) for float64

# Indexing returns a scalar
print(vector[2])  # 30

# Slicing returns a 1D sub-array
print(vector[1:4])  # [20 30 40]
```

### 2D Arrays (Matrices)

A two-dimensional array is a collection of rows and columns — a matrix.

```python
# 2D array with shape (3, 4)
matrix = np.array([[1,  2,  3,  4],
                    [5,  6,  7,  8],
                    [9, 10, 11, 12]])
print(f"2D array:      \n{matrix}")
print(f"Shape:         {matrix.shape}")      # (3, 4)
print(f"Dimensions:    {matrix.ndim}")       # 2
print(f"Size:          {matrix.size}")       # 12
print(f"Strides:       {matrix.strides}")    # (32, 8) for float64

# Indexing: array[row, col]
print(matrix[1, 2])      # 7
print(matrix[0, :])      # Row 0: [1 2 3 4]
print(matrix[:, 1])      # Column 1: [2 6 10]
```

```{admonition} warning
:class: warning
Note the indexing syntax: `array[row, column]`, not `array[row][column]`. While the latter works (Python's `__getitem__` chaining), it is slower and less idiomatic. Always use comma-separated indices.
```

### 3D Arrays (Tensors)

A three-dimensional array can represent color images (height × width × channels), volumes (height × width × depth), or batches of matrices.

```python
# 3D array with shape (2, 3, 4) — 2 matrices of size 3×4
tensor_3d = np.array([[[1,  2,  3,  4],
                        [5,  6,  7,  8],
                        [9, 10, 11, 12]],

                       [[13, 14, 15, 16],
                        [17, 18, 19, 20],
                        [21, 22, 23, 24]]])

print(f"3D array shape: {tensor_3d.shape}")    # (2, 3, 4)
print(f"Dimensions:     {tensor_3d.ndim}")     # 3
print(f"Strides:        {tensor_3d.strides}")  # (96, 32, 8)

# Indexing along all three axes
print(tensor_3d[0, 1, 2])   # 7
print(tensor_3d[1, :, :])   # Second 3×4 matrix
print(tensor_3d[:, 0, :])   # First row of each matrix
```

### Visualizing Dimensions

```
1D: [10, 20, 30, 40]
     shape = (4,)

2D: [[1, 2, 3],
     [4, 5, 6]]
     shape = (2, 3)

3D: [[[1, 2], [3, 4]],
     [[5, 6], [7, 8]]]
     shape = (2, 2, 2)
```

```{admonition} tip
:class: tip
Read shapes from **outermost to innermost**: `shape[0]` is the outermost dimension (number of "blocks"), `shape[-1]` is the innermost (elements within the deepest nested list).
```

---

## Array Attributes in Detail

| Attribute | Description | Example (3×4 float64) | Access |
|---|---|---|---|
| `shape` | Tuple of axis lengths | `(3, 4)` | `arr.shape` |
| `ndim` | Number of axes | `2` | `arr.ndim` |
| `size` | Total elements (product of shape) | `12` | `arr.size` |
| `dtype` | Element data type | `dtype('float64')` | `arr.dtype` |
| `itemsize` | Bytes per element | `8` | `arr.itemsize` |
| `nbytes` | Total memory consumed | `96` | `arr.nbytes` |
| `strides` | Bytes to advance per axis | `(32, 8)` | `arr.strides` |
| `flags` | Memory layout properties | (see below) | `arr.flags` |

### Exploring Attributes Interactively

```python
import numpy as np

# Create arrays of different shapes and dtypes
arrays = {
    "int8 (4×4)":    np.ones((4, 4), dtype=np.int8),
    "float64 (4×4)": np.ones((4, 4), dtype=np.float64),
    "complex128":    np.ones((4, 4), dtype=np.complex128),
    "bool":          np.ones((4, 4), dtype=bool),
}

for name, arr in arrays.items():
    print(f"{name:20s} | dtype={str(arr.dtype):12s} | "
          f"itemsize={arr.itemsize:2d} | nbytes={arr.nbytes:4d} | "
          f"strides={arr.strides}")
```

```
int8 (4×4)           | dtype=int8         | itemsize= 1 | nbytes=  16 | strides=(4, 1)
float64 (4×4)        | dtype=float64      | itemsize= 8 | nbytes= 128 | strides=(32, 8)
complex128 (4×4)     | dtype=complex128   | itemsize=16 | nbytes= 256 | strides=(64, 16)
bool                 | dtype=bool         | itemsize= 1 | nbytes=  16 | strides=(4, 1)
```

Notice how `strides` scales with `itemsize`: for a `(4,4)` C-contiguous array, `strides = (4 * itemsize, itemsize)`.

### The `flags` Attribute

```python
arr = np.ones((3, 4))
print(arr.flags)
```

```
  C_CONTIGUOUS : True    # Row-major (C) order
  F_CONTIGUOUS : False   # Not column-major
  OWNDATA      : True    # Owns its memory
  WRITEABLE    : True    # Can be modified
  ALIGNED      : True    # Data is memory-aligned
  WRITEBACKIFCOPY : False
```

---

## Data Types (dtype)

NumPy provides a rich set of data types, each with a fixed memory footprint.

### Integer Types

| dtype | Bytes | Min Value | Max Value |
|---|---|---|---|
| `int8` | 1 | -128 | 127 |
| `int16` | 2 | -32,768 | 32,767 |
| `int32` | 4 | -2,147,483,648 | 2,147,483,647 |
| `int64` | 8 | -9,223,372,036,854,775,808 | 9,223,372,036,854,775,807 |
| `uint8` | 1 | 0 | 255 |
| `uint16` | 2 | 0 | 65,535 |
| `uint32` | 4 | 0 | 4,294,967,295 |
| `uint64` | 8 | 0 | 18,446,744,073,709,551,615 |

### Floating-Point Types

| dtype | Bytes | Precision (mantissa bits) | Approximate Decimal Digits |
|---|---|---|---|
| `float16` (half) | 2 | 10 | ~3.3 |
| `float32` (single) | 4 | 23 | ~7.2 |
| `float64` (double) | 8 | 52 | ~15.9 |

```{admonition} warning
:class: warning
`float16` has very limited precision and range. Use it only for specialized applications like GPU computing or storage of large arrays where approximate values are acceptable.
```

### Complex Types

| dtype | Bytes | Real/Imag Components |
|---|---|---|
| `complex64` | 8 | 2 × float32 |
| `complex128` | 16 | 2 × float64 |
| `complex256` | 32 | 2 × float128 (platform-dependent) |

### Other Types

| dtype | Description |
|---|---|
| `bool` | Boolean (True/False), 1 byte |
| `object` | Python object references (slow, like a list) |
| `string_` | Fixed-length string (e.g., `np.dtype('S10')` for 10 chars) |
| `unicode_` | Fixed-length Unicode (e.g., `np.dtype('U10')`) |

### Choosing the Right dtype

```python
# Use int8 for small integer data (saves memory)
small_ints = np.array([1, 2, 3], dtype=np.int8)

# Use float32 when precision is not critical (ML inference)
approx = np.array([3.14159], dtype=np.float32)

# Use float64 (default) for general scientific computing
precise = np.array([3.141592653589793], dtype=np.float64)

# Use complex128 for frequency-domain operations
signal = np.array([1+2j, 3+4j], dtype=np.complex128)
```

```{admonition} tip
:class: tip
Always specify `dtype` explicitly when creating arrays for production code. The default (`float64` for floating-point input) is safe but not always optimal.
```

---

## Memory Layout: C Order vs Fortran Order

### Row-Major (C Order)

In C order (default), the **last axis index changes fastest** — elements along a row are contiguous in memory.

```python
arr_c = np.array([[1, 2, 3],
                   [4, 5, 6]], order='C')

# Memory layout: 1, 2, 3, 4, 5, 6
print(arr_c.flags.c_contiguous)   # True
print(arr_c.flags.f_contiguous)   # False
```

### Column-Major (Fortran Order)

In Fortran order, the **first axis index changes fastest** — elements along a column are contiguous.

```python
arr_f = np.array([[1, 2, 3],
                   [4, 5, 6]], order='F')

# Memory layout: 1, 4, 2, 5, 3, 6
print(arr_f.flags.f_contiguous)   # True
print(arr_f.flags.c_contiguous)   # False
```

### Visual Memory Layout

For a 3×4 array:

```
C order (row-major):      Fortran order (column-major):
┌───┬───┬───┬───┐       ┌───┬───┬───┬───┐
│ 0 │ 1 │ 2 │ 3 │       │ 0 │ 3 │ 6 │ 9 │
├───┼───┼───┼───┤       ├───┼───┼───┼───┤
│ 4 │ 5 │ 6 │ 7 │       │ 1 │ 4 │ 7 │10 │
├───┼───┼───┼───┤       ├───┼───┼───┼───┤
│ 8 │ 9 │10 │11 │       │ 2 │ 5 │ 8 │11 │
└───┴───┴───┴───┘       └───┴───┴───┴───┘
Memory: 0 1 2 3 4 5...  Memory: 0 1 2 3 4 5...
```

### When Does Order Matter?

```{admonition} note
:class: note
- Use C order for **general NumPy operations** — it is the default and works best with most algorithms.
- Use Fortran order when **interfacing with Fortran libraries** (BLAS, LAPACK, SciPy) or when iterating column-by-column.
- The performance difference can be **10–100x** if you frequently access an array in a way that does not match its memory layout.
```

```python
import numpy as np
import time

# Large array
n = 5000
arr_c = np.ones((n, n), order='C')
arr_f = np.ones((n, n), order='F')

# Sum along rows (contiguous in C order)
start = time.perf_counter()
arr_c.sum(axis=1)
print(f"C order, row sum: {time.perf_counter() - start:.4f}s")

start = time.perf_counter()
arr_f.sum(axis=1)
print(f"F order, row sum: {time.perf_counter() - start:.4f}s")

# Sum along columns (contiguous in F order)
start = time.perf_counter()
arr_c.sum(axis=0)
print(f"C order, col sum: {time.perf_counter() - start:.4f}s")

start = time.perf_counter()
arr_f.sum(axis=0)
print(f"F order, col sum: {time.perf_counter() - start:.4f}s")
```

---

## Changing Data Types with `astype()`

The `astype()` method creates a **new array** with a specified dtype:

```python
arr = np.array([1.5, 2.7, 3.9])
print(arr.dtype)  # float64

# Convert to int32 (truncates decimal part)
arr_int = arr.astype(np.int32)
print(arr_int)     # [1 2 3]
print(arr_int.dtype)  # int32

# Convert to float16 (reduces precision)
arr_half = arr.astype(np.float16)
print(arr_half)    # [1.5 2.7 3.9]

# Convert to uint8 (clamping possible!)
arr_uint = arr.astype(np.uint8)
print(arr_uint)    # [1 2 3]
```

```{admonition} danger
:class: danger
`astype()` **never modifies in place** — it returns a new array. If the source array's data cannot be represented in the target type, values will be **truncated** (float to int), **saturated** (out-of-range), or **overflowed** (integer wrapping). Always check your data range before downcasting.
```

### Safe Casting Strategies

```python
def safe_downcast(arr, target_dtype):
    """Downcast with range checking."""
    target_info = np.iinfo(target_dtype) if np.issubdtype(target_dtype, np.integer) else np.finfo(target_dtype)
    vmin, vmax = arr.min(), arr.max()

    if vmin < target_info.min or vmax > target_info.max:
        print(f"Warning: data range [{vmin}, {vmax}] exceeds "
              f"target range [{target_info.min}, {target_info.max}]")

    return arr.astype(target_dtype)
```

---

## Practice: Building Matrices and Exploring Dimensions

### Building Common Matrices

```python
import numpy as np

def build_matrices():
    """Build and describe several common matrix types."""

    matrices = {
        "Row vector (1×5)": np.array([[1, 2, 3, 4, 5]]),
        "Column vector (5×1)": np.array([[1], [2], [3], [4], [5]]),
        "Zero matrix (3×3)": np.zeros((3, 3)),
        "Identity (4×4)": np.eye(4),
        "Diagonal (3×3)": np.diag([10, 20, 30]),
        "Upper triangular (4×4)": np.triu(np.ones((4, 4), dtype=int)),
        "Lower triangular (4×4)": np.tril(np.ones((4, 4), dtype=int)),
        "Checkerboard (4×4)": np.indices((4, 4)).sum(axis=0) % 2,
    }

    for name, mat in matrices.items():
        print(f"\n{name}:")
        print(f"  Shape: {mat.shape}, ndim: {mat.ndim}, dtype: {mat.dtype}")
        print(mat)

build_matrices()
```

### Dimension Exploration Tool

```python
def explore_array(arr):
    """Interactive-style exploration of an array's properties."""

    print("=" * 50)
    print("ARRAY EXPLORATION REPORT")
    print("=" * 50)

    print(f"\n📐 Geometry:")
    print(f"  Shape:       {arr.shape}")
    print(f"  Dimensions:  {arr.ndim}")
    print(f"  Size:        {arr.size}")
    print(f"  Length:      {len(arr)}")  # first dimension size

    print(f"\n💾 Memory:")
    print(f"  dtype:       {arr.dtype}")
    print(f"  itemsize:    {arr.itemsize} bytes")
    print(f"  nbytes:      {arr.nbytes} bytes ({arr.nbytes / 1024:.2f} KB)")
    print(f"  strides:     {arr.strides}")
    print(f"  C contiguous: {arr.flags.c_contiguous}")
    print(f"  F contiguous: {arr.flags.f_contiguous}")

    print(f"\n📊 Statistics:")
    print(f"  min:         {arr.min():.4f}")
    print(f"  max:         {arr.max():.4f}")
    print(f"  mean:        {arr.mean():.4f}")
    print(f"  std:         {arr.std():.4f}")

    print(f"\n🔬 First 3 elements: {arr.ravel()[:3]}...")
    print(f"   Last 3 elements:  ...{arr.ravel()[-3:]}")
    print("=" * 50)


# Example usage
sample = np.random.randn(4, 6, 3)  # 4×6×3 tensor
explore_array(sample)
```

---

## Common Mistakes

### Mistake 1: Confusing `len()` with `size`

```python
arr = np.array([[1, 2, 3], [4, 5, 6]])

print(len(arr))   # 2 — first dimension only!
print(arr.size)   # 6 — total elements
print(arr.shape)  # (2, 3)
```

### Mistake 2: Using Wrong dtype and Getting Silent Overflow

```python
# Overflow — values wrap around
x = np.array([200, 250], dtype=np.uint8)
print(x + 100)  # [44 94] — wrapped around! (200+100=300 → 300-256=44)
```

### Mistake 3: Assuming C Order Everywhere

```python
# When loading data from Fortran-generated files (common in geosciences)
data_c_order = np.fromfile('data.bin', dtype=np.float32).reshape((100, 100))
# This is C order by default

# If the file was written in Fortran order, this is WRONG!
data_f_order = np.fromfile('data.bin', dtype=np.float32).reshape((100, 100), order='F')
```

### Mistake 4: Ignoring Strides for Performance

```python
# SLOW — accessing a large Fortran-order array row-by-row
arr_f = np.ones((5000, 5000), order='F')
for i in range(5000):
    row_sum = arr_f[i, :].sum()  # Non-contiguous access, cache misses!

# FAST — transposing makes rows contiguous
for i in range(5000):
    row_sum = arr_f[:, i].sum()  # Now accessing contiguous columns
```

---

## Performance Tips

1. **Match iteration to memory layout.** Access arrays along the contiguous axis (C order → row-wise, F order → column-wise).

2. **Use `np.frombuffer()` and `np.ndarray()` for zero-copy views** into existing memory (e.g., from files or other libraries).

3. **Downcast integers and floats** when precision requirements allow. Going from `float64` to `float32` cuts memory and bandwidth in half.

4. **Use `order='F'` for operations with column-major algorithms** (e.g., calling BLAS column-oriented routines in SciPy).

5. **Prefer `np.empty()` over `np.zeros()`** when you will immediately overwrite all values — you avoid the cost of zero-initialization.

---

## Review Questions

1. What are the four components of an ndarray object?
2. Explain the difference between C order and Fortran order memory layout.
3. What happens if you assign a floating-point value to an integer array? Show an example.
4. List four integer dtypes and their memory footprints.
5. What does `arr.strides` represent? Give an example for a (3, 4) float64 array in C order.

---

## Summary

In this module, you learned:

- The **ndarray** is a typed, strided memory block with shape, dtype, and strides metadata
- Arrays can have **1, 2, 3, or more dimensions**, each with a specific meaning
- Key attributes — `shape`, `ndim`, `size`, `dtype`, `itemsize`, `nbytes`, `strides` — define an array's geometry and memory footprint
- NumPy provides a **rich set of data types** from `int8` to `complex256`, each with a fixed byte size
- **Memory layout** (C vs Fortran order) determines element ordering in memory and can significantly affect performance
- `astype()` converts between data types but **returns a new array**; watch for overflow and truncation
- Matching access patterns to memory layout can yield **10–100x performance improvements**

In the next module, we'll explore the many ways to create arrays — from `zeros()` and `ones()` to `arange()`, `linspace()`, and random distributions.

---

## Practice Exercises

**Exercise 1:** Create a 5×3 float64 array. Print every attribute (`shape`, `ndim`, `size`, `dtype`, `itemsize`, `nbytes`, `strides`, `flags`).

**Exercise 2:** Create the following arrays explicitly with `order='C'` and `order='F'`. Verify the order with `flags.c_contiguous` and `flags.f_contiguous`:

```
a) np.ones((4, 6))
b) np.full((3, 5), 7)
c) np.array([[1,2],[3,4]])
```

**Exercise 3:** Create an array of 1000 values drawn from a standard normal distribution (`np.random.randn(1000)`). Convert it to `float16` and `float32`. Compare the memory usage (`nbytes`) of all three.

**Exercise 4:** Write a function `matrix_builder(rows, cols)` that returns a matrix where the value at position `(i, j)` is `i * cols + j`. Print the matrix and its strides for `rows=4, cols=6`.

**Exercise 5:** Create a 10000×10000 random float64 array. Time how long it takes to sum all elements along axis=0 vs axis=1. Explain the timing difference based on memory layout.
