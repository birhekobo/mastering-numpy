---
title: "Module 1: Introduction to NumPy"
---

# Module 1: Introduction to NumPy

## Learning Objectives

- [ ] Understand what NumPy is and its role in the Python scientific computing ecosystem
- [ ] Explain why NumPy outperforms native Python lists for numerical operations
- [ ] Install NumPy and set up a working Python/Jupyter environment
- [ ] Create and manipulate basic NumPy arrays using `np.array()`
- [ ] Identify and use basic array properties: `shape`, `dtype`, `size`, `ndim`
- [ ] Build a simple numerical calculator using NumPy arrays

---

## What is NumPy?

NumPy (Numerical Python) is the foundational library for numerical computing in Python. Created by Travis Oliphant in 2005 as a merge of the earlier **Numeric** and **numarray** projects, NumPy provides the **ndarray** — a powerful N-dimensional array object that serves as the cornerstone of the entire PyData ecosystem.

```{admonition} note
:class: note
NumPy is open source (BSD-licensed) and is maintained by a community of developers under the NumPy project governance structure. As of 2025, it remains the most downloaded Python package on PyPI.
```

### The NumPy Ecosystem

NumPy's influence extends across virtually every domain of scientific computing in Python:

| Library | Purpose | Built On NumPy? |
|---|---|---|
| SciPy | Advanced scientific algorithms (optimization, signal processing, linear algebra) | Yes |
| Matplotlib | Publication-quality plotting and visualization | Yes |
| Pandas | Data manipulation and analysis (DataFrames) | Yes |
| scikit-learn | Machine learning algorithms | Yes |
| TensorFlow / PyTorch | Deep learning (tensor computation) | Inspired by ndarray |
| xarray | Labeled N-dimensional arrays (geoscience, climate) | Yes |
| OpenCV | Computer vision (images as arrays) | Yes |
| Rasterio | Geospatial raster data I/O | Yes |

```{admonition} tip
:class: tip
Mastering NumPy unlocks the entire PyData stack. Every serious data scientist, engineer, or researcher using Python must understand NumPy fundamentals.
```

---

## Why NumPy for Scientific Computing?

### Performance Comparison: NumPy vs Python Lists

Native Python lists are flexible containers that can hold any object type — but this flexibility comes at a severe performance cost for numerical operations.

```{admonition} warning
:class: warning
Python lists store **pointers to objects** in memory, not the values themselves. Each element is a full Python object with reference counting, type information, and memory overhead. NumPy arrays store **contiguous blocks of homogeneous values** — this is the key to their speed.
```

**Key Performance Factors:**

| Factor | Python List | NumPy Array |
|---|---|---|
| Memory per element | ~28 bytes (for float) | 8 bytes (float64) |
| Element access | Pointer dereference + object lookup | Direct memory offset |
| Vectorized operations | Loop required (slow) | C-level execution (fast) |
| Data type | Heterogeneous allowed | Homogeneous (single dtype) |

### Speed Benchmark

```python
import numpy as np
import time

# Python list
size = 10_000_000
py_list = list(range(size))

start = time.perf_counter()
py_result = [x ** 2 for x in py_list]
print(f"Python list: {time.perf_counter() - start:.4f} sec")

# NumPy array
np_arr = np.arange(size, dtype=np.float64)

start = time.perf_counter()
np_result = np_arr ** 2
print(f"NumPy array: {time.perf_counter() - start:.4f} sec")
```

Typical output (your hardware may vary):

```
Python list: 1.2374 sec
NumPy array: 0.0189 sec
```

That's a **65x speedup** — achieved with simpler, more readable code. The speed gain grows with array size and operation complexity.

```{admonition} tip
:class: tip
NumPy operations are implemented in C and Fortran. They leverage **SIMD vectorization** (Single Instruction, Multiple Data) and optimized BLAS/LAPACK libraries when available.
```

---

## Installing NumPy

### Prerequisites

- Python 3.9 or later (recommended: Python 3.11+)
- pip (Python package installer)
- Optional: conda or mamba (for environment management)

### Installation Methods

```{tab} pip
```bash
pip install numpy
```

For a specific version:
```bash
pip install numpy==1.26.4
```
```

```{tab} conda
```bash
conda install numpy
```

Or with conda-forge (recommended for scientific stack):
```bash
conda install -c conda-forge numpy
```
```

```{tab} mamba
```bash
mamba install numpy
```
```

Verify installation:

```python
import numpy as np
print(np.__version__)
```

### Setting Up Jupyter

```bash
pip install jupyterlab notebook
jupyter lab
```

```{admonition} note
:class: note
We recommend using **Jupyter Lab** for interactive development throughout this course. It provides an integrated environment for code, markdown, and visualization.
```

---

## Creating Your First NumPy Array

### The `np.array()` Function

The most direct way to create a NumPy array is from a Python list (or list of lists):

```python
import numpy as np

# 1D array from a list
arr_1d = np.array([1, 2, 3, 4, 5])
print(arr_1d)          # [1 2 3 4 5]
print(type(arr_1d))    # <class 'numpy.ndarray'>

# 2D array from nested lists
arr_2d = np.array([[1, 2, 3],
                    [4, 5, 6]])
print(arr_2d)
# [[1 2 3]
#  [4 5 6]]

# 3D array
arr_3d = np.array([[[1, 2], [3, 4]],
                    [[5, 6], [7, 8]]])
print(arr_3d.shape)    # (2, 2, 2)
```

```{admonition} warning
:class: warning
All elements in a NumPy array must have the **same data type**. If you pass mixed types (e.g., `[1, 2, 3.5]`), NumPy will **upcast** to the type that can represent all values — typically `float64`.
```

### Basic Array Properties

Every NumPy array has several key attributes that describe its structure:

| Attribute | Description | Example Output |
|---|---|---|
| `ndarray.shape` | Tuple of dimension sizes | `(3, 4)` for 3x4 matrix |
| `ndarray.ndim` | Number of dimensions (axes) | `2` |
| `ndarray.size` | Total number of elements | `12` |
| `ndarray.dtype` | Data type of elements | `dtype('int64')` |
| `ndarray.itemsize` | Bytes per element | `8` |
| `ndarray.nbytes` | Total bytes consumed | `96` |

```python
import numpy as np

arr = np.array([[1, 2, 3, 4],
                 [5, 6, 7, 8],
                 [9, 10, 11, 12]])

print(f"Shape:     {arr.shape}")       # (3, 4)
print(f"Dimensions:{arr.ndim}")        # 2
print(f"Size:      {arr.size}")        # 12
print(f"Data type: {arr.dtype}")       # int64
print(f"Item size: {arr.itemsize}")    # 8
print(f"Total bytes: {arr.nbytes}")    # 96
```

---

## NumPy Memory Efficiency — Under the Hood

Understanding NumPy's memory model is crucial for writing efficient code.

### Contiguous Memory Layout

```
Python List:                    NumPy Array:
┌──────────────┐                ┌──────────────┐
│ ptr → obj 1  │                │ value 1      │
├──────────────┤                ├──────────────┤
│ ptr → obj 2  │                │ value 2      │
├──────────────┤                ├──────────────┤
│ ptr → obj 3  │                │ value 3      │
├──────────────┤                ├──────────────┤
│ ptr → obj 4  │                │ value 4      │
└──────────────┘                └──────────────┘
   (scattered)                    (contiguous)
```

The contiguous layout means:
- **Faster iteration**: sequential memory access leverages CPU cache (principle of locality)
- **Lower memory overhead**: no per-object metadata (type, refcount, etc.)
- **Vectorized operations**: SIMD instructions process multiple values in one CPU instruction

### Memory Comparison

```python
import sys
import numpy as np

# Python list of 1 million floats
py_list = [0.0] * 1_000_000
list_size = sys.getsizeof(py_list)
# Each float is ~24 bytes, plus list overhead
total_py = list_size + 1_000_000 * sys.getsizeof(0.0)
print(f"Python list memory: ~{total_py / 1e6:.1f} MB")

# NumPy array of 1 million floats
np_arr = np.zeros(1_000_000, dtype=np.float64)
print(f"NumPy array memory: {np_arr.nbytes / 1e6:.1f} MB")
```

Output:

```
Python list memory: ~28.1 MB
NumPy array memory: 8.0 MB
```

A **3.5x memory reduction** — and the gap widens for larger datasets.

---

## Mini Project: Numerical Calculator Using Arrays

Let's apply what we've learned by building a simple numerical calculator that operates on entire arrays at once.

```python
import numpy as np

class ArrayCalculator:
    """A simple calculator operating on NumPy arrays."""

    def __init__(self, name="NumPy Calculator"):
        self.name = name
        self.history = []

    def operate(self, a, b, operation):
        """Perform element-wise operations on two arrays."""
        operations = {
            'add': np.add,
            'subtract': np.subtract,
            'multiply': np.multiply,
            'divide': np.divide,
            'power': np.power,
            'mod': np.mod,
        }

        if operation not in operations:
            raise ValueError(f"Unsupported operation. Choose from {list(operations.keys())}")

        result = operations[operation](a, b)

        self.history.append({
            'shape_a': np.shape(a),
            'shape_b': np.shape(b),
            'operation': operation,
            'result_shape': np.shape(result)
        })

        return result

    def show_history(self):
        """Display calculation history."""
        if not self.history:
            print("No calculations yet.")
            return
        for i, entry in enumerate(self.history, 1):
            print(f"{i}. {entry['shape_a']} {entry['operation']} "
                  f"{entry['shape_b']} → {entry['result_shape']}")

    def describe_array(self, arr):
        """Print descriptive statistics of an array."""
        return {
            'shape': arr.shape,
            'dimensions': arr.ndim,
            'elements': arr.size,
            'dtype': arr.dtype,
            'min': np.min(arr),
            'max': np.max(arr),
            'mean': np.mean(arr),
            'std': np.std(arr),
        }


# --- Usage Example ---
calc = ArrayCalculator()

# Create sample data
temperatures_c = np.array([15, 22, 30, 8, 12, 25, 19])
adjustment = np.full_like(temperatures_c, 2)  # +2°C adjustment

# Convert to Fahrenheit
fahrenheit = calc.operate(temperatures_c, 32, 'add')
fahrenheit = calc.operate(fahrenheit, 9/5, 'multiply')

print("Temperatures in °F:", fahrenheit)
print(calc.describe_array(temperatures_c))
calc.show_history()
```

```{admonition} tip
:class: tip
Notice how we applied mathematical operations to **entire arrays at once** — no loops needed. This is the essence of **vectorization**: write code that operates on whole arrays, not individual elements.
```

---

## Common Mistakes

### Mistake 1: Confusing Python Lists with Arrays

```python
# WRONG - list multiplication repeats elements
bad = [1, 2, 3] * 3      # [1, 2, 3, 1, 2, 3, 1, 2, 3]

# RIGHT - array multiplication does element-wise math
good = np.array([1, 2, 3]) * 3  # [3, 6, 9]
```

### Mistake 2: Forgetting to Import NumPy

```python
# WRONG - NameError: name 'np' is not defined
arr = np.array([1, 2, 3])

# RIGHT
import numpy as np
arr = np.array([1, 2, 3])
```

### Mistake 3: Assuming Array Operations Modify in Place

```python
arr = np.array([1, 2, 3])

# WRONG - this creates a new array, doesn't modify arr
arr + 5
print(arr)  # [1 2 3] — unchanged!

# RIGHT - assign the result back
arr = arr + 5
print(arr)  # [6 7 8]
```

### Mistake 4: Using Python Loops Instead of Vectorization

```python
# SLOW - Python-level loop
result = np.zeros(1000)
for i in range(1000):
    result[i] = i ** 2

# FAST - vectorized
result = np.arange(1000) ** 2
```

---

## Performance Tips

1. **Vectorize everything.** If you're writing a loop over array elements, there's almost certainly a faster NumPy way.

2. **Choose the right dtype.** Using `float32` instead of `float64` halves memory and can speed up operations (especially on GPUs). Use `float16` for memory-bound deep learning.

3. **Avoid repeated concatenation.** Building arrays by repeatedly calling `np.append()` or `np.concatenate()` in a loop creates many intermediate copies. Pre-allocate with `np.empty()` or use a list then convert.

4. **Use `out` parameter.** For in-place operations, pass an existing array to the `out` parameter to avoid allocation:

```python
result = np.empty_like(a)
np.multiply(a, b, out=result)  # reuses result's memory
```

5. **Profile before optimizing.** Use `%timeit` in Jupyter to identify bottlenecks before spending time on micro-optimizations.

---

## Review Questions

1. What is the fundamental difference between a Python list and a NumPy array in terms of memory layout?
2. Why can NumPy operations be 10–100x faster than equivalent Python list operations?
3. What are `shape`, `dtype`, `ndim`, and `size`? Give an example for a 3×4 array.
4. What happens when you create an array from mixed types like `[1, 2, 3.14]`?
5. Name three libraries in the PyData ecosystem that depend on NumPy.

---

## Summary

In this module, you learned:

- **NumPy** is the foundational library for numerical computing in Python, providing the N-dimensional array (`ndarray`)
- NumPy arrays offer **dramatic performance advantages** over Python lists due to contiguous memory layout, homogeneous data types, and C-level vectorized operations
- Installing NumPy is straightforward with `pip`, `conda`, or `mamba`
- The `np.array()` function creates arrays from list-like inputs
- Every array has key properties: `shape`, `ndim`, `size`, `dtype`, `itemsize`, `nbytes`
- **Vectorization** — operating on entire arrays without loops — is the core paradigm of NumPy programming

In the next module, we'll dive deeper into the ndarray object, explore different data types, and understand memory layout in detail.

---

## Practice Exercises

**Exercise 1:** Create the following arrays using `np.array()`:

```
a) [10, 20, 30, 40, 50]           # 1D integer array
b) [[1, 2], [3, 4], [5, 6]]      # 3×2 matrix
c) [[[1], [2]], [[3], [4]]]       # 2×2×1 array
```

**Exercise 2:** For each array above, print its `shape`, `ndim`, `size`, and `dtype`.

**Exercise 3:** Create two arrays of 1,000,000 elements each: one with a Python list and one with `np.arange()`. Time how long it takes to square every element using both approaches. Record the speedup factor.

**Exercise 4:** Write a function that takes two 1D arrays and returns their element-wise sum, difference, product, and quotient as a 2D array where each row is one operation's result.

**Exercise 5:** Create an array of 10 evenly spaced numbers between 0 and 1 (inclusive). Then compute and print: the mean, standard deviation, minimum, and maximum — without using any loops.
