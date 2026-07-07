#import "../macros.typ": code-block

== Vectorization
Use NumPy operations instead of Python loops:
```python
# Slow Python loop
result = [x**2 for x in range(1_000_000)]

# Fast vectorized
result = np.arange(1_000_000)**2
```

== Memory Layout
- *C-contiguous*: row-major (default) — fast for row operations
- *Fortran-contiguous*: column-major — fast for column operations

== Broadcasting vs Tiling
Broadcasting avoids copying:
```python
# Fast — no copy
arr + row_vector

# Slow — copies data
arr + np.tile(row_vector, (arr.shape[0], 1))
```

== Einstein Summation (einsum)
```python
np.einsum('ij,jk->ik', A, B)        # matrix multiply
np.einsum('ij->j', A)                # column sum
np.einsum('ii->i', A)                # diagonal
```

== Stride Tricks
```python
np.lib.stride_tricks.sliding_window_view(arr, 4)
```

== In-Place Operations
Use the `out` parameter to avoid allocation:
```python
np.add(arr1, arr2, out=arr1)    # arr1 += arr2
```

== Profiling
```python
%timeit np.sum(arr)     # in IPython
# or
import time
start = time.perf_counter()
result = np.sum(arr)
print(f"Time: {time.perf_counter() - start:.4f}s")
```
