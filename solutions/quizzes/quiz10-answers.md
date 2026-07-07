# Quiz 10: Performance Optimization — Answer Key

**1. What is vectorization in NumPy?**
**Answer: A) Applying operations to entire arrays without explicit Python loops**
Vectorization uses compiled C loops instead of Python loops for speed.

**2. True or False: NumPy vectorized operations are slower than Python loops.**
**Answer: False**
Vectorized operations are significantly faster because they run in C.

**3. Fill in the blank: `import ___  # JIT compiler for NumPy`**
**Answer: numba**
Numba accelerates NumPy operations with JIT compilation.

**4. What does memory layout (C vs Fortran) affect?**
**Answer: A) Speed of operations due to cache locality**
Accessing memory in stride order maximizes cache efficiency.

**5. True or False: `np.einsum()` provides Einstein summation notation.**
**Answer: True**
`np.einsum()` enables compact expression of complex array operations.

**6. Fill in the blank: `arr = np.___(arr)  # contiguous copy`**
**Answer: ascontiguousarray**
`np.ascontiguousarray()` ensures C-contiguous memory layout.

**7. Which tool profiles NumPy code?**
**Answer: A) `%timeit` in IPython**
`%timeit` measures execution time of small code snippets.

**8. True or False: Out-of-core techniques handle data larger than RAM.**
**Answer: True**
Techniques like memory mapping and chunked processing enable working with large datasets.

**9. Fill in the blank: `np.add(arr1, arr2, ___=arr1)  # in-place`**
**Answer: out**
The `out` parameter stores the result in a pre-existing array, avoiding allocation.

**10. What is the benefit of `np.ndarray.view()`?**
**Answer: A) Creates a new array with different dtype without copying data**
Views reinterpret the same memory as a different type without copying.
