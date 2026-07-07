# Quiz 10: Performance Optimization

**Module 10** | 10 Questions

---

**1. What is vectorization in NumPy?**

A) Applying operations to entire arrays without explicit Python loops  
B) Creating vectors from scalars  
C) Converting arrays to vector graphics  
D) Transposing arrays into vectors

---

**2. True or False: NumPy vectorized operations are typically slower than equivalent Python for-loops.**

---

**3. Fill in the blank:**

```python
# Which JIT compiler can accelerate NumPy operations?
import ___
```

---

**4. What does memory layout order (C-contiguous vs Fortran-contiguous) affect?**

A) The speed of array operations due to cache locality  
B) The data type of array elements  
C) The shape of the array  
D) The number of dimensions

---

**5. True or False: `np.einsum()` provides a compact Einstein summation notation for complex array operations.**

---

**6. Fill in the blank:**

```python
arr = np.___(arr)   # creates a contiguous copy of the array
```

---

**7. Which tool is commonly used to profile NumPy code?**

A) `%timeit` in IPython  
B) `np.profile()`  
C) `np.benchmark()`  
D) `np.timer()`

---

**8. True or False: Out-of-core computing techniques allow working with datasets larger than available RAM.**

---

**9. Fill in the blank:**

```python
# The ___ parameter in many ufuncs allows in-place operations
np.add(arr1, arr2, ___=arr1)
```

---

**10. What is the benefit of using `np.ndarray.view()`?**

A) It creates a new array with different dtype without copying data  
B) It creates a deep copy of the array  
C) It visualizes the array as an image  
D) It transposes the array in-place

---

```{admonition} Tip
:class: tip

**Answer Key**
1. A  2. False  3. numba  4. A  5. True  6. ascontiguousarray  7. A  8. True  9. out  10. A
```
