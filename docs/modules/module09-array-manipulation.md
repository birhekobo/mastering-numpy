---
title: "Module 9: Array Manipulation"
---

# Module 9: Array Manipulation

## Learning Objectives

- [ ] Reshape arrays with `reshape` and `resize`, understanding the difference
- [ ] Flatten and ravel arrays, distinguishing between copy and view
- [ ] Transpose arrays using `.T` and `.transpose()`
- [ ] Concatenate arrays with `concatenate`, `hstack`, `vstack`, `dstack`
- [ ] Stack arrays with `stack`, `column_stack`, `row_stack`
- [ ] Split arrays using `split`, `hsplit`, `vsplit`, `dsplit`
- [ ] Append, insert, and delete elements with `np.append`, `np.insert`, `np.delete`
- [ ] Sort arrays with `sort`, `argsort`, and `lexsort`
- [ ] Find unique elements and perform set operations
- [ ] Create rolling and sliding window views with `sliding_window_view`

---

## Introduction to Array Manipulation

NumPy provides a rich set of functions for changing the shape, size, and structure of arrays. These operations are **memory-efficient** — many return views rather than copies — and are essential for data preprocessing, feature engineering, and feeding data into machine learning models.

```{admonition} note
:class: note
Understanding which operations return **views** (no data copy) vs **copies** (new memory allocation) is critical for both performance and correctness. Modifying a view modifies the original array!
```

```python
import numpy as np
```

---

## Reshape and Resize

### `reshape` — Change Shape Without Changing Data

`reshape` returns a **view** (if possible) with a new shape, preserving the total number of elements:

```python
arr = np.arange(12)
print(f"Original: {arr}, shape: {arr.shape}")

# Reshape to 3×4
reshaped = arr.reshape(3, 4)
print(f"Reshaped (3,4):\n{reshaped}")

# Reshape to 2×2×3
reshaped_3d = arr.reshape(2, 2, 3)
print(f"Reshaped (2,2,3):\n{reshaped_3d}")

# Using -1 (infer dimension)
auto_reshaped = arr.reshape(2, -1)
print(f"Reshaped (2, -1) = (2, 6):\n{auto_reshaped}")
```

```{admonition} tip
:class: tip
Use `-1` as a placeholder dimension to let NumPy infer the correct size. For example, `arr.reshape(3, -1)` for a 12-element array produces shape `(3, 4)`. Only ONE dimension can be `-1`.
```

### View vs Copy in Reshape

```python
arr = np.arange(12).reshape(3, 4)

# reshape normally returns a view
view = arr.reshape(12)
view[0] = 999
print(f"Original[0,0] after view modification: {arr[0, 0]}")
# Both are modified — it's a view!

# But reshape on non-contiguous data may return a copy
arr_fortran = np.arange(12).reshape(3, 4, order='F')
view_or_copy = arr_fortran.reshape(12)
view_or_copy[0] = 999
print(f"Fortran original[0,0]: {arr_fortran[0, 0]}")
# May be unchanged if a copy was forced
```

### `resize` — Change Shape and Size

Unlike `reshape`, `resize` can change the **total number of elements**:

```python
# np.resize returns a new array with repeated/truncated data
arr = np.array([1, 2, 3, 4, 5])

# Resize to larger — repeats the data
resized_larger = np.resize(arr, (3, 4))
print("np.resize larger:")
print(resized_larger)

# Resize to smaller — truncates
resized_smaller = np.resize(arr, (2,))
print(f"np.resize smaller: {resized_smaller}")

# ndarray.resize (method) — modifies IN PLACE
arr_copy = arr.copy()
arr_copy.resize(3, 4)  # modifies arr_copy in place
print("\nndarray.resize in-place:")
print(arr_copy)
```

```{tab} np.reshape (function)
```python
reshaped = np.reshape(arr, (3, 4))
```
```

```{tab} ndarray.reshape (method)
```python
reshaped = arr.reshape(3, 4)
```
```

```{tab} np.resize (function)
```python
resized = np.resize(arr, (3, 4))  # may repeat/truncate
```
```

```{tab} ndarray.resize (method)
```python
arr.resize(3, 4)  # modifies arr in-place
```
```

```{admonition} warning
:class: warning
`ndarray.resize()` (the method) modifies the array **in place** and can change the total size. It will raise an error if the array has other references (because resizing may require reallocation). Use `np.resize()` (the function) when you want a new array.
```

---

## Flatten and Ravel

### `ravel` — Return a **View** (When Possible)

`ravel` returns a **flattened view** of the array whenever possible — no data copy:

```python
arr = np.arange(12).reshape(3, 4)
print(f"Original shape: {arr.shape}")

flattened = arr.ravel()
print(f"Ravel: {flattened}")

# Modifying the ravel view changes the original
flattened[0] = 999
print(f"Original after ravel modification:\n{arr}")
```

### `flatten` — Always Returns a **Copy**

```python
arr = np.arange(12).reshape(3, 4)
flattened_copy = arr.flatten()

# Modifying the copy does NOT change the original
flattened_copy[0] = 999
print(f"Original after flatten modification:\n{arr}")  # unchanged!
```

| Function | Returns | Memory | Speed |
|---|---|---|---|
| `ravel()` | View (usually) | No copy | Fast |
| `flatten()` | Copy | New allocation | Slower |
| `reshape(-1)` | View (usually) | No copy | Fast |

```{admonition} tip
:class: tip
Prefer `ravel()` over `flatten()` when you only need to read the data. Use `flatten()` only when you need an independent copy that you'll modify without affecting the original.
```

---

## Transpose

### `.T` — Simple Transpose

```python
matrix = np.array([[1, 2, 3],
                   [4, 5, 6]])
print(f"Original shape: {matrix.shape}")
print(f"Transpose shape: {matrix.T.shape}")
print(matrix.T)
```

### `.transpose()` — Advanced Axis Reordering

```python
arr_3d = np.arange(24).reshape(2, 3, 4)
print(f"Original shape: {arr_3d.shape}")  # (2, 3, 4)

# Full transpose — reverse all axes
t1 = arr_3d.transpose()
print(f"Full transpose: {t1.shape}")  # (4, 3, 2)

# Custom axis order: (1, 2, 0) → rearrange axes
t2 = arr_3d.transpose(1, 2, 0)
print(f"Transpose (1,2,0): {t2.shape}")  # (3, 4, 2)

# Equivalent axis specification
t3 = np.transpose(arr_3d, axes=(1, 2, 0))
```

```python
# Visual demonstration of transpose on 3D data
arr_3d = np.array([[[1,  2,  3,  4],
                    [5,  6,  7,  8]],
                   [[9,  10, 11, 12],
                    [13, 14, 15, 16]]])

print("Original (2, 2, 4):")
print(arr_3d)
print("\nTransposed (2, 4, 2):")
print(arr_3d.transpose(0, 2, 1))
```

### `swapaxes` — Swap Two Axes

```python
arr_3d = np.arange(24).reshape(2, 3, 4)
swapped = arr_3d.swapaxes(0, 2)
print(f"swapaxes(0, 2): {arr_3d.shape} → {swapped.shape}")
```

---

## Concatenation

### `concatenate` — General-Purpose Joining

```python
a = np.array([[1, 2],
              [3, 4]])
b = np.array([[5, 6],
              [7, 8]])

# Concatenate along axis=0 (rows)
v_concat = np.concatenate([a, b], axis=0)
print("Axis=0 (vertical):")
print(v_concat)
print(f"Shape: {v_concat.shape}")  # (4, 2)

# Concatenate along axis=1 (columns)
h_concat = np.concatenate([a, b], axis=1)
print("\nAxis=1 (horizontal):")
print(h_concat)
print(f"Shape: {h_concat.shape}")  # (2, 4)
```

### `vstack`, `hstack`, `dstack` — Convenience Functions

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# vstack — stack vertically (along first axis)
vs = np.vstack([a, b])
print(f"vstack:\n{vs}, shape: {vs.shape}")  # (2, 3)

# hstack — stack horizontally (along second axis)
hs = np.hstack([a, b])
print(f"hstack: {hs}, shape: {hs.shape}")  # (6,)

# dstack — stack along depth (third axis)
ds = np.dstack([a, b])
print(f"dstack shape: {ds.shape}")  # (1, 3, 2)
```

```{tab} vstack
```python
# Equivalent to concatenate with axis=0
np.vstack((a, b))
```
```

```{tab} hstack
```python
# Equivalent to concatenate with axis=1
np.hstack((a, b))
```
```

```{tab} dstack
```python
# Equivalent to concatenate with axis=2
np.dstack((a, b))
```
```

### Concatenating Many Arrays

```python
# Building an array from many slices — DON'T do this in a loop
arrays = [np.ones((100, 10)) * i for i in range(100)]

# FAST — single concatenation
result = np.concatenate(arrays, axis=0)
print(f"Concatenated shape: {result.shape}")  # (10000, 10)

# SLOW — avoid appending in a loop
result_slow = np.empty((0, 10))
for arr in arrays:
    result_slow = np.concatenate([result_slow, arr])  # quadratic!
```

```{admonition} warning
:class: warning
Never call `np.concatenate` in a loop! Each iteration creates a new array, copying all previous data. This is O(n²) in total data moved. Collect arrays in a list and concatenate once.
```

---

## Stacking

### `stack` — Create a New Axis

`stack` adds a new dimension and stacks arrays along it:

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
c = np.array([7, 8, 9])

# Stack along a new axis
s0 = np.stack([a, b, c], axis=0)
print(f"stack axis=0 shape: {s0.shape}")  # (3, 3)
print(s0)

s1 = np.stack([a, b, c], axis=1)
print(f"\nstack axis=1 shape: {s1.shape}")  # (3, 3)
print(s1)
```

### `column_stack` and `row_stack`

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# column_stack — stacks 1D arrays as columns
cs = np.column_stack([a, b])
print(f"column_stack:\n{cs}, shape: {cs.shape}")  # (3, 2)

# row_stack — equivalent to vstack
rs = np.row_stack([a, b])
print(f"row_stack:\n{rs}, shape: {rs.shape}")  # (2, 3)
```

---

## Splitting

### `split` — Divide Into Sections

```python
arr = np.arange(16).reshape(4, 4)
print("Original:")
print(arr)

# Split into 2 equal parts along axis=0
parts = np.split(arr, 2, axis=0)
print("\nSplit axis=0 into 2:")
for i, p in enumerate(parts):
    print(f"  Part {i}:\n{p}")

# Split at specific indices
parts = np.split(arr, [1, 3], axis=1)
print("\nSplit axis=1 at indices [1, 3]:")
for i, p in enumerate(parts):
    print(f"  Part {i}:\n{p}")
```

### `hsplit`, `vsplit`, `dsplit`

```python
arr = np.arange(16).reshape(4, 4)

# hsplit — horizontal (column-wise) split
hs = np.hsplit(arr, 2)
print(f"hsplit: {len(hs)} arrays of shape {hs[0].shape}")

# vsplit — vertical (row-wise) split
vs = np.vsplit(arr, 2)
print(f"vsplit: {len(vs)} arrays of shape {vs[0].shape}")

# dsplit — depth-wise split (3D only)
arr_3d = np.arange(24).reshape(2, 3, 4)
ds = np.dsplit(arr_3d, 2)
print(f"dsplit: {len(ds)} arrays of shape {ds[0].shape}")
```

---

## Append, Insert, Delete

### `np.append` — Append Values

```python
# Append to 1D array
arr = np.array([1, 2, 3])
result = np.append(arr, [4, 5, 6])
print(f"Append to 1D: {result}")  # [1 2 3 4 5 6]

# Append to 2D array (flattens by default!)
arr_2d = np.array([[1, 2], [3, 4]])
result_flat = np.append(arr_2d, [[5, 6]])
print(f"Append to 2D (flattened): {result_flat}")  # [1 2 3 4 5 6]

# Append along axis
result_axis = np.append(arr_2d, [[5, 6]], axis=0)
print(f"Append axis=0:\n{result_axis}")
```

```{admonition} warning
:class: warning
`np.append` **always returns a copy** and can be slow if used repeatedly. For building arrays iteratively, prefer collecting data in a Python list and converting to an array at the end.
```

### `np.insert` — Insert Values at Index

```python
arr = np.array([1, 2, 3, 4, 5])

# Insert a single value
result = np.insert(arr, 2, 99)
print(f"Insert at index 2: {result}")  # [1 2 99 3 4 5]

# Insert multiple values
result = np.insert(arr, [1, 3], [10, 20])
print(f"Insert at [1,3]: {result}")   # [1 10 2 3 20 4 5]

# Insert along axis in 2D
arr_2d = np.array([[1, 2], [3, 4]])
result = np.insert(arr_2d, 1, [10, 20], axis=0)
print(f"Insert row:\n{result}")
```

### `np.delete` — Remove Elements

```python
arr = np.array([1, 2, 3, 4, 5])

# Delete by index
result = np.delete(arr, 2)
print(f"Delete index 2: {result}")  # [1 2 4 5]

# Delete multiple indices
result = np.delete(arr, [0, 2, 4])
print(f"Delete [0,2,4]: {result}")  # [2 4]

# Delete along axis in 2D
arr_2d = np.array([[1, 2, 3],
                   [4, 5, 6],
                   [7, 8, 9]])
result = np.delete(arr_2d, 1, axis=0)  # delete row 1
print(f"Delete row 1:\n{result}")
```

---

## Sorting

### `np.sort` — Return a Sorted Copy

```python
# 1D sorting
arr = np.array([3, 1, 4, 1, 5, 9, 2, 6])
sorted_arr = np.sort(arr)
print(f"Original: {arr}")
print(f"Sorted:   {sorted_arr}")

# 2D sorting along axes
arr_2d = np.array([[3, 1, 4],
                   [1, 5, 9],
                   [2, 6, 5]])
sort_axis0 = np.sort(arr_2d, axis=0)  # sort each column
print(f"Sort axis=0:\n{sort_axis0}")
sort_axis1 = np.sort(arr_2d, axis=1)  # sort each row
print(f"Sort axis=1:\n{sort_axis1}")
```

### `ndarray.sort` — In-Place Sort

```python
arr = np.array([3, 1, 4, 1, 5, 9])
arr.sort()  # modifies arr in place!
print(f"In-place sort: {arr}")
```

### `argsort` — Indirect Sort (Returns Indices)

```python
arr = np.array([3, 1, 4, 1, 5, 9, 2, 6])
indices = np.argsort(arr)
print(f"Original:        {arr}")
print(f"Argsort indices: {indices}")
print(f"Using indices:   {arr[indices]}")

# Argsort is useful for sorting one array by another
names = np.array(['Charlie', 'Alice', 'Bob', 'David'])
ages = np.array([30, 25, 35, 28])

# Sort names by age
age_order = np.argsort(ages)
print(f"\nNames sorted by age: {names[age_order]}")
print(f"Corresponding ages: {np.sort(ages)}")
```

### `lexsort` — Lexicographic (Stable) Sort

`lexsort` sorts by multiple keys, with later keys used for tie-breaking:

```python
# Sort by last name, then first name
last_names = np.array(['Smith', 'Jones', 'Smith', 'Brown'])
first_names = np.array(['John', 'Alice', 'Bob', 'Charlie'])

# lexsort uses keys in reverse order (last key is primary)
indices = np.lexsort((first_names, last_names))
# Primary: last_names; Secondary: first_names

print("Sorted by last name, then first name:")
for i in indices:
    print(f"  {last_names[i]}, {first_names[i]}")
```

```{admonition} tip
:class: tip
`lexsort` is excellent for sorting tabular data. The last key in the tuple is the primary sort key. To sort by column A then column B: `indices = np.lexsort((B, A))`.
```

---

## Unique and Set Operations

### `np.unique` — Find Unique Elements

```python
arr = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5])
unique_vals = np.unique(arr)
print(f"Unique values: {unique_vals}")

# With return_index — first occurrence index
unique_vals, indices = np.unique(arr, return_index=True)
print(f"First occurrence indices: {indices}")

# With return_inverse — reconstruct original
unique_vals, inverse = np.unique(arr, return_inverse=True)
print(f"Inverse mapping: {inverse}")
reconstructed = unique_vals[inverse]
print(f"Reconstructed: {reconstructed}")
print(f"Match: {np.array_equal(arr, reconstructed)}")

# With return_counts — frequency
unique_vals, counts = np.unique(arr, return_counts=True)
print(f"Value counts:")
for v, c in zip(unique_vals, counts):
    print(f"  {v}: {c}")
```

### Set Operations

```python
a = np.array([1, 2, 3, 4, 5, 6])
b = np.array([4, 5, 6, 7, 8, 9])

print(f"Union:          {np.union1d(a, b)}")
print(f"Intersection:   {np.intersect1d(a, b)}")
print(f"Set diff (a-b): {np.setdiff1d(a, b)}")
print(f"Set diff (b-a): {np.setdiff1d(b, a)}")
print(f"Symmetric diff:{np.setxor1d(a, b)}")
print(f"a in b?:        {np.in1d(a, b)}")
```

```{admonition} note
:class: note
Set operations assume 1D arrays and return **sorted** results. For multi-dimensional data, flatten or reduce to 1D first. These are useful for finding overlapping indices, checking membership, and deduplication.
```

---

## Rolling and Sliding Windows

### `sliding_window_view` — Efficient Windowed Views

Introduced in NumPy 1.20, `sliding_window_view` creates a **view** (zero-copy) of an array with a sliding window:

```python
from numpy.lib.stride_tricks import sliding_window_view

# 1D time series
timeseries = np.array([10, 12, 15, 14, 13, 16, 18, 20, 19, 17])

# 3-step rolling window
windows = sliding_window_view(timeseries, window_shape=3)
print("Sliding windows (3-step):")
print(windows)
print(f"Shape: {windows.shape}")  # (8, 3)

# Compute rolling mean efficiently
rolling_mean = windows.mean(axis=1)
print(f"Rolling mean: {rolling_mean}")

# Rolling max
rolling_max = windows.max(axis=1)
print(f"Rolling max:  {rolling_max}")
```

### Multi-Dimensional Sliding Windows

```python
# 2D array — image processing example
image = np.arange(25).reshape(5, 5)
print("Original image:")
print(image)

# 3×3 patches
patches = sliding_window_view(image, window_shape=(3, 3))
print(f"\nPatch shape: {patches.shape}")  # (3, 3, 3, 3)
# First patch:
print("First 3×3 patch:")
print(patches[0, 0])
```

### Performance Comparison

```python
timeseries = np.random.randn(1_000_000)
window = 100

# Method 1: sliding_window_view (fast, view-based)
windows = sliding_window_view(timeseries, window_shape=window)
rm1 = windows.mean(axis=1)

# Method 2: cumulative sum (even faster for mean)
cumsum = np.cumsum(np.concatenate([[0], timeseries]))
rm2 = (cumsum[window:] - cumsum[:-window]) / window

print(f"Results match: {np.allclose(rm1, rm2)}")
```

```{admonition} tip
:class: tip
`sliding_window_view` is excellent for:
- **Time series**: rolling statistics, feature engineering
- **Image processing**: convolution, patch extraction
- **Signal processing**: spectrograms, STFT
- **Sequence modeling**: creating input windows for RNNs/LSTMs

However, for rolling mean specifically, the **cumulative sum method** (`cumsum`) is O(n) and faster.
```

---

## Common Mistakes

### Mistake 1: Modifying a View and Getting Surprised

```python
arr = np.arange(12).reshape(3, 4)
view = arr.reshape(-1)
view[0] = 999

# BOTH are modified!
print(f"arr[0,0]: {arr[0, 0]}")  # 999
print(f"view[0]:  {view[0]}")    # 999

# If you need independence, use .copy()
safe = arr.reshape(-1).copy()
```

### Mistake 2: Forgetting that `append` Flattens by Default

```python
a = np.array([[1, 2], [3, 4]])
b = np.array([5, 6])

# WRONG — produces 1D array
result = np.append(a, b)
print(f"Wrong shape: {result.shape}")  # (6,)

# RIGHT — specify axis
result = np.append(a, b.reshape(1, -1), axis=0)
print(f"Right shape: {result.shape}")  # (3, 2)
```

### Mistake 3: Using `resize` When You Mean `reshape`

```python
arr = np.arange(12)

# reshape preserves total elements
r = arr.reshape(3, 4)  # OK — 3*4 = 12

# resize may repeat or truncate data
r = np.resize(arr, (5, 5))  # OK — but data is repeated!
print(r.shape)  # (5, 5) — 25 elements from 12
```

### Mistake 4: Confusing Split Axes

```python
arr = np.arange(16).reshape(4, 4)

# axis=0 splits rows, axis=1 splits columns
row_split = np.split(arr, 2, axis=0)  # 2 groups of 2 rows
col_split = np.split(arr, 2, axis=1)  # 2 groups of 2 columns

# hsplit = axis=1, vsplit = axis=0
np.testing.assert_array_equal(np.hsplit(arr, 2), col_split)
np.testing.assert_array_equal(np.vsplit(arr, 2), row_split)
```

---

## Performance Tips

1. **Prefer views over copies.** `reshape`, `ravel`, and `transpose` typically return views. Check with `np.shares_memory(a, b)`:

```python
a = np.ones((1000, 1000))
b = a.reshape(-1)
print(np.shares_memory(a, b))  # True — view, no copy
```

2. **Avoid concatenation in loops.** Collect arrays in a list and use one `np.concatenate` call.

3. **Use `sliding_window_view` for rolling operations** instead of manual loops — it's zero-copy.

4. **For rolling mean, use cumulative sum** instead of `sliding_window_view.mean(axis=1)`:

```python
# O(n) rolling mean
def rolling_mean_fast(arr, window):
    cumsum = np.cumsum(np.concatenate([[0], arr]))
    return (cumsum[window:] - cumsum[:-window]) / window
```

5. **Use `argsort` for indirect sorting.** When you need to sort multiple arrays consistently, get the indices once and apply them to all arrays.

6. **Use `np.unique` with `return_counts`** for fast frequency analysis — it's faster than `collections.Counter` for large arrays.

7. **Specify `order` parameter.** For memory rearrangement, `reshape` can take `order='C'` or `order='F'` to control how data is read:

```python
arr = np.arange(12).reshape(3, 4)
arr.reshape(-1, order='C')  # row-major: [0,1,2,3,4,5,...]
arr.reshape(-1, order='F')  # col-major: [0,3,6,9,1,4,...]
```

---

## Review Questions

1. What is the difference between `reshape` and `resize`? When would you use each?
2. Explain the difference between `ravel()` and `flatten()`. Which is faster and why?
3. How does `np.stack` differ from `np.concatenate`?
4. What does `np.split(arr, [2, 5], axis=0)` do? What shapes do the resulting arrays have?
5. Why should you avoid calling `np.append` or `np.concatenate` in a loop?
6. How would you sort a 2D array by values in the third column?
7. What is `sliding_window_view` and why is it efficient for rolling window operations?

---

## Summary

In this module, you learned:

- **Reshaping**: `reshape` (view) vs `resize` (may copy/repeat), `ravel` (view) vs `flatten` (copy)
- **Transposing**: `.T` (2D), `.transpose()` (general axis permutation), `swapaxes`
- **Concatenation**: `concatenate` (general), `vstack`/`hstack`/`dstack` (convenience wrappers)
- **Stacking**: `stack` (new axis), `column_stack`, `row_stack`
- **Splitting**: `split`, `hsplit`, `vsplit`, `dsplit`
- **Mutation**: `np.append`, `np.insert`, `np.delete`
- **Sorting**: `sort` (copy), `arr.sort()` (in-place), `argsort` (indices), `lexsort` (multi-key)
- **Set operations**: `np.unique`, `union1d`, `intersect1d`, `setdiff1d`, `setxor1d`, `in1d`
- **Sliding windows**: `sliding_window_view` for zero-copy windowed operations

In the next and final module, we'll explore performance optimization — vectorization, broadcasting, memory management, and tools like Numba.

---

## Practice Exercises

**Exercise 1:** Create a 1D array of 24 elements. Reshape it into a (2, 3, 4) array, then transpose it to (4, 3, 2). Confirm the number of elements is preserved.

**Exercise 2:** Create a 5×5 matrix. Extract the diagonal as a 1D array. Create a new matrix where the diagonal is replaced with zeros. Use `np.fill_diagonal` and verify.

**Exercise 3:** Generate two 10×4 arrays. Concatenate them horizontally and vertically. Then split the result back into the original components. Verify equivalence.

**Exercise 4:** Given `names = np.array(['Zara', 'Anna', 'Bob', 'Anna', 'Zara', 'Charlie'])`, use `np.unique` to find unique names, their count, and the inverse mapping. Reconstruct the original array from the inverse mapping.

**Exercise 5:** Create a 10×5 array of random integers (0-100). Sort each row independently in descending order using `np.sort` with the appropriate parameters.

**Exercise 6:** Use `np.lexsort` to sort an array of people by age (ascending) and then by name (alphabetical) for same-aged people. Generate your own dataset of 10 entries.

**Exercise 7:** Given a 1D time series of length 1000, use `sliding_window_view` to compute the 10-day rolling mean, std, min, and max without any explicit loops.

**Exercise 8:** Implement a function `batch_generator(X, y, batch_size)` that yields mini-batches of data using array slicing. Each batch should be a tuple `(X_batch, y_batch)`.
