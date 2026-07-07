---
title: "Module 4: Array Indexing and Slicing"
---

# Module 4: Array Indexing and Slicing

## Learning Objectives

- [ ] Use basic indexing to access individual elements and subarrays
- [ ] Slice arrays with the `[start:stop:step]` syntax along multiple axes
- [ ] Apply advanced/fancy indexing using integer arrays
- [ ] Filter data with boolean masks
- [ ] Use `np.where()` for conditional selection
- [ ] Understand the critical distinction between copies and views
- [ ] Extract image pixels and raster subsets using indexing techniques

---

## Basic Indexing

Basic indexing in NumPy uses the familiar Python bracket syntax extended to multiple dimensions.

### 1D Array Indexing

```python
import numpy as np

arr = np.array([10, 20, 30, 40, 50])

# By position (0-indexed)
print(arr[0])    # 10
print(arr[2])    # 30
print(arr[-1])   # 50 (last element)
print(arr[-2])   # 40 (second-to-last)
```

### 2D Array Indexing

For 2D arrays, we use comma-separated indices: `arr[row, col]`.

```python
matrix = np.array([[1,  2,  3,  4],
                    [5,  6,  7,  8],
                    [9, 10, 11, 12]])

# Single element: row=1, col=2
print(matrix[1, 2])    # 7

# Entire row
print(matrix[0, :])    # [1 2 3 4]

# Entire column
print(matrix[:, 2])    # [3 7 11]

# Row with implicit full slice
print(matrix[0])       # [1 2 3 4] (equivalent to matrix[0, :])
```

```{admonition} warning
:class: warning
`arr[row][col]` works (via chained `__getitem__` calls) but is slower and less idiomatic than `arr[row, col]`. Additionally, `arr[row][col]` creates an intermediate view for each row access. Always use the comma syntax.
```

### 3D+ Array Indexing

```python
arr_3d = np.array([[[1,  2],  [3,  4]],
                    [[5,  6],  [7,  8]],
                    [[9, 10], [11, 12]]])

print(arr_3d.shape)        # (3, 2, 2)

# Index along all three axes
print(arr_3d[0, 1, 1])     # 4

# Extract a 2D slice
print(arr_3d[1, :, :])     # [[5, 6], [7, 8]]

# Extract first "layer" along each axis
print(arr_3d[:, 0, :])     # [[1, 2], [5, 6], [9, 10]]
```

---

## Slicing: `[start:stop:step]`

Slicing follows the same semantics as Python's sequence slicing but extends to multiple dimensions.

### 1D Slicing

```python
arr = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

# Basic slice: [start:stop]
arr[2:7]          # [2 3 4 5 6]

# With step
arr[1:9:2]        # [1 3 5 7]

# Omitting start/stop
arr[:5]           # [0 1 2 3 4]
arr[5:]           # [5 6 7 8 9]
arr[::2]          # [0 2 4 6 8]
arr[::-1]         # [9 8 7 6 5 4 3 2 1 0] (reversed)

# Negative step
arr[8:3:-1]       # [8 7 6 5 4]
```

### 2D Slicing

```python
matrix = np.array([[1,  2,  3,  4],
                    [5,  6,  7,  8],
                    [9, 10, 11, 12]])

# Rows 0-1, columns 1-3
print(matrix[0:2, 1:3])
# [[2 3]
#  [6 7]]

# Every other row, all columns
print(matrix[::2, :])
# [[1 2 3 4]
#  [9 10 11 12]]

# All rows, reverse columns
print(matrix[:, ::-1])
# [[ 4  3  2  1]
#  [ 8  7  6  5]
#  [12 11 10  9]]

# Extract center submatrix (2×2)
print(matrix[1:3, 1:3])
# [[ 6  7]
#  [10 11]]
```

### 3D Slicing Example: RGB Image

```python
# Simulate an RGB image: height=4, width=5, channels=3
image = np.random.randint(0, 256, (4, 5, 3), dtype=np.uint8)

# Extract top-left 2×2 region (all channels)
patch = image[0:2, 0:2, :]

# Extract red channel only
red_channel = image[:, :, 0]

# Extract bottom-right 3×3 region, blue channel only
blue_patch = image[1:4, 2:5, 2]

# Horizontal flip
h_flip = image[:, ::-1, :]

# Vertical flip
v_flip = image[::-1, :, :]
```

### Slice Assignment

Slices are **mutable** — you can assign values to them:

```python
matrix = np.zeros((4, 4))

# Set first row to 1
matrix[0, :] = 1

# Set second column to 2
matrix[:, 1] = 2

# Set 2×2 block in bottom-right to 9
matrix[2:, 2:] = 9

# Set diagonal using advanced indexing
matrix[range(4), range(4)] = 5

print(matrix)
# [[5 2 0 0]
#  [0 5 0 0]
#  [0 2 5 9]
#  [0 2 9 5]]
```

```{admonition} tip
:class: tip
Slice assignment modifies the **original array** (because slices are views, not copies). This is powerful for image manipulation, grid updates, and signal processing — but be careful not to inadvertently modify data you meant to keep.
```

---

## Advanced (Fancy) Indexing with Integer Arrays

Fancy indexing uses integer arrays or lists to select multiple elements at arbitrary positions.

### 1D Fancy Indexing

```python
arr = np.array([10, 20, 30, 40, 50, 60, 70, 80])

# Select by index list
indices = [0, 2, 5]
print(arr[indices])        # [10 30 60]

# Select with negative indices
print(arr[[-1, -3, -5]])   # [80 60 40]

# Repeat indices allowed
print(arr[[0, 0, 1, 1, 2]])  # [10 10 20 20 30]
```

### 2D Fancy Indexing

```python
matrix = np.array([[1,  2,  3,  4],
                    [5,  6,  7,  8],
                    [9, 10, 11, 12]])

# Select specific rows
rows = [0, 2]
print(matrix[rows, :])
# [[1 2 3 4]
#  [9 10 11 12]]

# Select specific columns
cols = [1, 3]
print(matrix[:, cols])
# [[2 4]
#  [6 8]
#  [10 12]]

# Select specific (row, col) pairs
rows = [0, 1, 2]
cols = [0, 2, 3]
print(matrix[rows, cols])    # [1, 7, 12]
# Explanation: (0,0)=1, (1,2)=7, (2,3)=12
```

```{admonition} note
:class: note
When you pass **two index arrays** of the same shape, they are paired element-wise: `arr[[i1, i2, ...], [j1, j2, ...]]` selects elements at coordinates `(i1,j1)`, `(i2,j2)`, etc. This is **not** the same as selecting all combinations of rows and columns.
```

### Cartesian Product (All Combinations)

```python
# Select rows i1,i2 and columns j1,j2 (all 4 combinations)
matrix = np.array([[1, 2, 3],
                    [4, 5, 6],
                    [7, 8, 9]])

# Using np.ix_ for cartesian product
rows = [0, 2]
cols = [0, 1]
print(matrix[np.ix_(rows, cols)])
# [[1 2]
#  [7 8]]
```

### Fancy Indexing Returns a Copy

```{admonition} danger
:class: danger
**Fancy indexing always returns a COPY**, not a view. This differs from slicing, which returns a view. Modifying a fancy-indexed result will NOT affect the original array.
```

```python
arr = np.array([1, 2, 3, 4, 5])

# Slice — returns view
view = arr[0:3]
view[0] = 99
print(arr)  # [99 2 3 4 5] — modified!

# Fancy index — returns copy
arr2 = np.array([1, 2, 3, 4, 5])
copy = arr2[[0, 1, 2]]
copy[0] = 99
print(arr2)  # [1 2 3 4 5] — unchanged!
```

---

## Boolean Indexing (Masks)

Boolean indexing uses a boolean array of the same shape to select elements where the condition is `True`.

### Basic Boolean Indexing

```python
arr = np.array([10, 25, 3, 47, 8, 19, 30])

# Create a mask
mask = arr > 20
print(mask)        # [False  True False  True False False  True]

# Apply mask
print(arr[mask])   # [25 47 30]

# Inline condition
print(arr[arr > 20])   # [25 47 30]
```

### Compound Conditions

```python
arr = np.array([10, 25, 3, 47, 8, 19, 30])

# AND (&) — both conditions must be True
mask = (arr > 10) & (arr < 30)
print(arr[mask])   # [25 19]

# OR (|) — either condition must be True
mask = (arr < 5) | (arr > 40)
print(arr[mask])   # [3 47]

# NOT (~) — negate condition
mask = ~(arr == 25)
print(arr[mask])   # [10 3 47 8 19 30]
```

```{admonition} warning
:class: warning
Use `&`, `|`, and `~` for element-wise boolean operations on arrays — **not** Python's `and`, `or`, `not`. Python keywords cannot be overridden and will raise `ValueError`. Also, **always parenthesize** comparisons due to operator precedence: `(arr > 10) & (arr < 20)` not `arr > 10 & arr < 20`.
```

### 2D Boolean Indexing

```python
matrix = np.array([[1,  2,  3,  4],
                    [5,  6,  7,  8],
                    [9, 10, 11, 12]])

# Elements greater than 6
print(matrix[matrix > 6])
# [7 8 9 10 11 12] — flattened result

# Mask for specific pattern
row_mask = np.array([True, False, True])
col_mask = np.array([True, False, True, False])

print(matrix[np.ix_(row_mask, col_mask)])
# [[1 3]
#  [9 11]]
```

### Boolean Indexing for Assignment

```python
matrix = np.array([[1,  2,  3,  4],
                    [5,  6,  7,  8],
                    [9, 10, 11, 12]])

# Set all negative values to 0 (simulate ReLU)
values = np.array([1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12]).reshape(3, 4)
values[values < 0] = 0
print(values)
# [[1 0 3 0]
#  [5 0 7 0]
#  [9 0 11 0]]

# Set values exceeding threshold to threshold
data = np.random.randn(100)
data[data > 3.0] = 3.0  # Clip upper values
```

---

## Using `np.where()`

`np.where(condition, [x, y])` returns indices where condition is True, or values from `x`/`y` element-wise.

### Finding Indices

```python
arr = np.array([10, 25, 3, 47, 8, 19, 30])

# Find indices where condition is True
indices = np.where(arr > 20)
print(indices)   # (array([1, 3, 6]),)

# Use indices to index back
print(arr[indices])  # [25 47 30]
```

### Conditional Selection

```python
arr = np.array([1, -2, 3, -4, 5, -6])

# Replace negative with 0, keep positive
result = np.where(arr < 0, 0, arr)
print(result)  # [1 0 3 0 5 0]

# Categorize values
categories = np.where(arr > 0, 'positive',
                     np.where(arr < 0, 'negative', 'zero'))
```

### With Scalars and Arrays

```python
# Clip values to [min_val, max_val]
data = np.random.randn(1000)
clipped = np.where(data < -2, -2, np.where(data > 2, 2, data))

# Combine two arrays based on condition
a = np.array([1, 2, 3, 4, 5])
b = np.array([10, 20, 30, 40, 50])
cond = np.array([True, False, True, False, True])

result = np.where(cond, a, b)
print(result)  # [1 20 3 40 5]
```

```{admonition} tip
:class: tip
`np.where()` with three arguments is similar to a vectorized `if-else` and is much faster than a Python loop. For simple thresholding, consider `np.clip()`, but `np.where()` offers more flexible multi-condition logic.
```

---

## Copy vs View: The Critical Distinction

Understanding when you get a **view** (shares memory with the original) vs a **copy** (independent memory) is essential for writing correct and efficient NumPy code.

### What Returns a View?

| Operation | Returns | Memory |
|---|---|---|
| Basic slicing (`arr[0:5]`) | View | Shared |
| `.transpose()` / `.T` | View | Shared |
| `.reshape()` (contiguous) | View | Shared |
| `.ravel()` | View (may be copy if non-contiguous) | Usually shared |
| `.diagonal()` | View | Shared |

### What Returns a Copy?

| Operation | Returns | Memory |
|---|---|---|
| Fancy indexing (`arr[[0,1,2]]`) | Copy | Independent |
| Boolean indexing (`arr[mask]`) | Copy | Independent |
| `.astype()` | Copy | Independent |
| `.copy()` | Copy | Independent |
| `.flatten()` | Copy | Independent |
| `.reshape()` (non-contiguous) | Copy | Independent |

### Testing View vs Copy

```python
def is_view(original, derived):
    """Check if derived shares memory with original."""
    return np.shares_memory(original, derived)

arr = np.array([1, 2, 3, 4, 5, 6])

# Slice — is a view
view_slice = arr[0:3]
print(f"Slice is view:  {is_view(arr, view_slice)}")  # True

# Fancy index — is a copy
fancy_idx = arr[[0, 1, 2]]
print(f"Fancy is view:  {is_view(arr, fancy_idx)}")   # False

# Boolean index — is a copy
bool_idx = arr[arr > 2]
print(f"Boolean is view: {is_view(arr, bool_idx)}")   # False
```

### Demonstrating the Memory Difference

```python
arr = np.arange(1_000_000)

# View — no memory allocation
sliced = arr[0:500_000]
sliced[0] = 999
print(arr[0])  # 999 — modified through the view!

# Copy — independent memory allocation
copied = arr[[0, 1, 2, 3, 4]]
copied[0] = -999
print(arr[0])  # 999 — unchanged
```

```{admonition} warning
:class: warning
Modifying a view modifies the **original array**. This is useful (e.g., setting a block of pixels), but can lead to subtle bugs. If you need an independent copy, call `.copy()` explicitly: `arr[0:5].copy()`.
```

### Making Intentional Copies

```python
arr = np.array([1, 2, 3, 4, 5])

# Explicit copy of a slice
safe_slice = arr[0:3].copy()
safe_slice[0] = 99
print(arr)  # [1 2 3 4 5] — unaffected

# Deep copy of entire array
arr_copy = arr.copy()
```

---

## Image Pixel Extraction Examples

### Extracting RGB Pixels from an Image

```python
# Simulate a 100×100 RGB image
height, width = 100, 100
image = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)

# Extract pixel at center
cx, cy = height // 2, width // 2
center_pixel = image[cx, cy, :]
print(f"Center pixel (R, G, B): {center_pixel}")

# Extract a 10×10 patch from top-left
patch = image[0:10, 0:10, :]

# Extract horizontal line (row 50)
row_50 = image[50, :, :]

# Extract vertical line (column 50)
col_50 = image[:, 50, :]

# Extract every 5th pixel (downsampling)
thumbnail = image[::5, ::5, :]

# Set a region to black
image[30:70, 30:70, :] = 0

# Create a mask for bright pixels
brightness = image.mean(axis=2)  # Average across channels
bright_mask = brightness > 200

# Set bright pixels to white
image[bright_mask] = [255, 255, 255]
```

### Color Channel Extraction

```python
# R, G, B channels
red_channel = image[:, :, 0]
green_channel = image[:, :, 1]
blue_channel = image[:, :, 2]

# Create grayscale by averaging channels
grayscale = image.mean(axis=2).astype(np.uint8)

# Set a color channel to zero (remove blue)
image_no_blue = image.copy()
image_no_blue[:, :, 2] = 0
```

---

## Raster Subset Examples

### Geographic Raster Data (Simulated)

```python
# Simulate elevation raster: 1000×1000 grid
elevation = np.random.uniform(0, 5000, (1000, 1000))

# Define a bounding box in pixel coordinates
x_min, x_max = 200, 400
y_min, y_max = 300, 500

# Extract subset (raster clip)
subset = elevation[y_min:y_max, x_min:x_max]

# Create a mask for high-elevation areas
high_mask = elevation > 3000
high_areas = elevation[high_mask]

stats = {
    'subset_shape': subset.shape,
    'subset_min': subset.min(),
    'subset_max': subset.max(),
    'subset_mean': subset.mean(),
    'high_area_pixels': high_areas.size,
    'high_area_mean': high_areas.mean(),
}
```

### Zonal Statistics with Boolean Indexing

```python
# Simulated landcover classes (0=water, 1=forest, 2=urban, 3=cropland)
landcover = np.random.choice([0, 1, 2, 3], size=(1000, 1000))
ndvi = np.random.uniform(-0.5, 1.0, (1000, 1000))  # Vegetation index

# Mean NDVI per landcover class
for label, name in [(0, 'Water'), (1, 'Forest'), (2, 'Urban'), (3, 'Cropland')]:
    mask = landcover == label
    mean_ndvi = ndvi[mask].mean()
    pixel_count = mask.sum()
    print(f"{name:8s}: mean NDVI = {mean_ndvi:.3f} ({pixel_count} pixels)")
```

```{admonition} tip
:class: tip
Boolean indexing and `np.where()` are the workhorses of **geospatial raster analysis**. They allow you to filter pixels by value ranges, compute class-specific statistics, and apply conditional transformations — all without loops.
```

---

## Common Mistakes

### Mistake 1: Confusing Copy and View

```python
arr = np.array([1, 2, 3, 4, 5])

# Intent was to save a slice for later
saved = arr[0:3]     # This is a VIEW, not a copy
arr[0:3] = [99, 99, 99]
print(saved)         # [99 99 99] — modified!

# Fix: use .copy()
saved = arr[0:3].copy()
```

### Mistake 2: Operator Precedence in Boolean Indexing

```python
arr = np.array([1, 2, 3, 4, 5])

# WRONG — ValueError due to missing parens
arr[arr > 2 & arr < 5]   # Python evaluates as arr > (2 & arr) < 5

# RIGHT — use parentheses
arr[(arr > 2) & (arr < 5)]  # [3 4]
```

### Mistake 3: Using Python's `and`/`or` Instead of `&`/`|`

```python
# WRONG — ValueError
arr[arr > 2 and arr < 5]

# RIGHT
arr[(arr > 2) & (arr < 5)]
```

### Mistake 4: Forgetting Fancy Indexing Returns a Copy

```python
matrix = np.ones((3, 3))
subset = matrix[[0, 1], :]  # Fancy indexing → copy
subset[:, :] = 0
print(matrix)  # [[1, 1, 1], ...] — NOT modified!
```

### Mistake 5: Slice Assignment Size Mismatch

```python
arr = np.array([1, 2, 3, 4, 5])
arr[0:3] = [99, 99]  # ERROR: cannot copy sequence
# Size must match or be broadcastable
arr[0:3] = 99  # OK — broadcasts
arr[0:3] = [99, 99, 99]  # OK — exact size
```

---

## Performance Tips

1. **Prefer slicing over fancy indexing** — slices return views (zero-copy), while fancy indexing returns copies.

2. **Use boolean indexing for filtering** — it is vectorized and avoids Python loops.

3. **Chain slice operations carefully** — each slice creates a view, but the chain adds overhead. Combine into one slice when possible:
   - Prefer `arr[0:10:2, 0:10:2]` over `arr[0:10:2][:, 0:10:2]` (which first slices rows, then columns).

4. **Avoid `np.where` for simple clipping** — use `np.clip()` which is optimized:
   - `np.clip(data, -2, 2)` vs `np.where(data < -2, -2, np.where(data > 2, 2, data))`

5. **Use `np.take()` for repeated fancy indexing** — `np.take(arr, indices)` can be faster than `arr[indices]` for large index arrays along a single axis.

6. **Flatten then index** — if you need irregular sub-regions, sometimes flattening, indexing, then reshaping is fastest.

---

## Review Questions

1. What is the difference between `arr[0:3]` and `arr[[0, 1, 2]]`? Which is a view and which is a copy?
2. How do you select all even-numbered rows and odd-numbered columns from a 2D array?
3. Write a condition to select array elements that are greater than 0 but less than 1.
4. What does `np.where()` return when called with one argument vs three arguments?
5. How can you test whether two arrays share memory?
6. Explain why `arr[arr > 5]` returns a 1D array regardless of `arr`'s original shape.
7. How would you set all negative values in an array to NaN without a loop?

---

## Summary

In this module, you learned:

- **Basic indexing**: `arr[row, col]` for element access; comma-separated indices for multi-dimensional arrays
- **Slicing**: `[start:stop:step]` along any axis; slices return **views** (shared memory)
- **Fancy indexing**: integer arrays select arbitrary elements; always returns a **copy**
- **Boolean indexing**: masks select elements where conditions are `True`; use `&`, `|`, `~` for compound logic
- **`np.where()`**: find indices or perform vectorized conditional selection
- **Copy vs View**: slices → views (shared, cheap); fancy/boolean indexing → copies (independent, more memory)
- **Applications**: image pixel extraction, raster subsetting, zonal statistics — all leverage indexing techniques

In the next module, we'll explore mathematical operations — arithmetic, universal functions, broadcasting, and aggregations.

---

## Practice Exercises

**Exercise 1:** Given a 10×10 array of random integers (0–100), extract:
```
a) The element at row 4, column 7
b) The entire third row
c) The entire sixth column
d) The subarray from rows 2–5 and columns 3–7
e) Every other element in reverse order along the first axis
```

**Exercise 2:** Create a 100×100 array of normally distributed random values. Use boolean indexing to:
```
a) Count how many values are greater than 2.0
b) Set all values less than -2.0 to -2.0
c) Compute the mean of only the positive values
d) Create a new array where negative values are replaced by 0 and positive by 1
```

**Exercise 3:** Create a 5×5 identity matrix. Use fancy indexing to select the elements at positions (0,0), (1,1), (2,2), (3,3), (4,4). Compare the result with `np.diag()`.

**Exercise 4:** Simulate a 256×256 grayscale image. Extract the 50×50 center region using slicing. Then use boolean indexing to set all pixels brighter than 200 to 255.

**Exercise 5:** Write a function `is_view(arr1, arr2)` that uses `np.shares_memory()` to determine if two arrays share data. Test it on:
```
a) A slice and its parent
b) A fancy-indexed copy and its parent
c) A boolean-indexed copy and its parent
d) .T and the original
e) .ravel() and the original
```
