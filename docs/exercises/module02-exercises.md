# Module 2: NumPy Array Basics — Exercises

## Exercise 1: Scalar to 0-D Array
Create a 0-dimensional array from the scalar value `42` and print its `ndim`, `shape`, and value.

```{admonition} Tip
:class: tip
`np.array(42)` produces a 0-D array. Access its value with `.item()`.
```

**Expected output:**
```
Value: 42
ndim: 0
shape: ()
```

## Exercise 2: 1-D, 2-D, and 3-D Arrays
Create a 1-D array of length 5, a 2-D array of shape `(3, 4)`, and a 3-D array of shape `(2, 3, 4)` — all filled with ones. Print each shape.

```{admonition} Tip
:class: tip
`np.ones(5)`, `np.ones((3, 4))`, `np.ones((2, 3, 4))`.
```

**Expected output:**
```
1-D shape: (5,)
2-D shape: (3, 4)
3-D shape: (2, 3, 4)
```

## Exercise 3: dtype Exploration
Create an array `arr = np.array([1, 2, 3])` and check its default dtype. Then cast it to `float64`, `complex128`, and `bool`. Print each.

```{admonition} Tip
:class: tip
Use `.astype(np.float64)` etc.
```

**Expected output:**
```
int64 -> float64: [1. 2. 3.]
int64 -> complex128: [1.+0.j 2.+0.j 3.+0.j]
int64 -> bool: [ True  True  True]
```

## Exercise 4: Memory Size Calculation
For `arr = np.ones((100, 100), dtype=np.int32)`, compute the total memory used in bytes and convert to KB.

```{admonition} Tip
:class: tip
Use `arr.nbytes` to get bytes. Divide by 1024 for KB.
```

**Expected output:**
```
Bytes: 40000
KB: 39.0625
```

## Exercise 5: Changing dtype — Precision Loss
Create `arr = np.array([1.5, 2.7, 3.9])`, cast to `int32`, and observe the truncation.

```{admonition} Tip
:class: tip
`.astype(int)` truncates toward zero.
```

**Expected output:**
```
Original: [1.5 2.7 3.9]
As int32: [1 2 3]
```

## Exercise 6: Inspecting Array Flags
Create any 2-D array and print its `flags` attribute. Identify whether the array is C-contiguous, Fortran-contiguous, and if it owns its data.

```{admonition} Tip
:class: tip
`arr.flags` returns a named tuple of boolean flags.
```

**Expected output (similar):**
```
C_CONTIGUOUS : True
F_CONTIGUOUS : False
OWNDATA : True
...
```

## Exercise 7: itemsize and nbytes
Create `np.arange(24, dtype=np.int64).reshape(2, 3, 4)`. Print `itemsize`, `nbytes`, and verify that `nbytes == size * itemsize`.

```{admonition} Tip
:class: tip
`arr.itemsize` gives bytes per element, `arr.nbytes` gives total memory.
```

**Expected output:**
```
itemsize: 8
nbytes: 192
size: 24
Check: nbytes == size * itemsize -> True
```

## Exercise 8: View vs Copy — Memory Impact
Create `arr = np.arange(12).reshape(3, 4)`. Take a slice `sub = arr[0:2, 0:2]`. Modify `sub[0, 0] = 99`. Print both arrays and explain whether `sub` is a view or copy.

```{admonition} Tip
:class: tip
Basic slicing produces views (no data copy). Check `sub.base is arr`.
```

**Expected output:**
```
arr:
[[99  1  2  3]
 [ 4  5  6  7]
 [ 8  9 10 11]]
sub:
[[99  1]
 [ 4  5]]
Is sub a view? True
```

## Exercise 9: Structured Array
Create a structured array with fields `'name'` (U10), `'age'` (i4), and `'height'` (f8) containing 3 records. Print the array and access the `'age'` column.

```{admonition} Tip
:class: tip
Use `np.dtype([('name', 'U10'), ('age', 'i4'), ('height', 'f8')])` and pass `dtype` to `np.array()`.
```

**Expected output:**
```
[('Alice', 25, 1.65) ('Bob', 30, 1.8) ('Carol', 22, 1.7)]
Ages: [25 30 22]
```

## Exercise 10: Challenge — Memory Efficient Storage
Create a large array of 1 million float64 values (`np.random.rand(1_000_000)`). Convert it to float32 and compute the memory savings in MB. Verify that precision is reduced by comparing the sum of the two arrays.

```{admonition} Tip
:class: tip
Use `.astype(np.float32)`. Compare `nbytes` and compute `(bytes64 - bytes32) / (1024**2)` for MB.
```

**Expected output (approximate):**
```
float64 memory: 7.63 MB
float32 memory: 3.81 MB
Savings: 3.81 MB
Sum64: 500123.456  Sum32: 500123.5
Difference in sum: 0.044
```
