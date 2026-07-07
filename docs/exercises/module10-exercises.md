# Module 10: Performance and Vectorization — Exercises

## Exercise 1: Python Loop vs NumPy Vectorization
Create `arr = np.arange(1_000_000)`. Compute the square of each element using a Python for-loop and using NumPy vectorization. Time both approaches.

```{admonition} Tip
:class: tip
Use `%%timeit` in a notebook or `time.perf_counter()` for timing.
```

**Expected output:**
```
Loop: 0.345 seconds
Vectorized: 0.002 seconds
Speedup: 172x
```

## Exercise 2: in1d for Set Operations
Given `a = np.arange(0, 10000, 2)` (even numbers) and `b = np.arange(0, 10000, 3)` (multiples of 3), use `np.in1d` to find numbers in `a` that also appear in `b`.

```{admonition} Tip
:class: tip
`np.in1d(a, b)` returns a boolean array. Sum it for the count.
```

**Expected output:**
```
Numbers in both: 1667
```

## Exercise 3: Memory Layout — C vs Fortran
Create a large 2-D array `arr = np.random.rand(1000, 1000)`. Compare the time to sum along axis=0 (C-contiguous) vs axis=1. Explain the difference.

```{admonition} Tip
:class: tip
C-contiguous (row-major): summing along axis=1 is faster. Use `time.perf_counter()`.
```

**Expected output (timings will vary):**
```
Sum axis=0 (slow): 0.0082 s
Sum axis=1 (fast): 0.0031 s
```

## Exercise 4: Broadcasting vs Tile
Given `arr = np.ones((1000, 100))` and `row = np.ones(100)`, add `row` to every row of `arr` using broadcasting and using `np.tile`. Time both.

```{admonition} Tip
:class: tip
Broadcasting: `arr + row`. Tile: `arr + np.tile(row, (1000, 1))`.
```

**Expected output:**
```
Broadcasting: 0.0012 s
Tiling: 0.0085 s
```

## Exercise 5: einsum for Einstein Notation
Given `A = np.random.rand(100, 50)` and `B = np.random.rand(50, 200)`, compute the matrix product using `np.dot` and `np.einsum`. Time both.

```{admonition} Tip
:class: tip
`np.einsum('ij,jk->ik', A, B)`.
```

**Expected output:**
```
dot:   0.0020 s
einsum: 0.0025 s
```

## Exercise 6: Vectorized Conditional with np.where
Given `arr = np.random.rand(10_000_000)`, replace values > 0.5 with 1 and values <= 0.5 with 0 using a loop and using `np.where`. Time both.

```{admonition} Tip
:class: tip
`np.where(arr > 0.5, 1, 0)` is fully vectorized.
```

**Expected output:**
```
Loop: 1.234 s
np.where: 0.045 s
Speedup: 27x
```

## Exercise 7: Stride Tricks — Sliding Window
Given `arr = np.arange(20)`, create a sliding window view of size 4 using `np.lib.stride_tricks.sliding_window_view`.

```{admonition} Tip
:class: tip
`np.lib.stride_tricks.sliding_window_view(arr, window_shape=4)`.
```

**Expected output:**
```
[[ 0  1  2  3]
 [ 1  2  3  4]
 [ 2  3  4  5]
 ...
 [15 16 17 18]
 [16 17 18 19]]
```

## Exercise 8: as_strided (Advanced)
Use `np.lib.stride_tricks.as_strided` to create an overlapping 2x2 block view from a 4x4 array without copying data.

```{admonition} Tip
:class: tip
Compute strides: `itemsize = arr.itemsize`; new strides = `(arr.strides[0], arr.strides[1], arr.strides[0], arr.strides[1])`. New shape = `(3, 3, 2, 2)` for blocks.
```

**Expected output:**
```
arr:
[[ 0  1  2  3]
 [ 4  5  6  7]
 [ 8  9 10 11]
 [12 13 14 15]]
First 2x2 block:
[[0 1]
 [4 5]]
Shares memory? True
```

## Exercise 9: Vectorized String Operations
Given `names = np.array(['alice', 'bob', 'charlie', 'david'])`, use `np.char` to capitalize them and add a prefix `'Mr. '`.

```{admonition} Tip
:class: tip
`np.char.capitalize(names)` and then `np.char.add('Mr. ', capitalized)` or use Python-style with `np.char`.
```

**Expected output:**
```
['Mr. Alice' 'Mr. Bob' 'Mr. Charlie' 'Mr. David']
```

## Exercise 10: Challenge — Optimized Distance Matrix
Given two sets of 3D points `A = np.random.rand(1000, 3)` and `B = np.random.rand(500, 3)`, compute the Euclidean distance between every point in A and every point in B using:
1. A double for-loop
2. Broadcasting
3. `np.linalg.norm` with broadcasting

Time all three and report the speedups.

```{admonition} Tip
:class: tip
Broadcasting: `np.sqrt(((A[:, np.newaxis, :] - B[np.newaxis, :, :])**2).sum(axis=2))`. Norm: `np.linalg.norm(A[:, np.newaxis] - B, axis=2)`.
```

**Expected output (timings approximate):**
```
Loop: 12.345 s
Broadcasting: 0.045 s
linalg.norm: 0.052 s
Speedup (broadcasting vs loop): 274x
```
