# Module 3: Array Creation Techniques — Exercises

## Exercise 1: zeros_like and ones_like
Given `arr = np.array([[1, 2], [3, 4]])`, create arrays of zeros and ones with the same shape using `zeros_like` and `ones_like`.

```{admonition} Tip
:class: tip
`np.zeros_like(arr)` and `np.ones_like(arr)` preserve shape and dtype.
```

**Expected output:**
```
zeros_like:
[[0 0]
 [0 0]]
ones_like:
[[1 1]
 [1 1]]
```

## Exercise 2: empty and full
Create an empty array of shape `(3, 3)` and a full array of shape `(3, 3)` filled with `7`. Print the full array; note that `empty` contains uninitialized values.

```{admonition} Tip
:class: tip
`np.empty((3, 3))` and `np.full((3, 3), 7)`.
```

**Expected output:**
```
empty (values may vary):
[[... ... ...]
 [... ... ...]
 [... ... ...]]
full:
[[7 7 7]
 [7 7 7]
 [7 7 7]]
```

## Exercise 3: eye and identity
Create a 5x5 identity matrix using both `np.eye` and `np.identity`. Print the 3x3 top-left corner of each.

```{admonition} Tip
:class: tip
`np.eye(5)` and `np.identity(5)` are equivalent.
```

**Expected output:**
```
eye:
[[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
identity (same):
[[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
```

## Exercise 4: diag
Given a 1-D array `d = np.array([1, 2, 3, 4])`, create a diagonal matrix with `d` on the diagonal. Then extract the diagonal of the result back.

```{admonition} Tip
:class: tip
`np.diag(d)` creates the matrix; `np.diag(result)` extracts the diagonal.
```

**Expected output:**
```
Diagonal matrix:
[[1 0 0 0]
 [0 2 0 0]
 [0 0 3 0]
 [0 0 0 4]]
Extracted diagonal: [1 2 3 4]
```

## Exercise 5: Random Integers
Generate a 4x4 array of random integers between 10 and 50 (inclusive) using `np.random.randint`.

```{admonition} Tip
:class: tip
`np.random.randint(10, 51, size=(4, 4))` — the upper bound is exclusive.
```

**Expected output (values will vary):**
```
[[45 12 38 27]
 [19 50 11 33]
 [42 25 16 48]
 [30 22 39 14]]
```

## Exercise 6: Random Normal Distribution
Generate 1000 samples from a standard normal distribution (`mean=0, std=1`). Print the empirical mean and standard deviation.

```{admonition} Tip
:class: tip
`np.random.randn(1000)` or `np.random.normal(0, 1, 1000)`.
```

**Expected output (approximate):**
```
Mean: 0.012
Std:  1.021
```

## Exercise 7: Random Seed for Reproducibility
Set `np.random.seed(42)`, generate 5 random floats, reset the seed, generate the same 5 again. Verify they match.

```{admonition} Tip
:class: tip
Call `np.random.seed(42)` before each `np.random.rand(5)`.
```

**Expected output:**
```
First:  [0.3745 0.9507 0.7320 0.5987 0.1560]
Second: [0.3745 0.9507 0.7320 0.5987 0.1560]
Match: True
```

## Exercise 8: Structured Array with Multiple dtypes
Create a structured array for 5 students with fields `'id'` (i4), `'score'` (f8), and `'grade'` (U1). Fill with sample data and print scores only.

```{admonition} Tip
:class: tip
Define dtype as `np.dtype([('id', 'i4'), ('score', 'f8'), ('grade', 'U1')])`.
```

**Expected output:**
```
[(1, 85.5, 'B') (2, 92.3, 'A') (3, 78.0, 'C') (4, 95.1, 'A') (5, 67.8, 'D')]
Scores: [85.5 92.3 78.  95.1 67.8]
```

## Exercise 9: fromfunction
Use `np.fromfunction` to create a 5x5 array where each element `(i, j)` equals `i * j`.

```{admonition} Tip
:class: tip
`np.fromfunction(lambda i, j: i * j, (5, 5), dtype=int)`.
```

**Expected output:**
```
[[ 0  0  0  0  0]
 [ 0  1  2  3  4]
 [ 0  2  4  6  8]
 [ 0  3  6  9 12]
 [ 0  4  8 12 16]]
```

## Exercise 10: meshgrid
Create coordinate grids for `x = np.array([0, 1, 2])` and `y = np.array([10, 20])` using `np.meshgrid`. Print both output arrays.

```{admonition} Tip
:class: tip
`np.meshgrid(x, y, indexing='ij')` or default 'xy' indexing.
```

**Expected output (with default 'xy' indexing):**
```
X:
[[0 1 2]
 [0 1 2]]
Y:
[[10 10 10]
 [20 20 20]]
```

## Exercise 11: Challenge — Multiplication Table with fromfunction
Use `np.fromfunction` to create a 10x10 multiplication table where `M[i, j] = (i+1) * (j+1)`.

```{admonition} Tip
:class: tip
The function receives `i, j` arrays. Add 1 to each before multiplying.
```

**Expected output:**
```
[[ 1  2  3  4  5  6  7  8  9 10]
 [ 2  4  6  8 10 12 14 16 18 20]
 [ 3  6  9 12 15 18 21 24 27 30]
 ...
 [10 20 30 40 50 60 70 80 90 100]]
```
