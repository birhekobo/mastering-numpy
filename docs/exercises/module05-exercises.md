# Module 5: Universal Functions and Broadcasting — Exercises

## Exercise 1: Element-wise Ufuncs
Compute `sin`, `cos`, and `tan` for `arr = np.array([0, np.pi/4, np.pi/2, np.pi])`.

```{admonition} Tip
:class: tip
Use `np.sin(arr)`, `np.cos(arr)`, `np.tan(arr)`.
```

**Expected output:**
```
sin:  [0.         0.70710678 1.         0.        ]
cos:  [ 1.00000000e+00  7.07106781e-01  6.12323400e-17 -1.00000000e+00]
tan:  [0.00000000e+00 1.         1.63312394e+16 0.        ]
```

## Exercise 2: add.reduce
Use the `reduce` method of `np.add` to compute the sum of `arr = np.arange(1, 101)`.

```{admonition} Tip
:class: tip
`np.add.reduce(arr)` is equivalent to `arr.sum()`.
```

**Expected output:**
```
Sum 1 to 100: 5050
```

## Exercise 3: accumulate
Use `np.multiply.accumulate` to compute factorials from 1 to 10.

```{admonition} Tip
:class: tip
`np.multiply.accumulate(np.arange(1, 11))` gives cumulative products.
```

**Expected output:**
```
Factorials 1-10: [      1       2       6      24     120     720    5040   40320  362880 3628800]
```

## Exercise 4: Basic Broadcasting
Add a 1-D array `row = np.array([1, 2, 3])` to each row of a 2-D array `matrix = np.ones((4, 3))`.

```{admonition} Tip
:class: tip
Broadcasting aligns dimensions from the right. `matrix + row` works because `row` is broadcast across rows.
```

**Expected output:**
```
[[2. 3. 4.]
 [2. 3. 4.]
 [2. 3. 4.]
 [2. 3. 4.]]
```

## Exercise 5: Broadcasting with Column Vector
Given `matrix = np.ones((4, 3))` and `col = np.array([[10], [20], [30], [40]])`, add `col` to each column.

```{admonition} Tip
:class: tip
`matrix + col` broadcasts because shapes are `(4,3)` and `(4,1)`.
```

**Expected output:**
```
[[11. 11. 11.]
 [21. 21. 21.]
 [31. 31. 31.]
 [41. 41. 41.]]
```

## Exercise 6: outer Product
Compute the outer product of `a = np.array([1, 2, 3])` and `b = np.array([10, 20, 30])` using `np.multiply.outer`.

```{admonition} Tip
:class: tip
`np.multiply.outer(a, b)` returns a 3x3 matrix.
```

**Expected output:**
```
[[ 10  20  30]
 [ 20  40  60]
 [ 30  60  90]]
```

## Exercise 7: Aggregation with Axis
Given `arr = np.arange(12).reshape(3, 4)`, compute the sum along axis=0 and axis=1.

```{admonition} Tip
:class: tip
`arr.sum(axis=0)` sums over rows (column-wise); `arr.sum(axis=1)` sums over columns (row-wise).
```

**Expected output:**
```
Axis 0 (column-wise): [12 15 18 21]
Axis 1 (row-wise):    [ 6 22 38]
```

## Exercise 8: Scientific Calculation — Distance Matrix
Given `points = np.array([[0, 0], [1, 1], [2, 2], [3, 3]])`, compute the Euclidean distance between every pair of points using broadcasting.

```{admonition} Tip
:class: tip
Reshape to `(4,1,2)` and `(1,4,2)` so broadcasting computes all pairwise differences: `np.sqrt(((points[:, np.newaxis] - points[np.newaxis, :])**2).sum(axis=2))`.
```

**Expected output:**
```
[[0.         1.41421356 2.82842712 4.24264069]
 [1.41421356 0.         1.41421356 2.82842712]
 [2.82842712 1.41421356 0.         1.41421356]
 [4.24264069 2.82842712 1.41421356 0.        ]]
```

## Exercise 9: clip and where
Given `arr = np.array([-10, -5, 0, 5, 10, 15, 20])`, clip all values to the range `[0, 10]` using `np.clip`, and also using `np.where`.

```{admonition} Tip
:class: tip
`np.clip(arr, 0, 10)` or `np.where(arr < 0, 0, np.where(arr > 10, 10, arr))`.
```

**Expected output:**
```
Clip:     [ 0  0  0  5 10 10 10]
Where:    [ 0  0  0  5 10 10 10]
```

## Exercise 10: Challenge — Mandelbrot Set Step
Implement one iteration of the Mandelbrot set computation: given a complex plane grid `c` of shape `(500, 500)`, initialize `z = np.zeros_like(c)`, then perform `z = z**2 + c` for 50 iterations. After all iterations, count the number of points where `|z| <= 2`. Use broadcasting to create the complex grid: `X, Y = np.meshgrid(np.linspace(-2, 1, 500), np.linspace(-1.5, 1.5, 500))`, then `c = X + 1j*Y`.

```{admonition} Tip
:class: tip
Use a for-loop over iterations. Track `mask = np.abs(z) <= 2` after each iteration but keep computing for all points (or use `z[~mask] = 0` to avoid overflow).
```

**Expected output (approximate):**
```
Points in set: 48215
```
