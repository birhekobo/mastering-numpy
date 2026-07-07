# Module 9: Reshaping, Combining, and Splitting — Exercises

## Exercise 1: reshape
Given `arr = np.arange(20)`, reshape it into a 4x5 array.

```{admonition} Tip
:class: tip
`arr.reshape(4, 5)` preserves the total number of elements.
```

**Expected output:**
```
[[ 0  1  2  3  4]
 [ 5  6  7  8  9]
 [10 11 12 13 14]
 [15 16 17 18 19]]
```

## Exercise 2: reshape vs resize
Create `arr = np.arange(12)`. Use `np.resize` to create a new array of shape `(4, 4)` (which repeats elements if needed). Compare with `arr.reshape(3, 4)`.

```{admonition} Tip
:class: tip
`np.resize(arr, (4, 4))` repeats the original data to fill the target shape. `.reshape()` requires the same number of elements.
```

**Expected output:**
```
reshape (3,4):
[[0 1 2 3]
 [4 5 6 7]
 [8 9 10 11]]
resize (4,4):
[[0 1 2 3]
 [4 5 6 7]
 [8 9 10 11]
 [0 1 2 3]]
```

## Exercise 3: ravel and flatten
Given `arr = np.array([[1, 2, 3], [4, 5, 6]])`, flatten it to 1-D using both `ravel` and `flatten`. Show that `ravel` returns a view (when possible) while `flatten` returns a copy.

```{admonition} Tip
:class: tip
`arr.ravel()` and `arr.flatten()`. Check `np.shares_memory(arr.ravel(), arr)`.
```

**Expected output:**
```
ravel: [1 2 3 4 5 6]
flatten: [1 2 3 4 5 6]
ravel shares memory? True
flatten shares memory? False
```

## Exercise 4: concatenate
Concatenate `a = np.array([[1, 2], [3, 4]])` and `b = np.array([[5, 6]])` vertically (row-wise).

```{admonition} Tip
:class: tip
`np.concatenate([a, b], axis=0)`. Ensure `b` has compatible shape (1, 2).
```

**Expected output:**
```
[[1 2]
 [3 4]
 [5 6]]
```

## Exercise 5: hstack and vstack
Given `a = np.array([1, 2, 3])` and `b = np.array([4, 5, 6])`, use `np.hstack` and `np.vstack` to combine them.

```{admonition} Tip
:class: tip
`np.hstack([a, b])` for horizontal, `np.vstack([a, b])` for vertical.
```

**Expected output:**
```
hstack: [1 2 3 4 5 6]
vstack:
[[1 2 3]
 [4 5 6]]
```

## Exercise 6: column_stack and row_stack
Given `a = np.array([1, 2, 3])` and `b = np.array([4, 5, 6])`, use `np.column_stack` and `np.row_stack`.

```{admonition} Tip
:class: tip
`np.column_stack([a, b])` arranges as columns; `np.row_stack([a, b])` is like `vstack`.
```

**Expected output:**
```
column_stack:
[[1 4]
 [2 5]
 [3 6]]
row_stack:
[[1 2 3]
 [4 5 6]]
```

## Exercise 7: split
Split a 1-D array `arr = np.arange(10)` into 5 equal parts using `np.split`.

```{admonition} Tip
:class: tip
`np.split(arr, 5)` divides into 5 arrays of equal size.
```

**Expected output:**
```
[array([0, 1]), array([2, 3]), array([4, 5]), array([6, 7]), array([8, 9])]
```

## Exercise 8: vsplit and hsplit
Given `arr = np.arange(24).reshape(4, 6)`, split it into 2 equal parts vertically (`vsplit`) and 3 equal parts horizontally (`hsplit`).

```{admonition} Tip
:class: tip
`np.vsplit(arr, 2)` and `np.hsplit(arr, 3)`.
```

**Expected output:**
```
vsplit into 2 (shape each: (2, 6)):
[[ 0  1  2  3  4  5]
 [ 6  7  8  9 10 11]]
[[12 13 14 15 16 17]
 [18 19 20 21 22 23]]

hsplit into 3 (shape each: (4, 2)):
[[ 0  1]
 [ 6  7]
 [12 13]
 [18 19]]
[[ 2  3]
 [ 8  9]
 [14 15]
 [20 21]]
[[ 4  5]
 [10 11]
 [16 17]
 [22 23]]
```

## Exercise 9: sort and argsort
Given `arr = np.array([45, 12, 78, 34, 23, 56, 89, 11])`, sort it and also get the indices that would sort it using `np.argsort`.

```{admonition} Tip
:class: tip
`np.sort(arr)` returns a sorted copy. `np.argsort(arr)` gives the permutation indices.
```

**Expected output:**
```
Sorted: [11 12 23 34 45 56 78 89]
Indices: [7 1 4 3 0 5 2 6]
```

## Exercise 10: lexsort
Given `names = np.array(['Alice', 'Bob', 'Charlie', 'Alice', 'Bob'])` and `scores = np.array([85, 92, 78, 90, 88])`, sort first by name, then by score using `np.lexsort`.

```{admonition} Tip
:class: tip
`idx = np.lexsort((scores, names))` sorts by names first, then scores.
```

**Expected output:**
```
Sorted:
Alice  85
Alice  90
Bob    88
Bob    92
Charlie 78
```

## Exercise 11: Challenge — Transpose and Axis Swap
Create a 3-D array `arr = np.arange(24).reshape(2, 3, 4)`. Transpose it to shape `(4, 3, 2)` using `.transpose()` and also using `.swapaxes()`. Verify the resulting shape.

```{admonition} Tip
:class: tip
`arr.transpose(2, 1, 0)` or `arr.swapaxes(0, 2).swapaxes(1, 2)`.
```

**Expected output:**
```
Original shape: (2, 3, 4)
transpose(2,1,0) shape: (4, 3, 2)
swapaxes result same shape: (4, 3, 2)
Reshaping preserves total elements: True
```
