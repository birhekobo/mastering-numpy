# Module 4: Indexing and Slicing — Exercises

## Exercise 1: Basic Indexing
Given `arr = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])`, extract the element `50` using integer indexing.

```{admonition} Tip
:class: tip
Use `arr[row, col]` with row=1, col=1.
```

**Expected output:**
```
50
```

## Exercise 2: Row and Column Slicing
From the same 3x3 array, extract the first two rows and the last two columns.

```{admonition} Tip
:class: tip
`arr[0:2, 1:3]` selects rows 0-1 and columns 1-2.
```

**Expected output:**
```
[[20 30]
 [50 60]]
```

## Exercise 3: Stepped Slicing
Create `arr = np.arange(20)`. Extract every third element starting from index 1.

```{admonition} Tip
:class: tip
Use `arr[start:stop:step]` → `arr[1::3]`.
```

**Expected output:**
```
[ 1  4  7 10 13 16 19]
```

## Exercise 4: Fancy Indexing
Given `arr = np.arange(10, 20)`, use fancy indexing (a list of indices) to extract elements at positions `[0, 3, 7, 9]`.

```{admonition} Tip
:class: tip
`arr[[0, 3, 7, 9]]` returns a copy.
```

**Expected output:**
```
[10 13 17 19]
```

## Exercise 5: Boolean Masking
Create `arr = np.array([12, 25, 8, 17, 30, 5, 22])`. Use boolean indexing to extract all values greater than 15.

```{admonition} Tip
:class: tip
`arr[arr > 15]` returns elements where the condition is True.
```

**Expected output:**
```
[25 17 30 22]
```

## Exercise 6: Conditional Replacement
Given `arr = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])`, replace all even numbers with `-1`.

```{admonition} Tip
:class: tip
Use `arr[arr % 2 == 0] = -1`.
```

**Expected output:**
```
[[ 1 -1  3]
 [-1  5 -1]
 [ 7 -1  9]]
```

## Exercise 7: Image-Like Data Extraction
Create a 6x6 grayscale image (values 0-255) using `np.random.randint(0, 256, (6, 6))`. Extract the central 2x2 block.

```{admonition} Tip
:class: tip
For a 6x6 image, the center 2x2 starts at row=2, col=2: `img[2:4, 2:4]`.
```

**Expected output (values will vary):**
```
Center 2x2 block:
[[124 231]
 [ 67 189]]
```

## Exercise 7: where() Function
Given `arr = np.array([-5, 3, -1, 8, -2, 7])`, use `np.where` to replace negative numbers with 0 and keep positives as-is.

```{admonition} Tip
:class: tip
`np.where(arr < 0, 0, arr)` returns a new array.
```

**Expected output:**
```
[0 3 0 8 0 7]
```

## Exercise 8: 2D Boolean Masking
Create a 5x5 array of random integers 0-100. Use boolean indexing to find all values between 20 and 60. Print the values and their count.

```{admonition} Tip
:class: tip
Use `(arr > 20) & (arr < 60)` as the condition. Count with `.sum()`.
```

**Expected output (values will vary):**
```
Values between 20 and 60: [45 23 57 34 52 39 48 55]
Count: 8
```

## Exercise 9: Diagonal Extraction
Given `arr = np.arange(1, 26).reshape(5, 5)`, extract the main diagonal and the anti-diagonal using indexing.

```{admonition} Tip
:class: tip
Main: `arr[range(5), range(5)]`. Anti: `arr[range(5), range(4, -1, -1)]`. Or use `np.diag(arr)`.
```

**Expected output:**
```
Main diagonal: [ 1  7 13 19 25]
Anti-diagonal: [ 5  9 13 17 21]
```

## Exercise 10: 3D Array Indexing
Create a 3-D array with shape `(3, 4, 5)` filled with random integers. Extract the second "layer" (index 1) as a 2-D array.

```{admonition} Tip
:class: tip
`arr[1, :, :]` or `arr[1]` extracts the second 2-D slice.
```

**Expected output (values will vary):**
```
Shape of extracted slice: (4, 5)
Slice:
[[... ... ... ... ...]
 [... ... ... ... ...]
 [... ... ... ... ...]
 [... ... ... ... ...]]
```

## Exercise 11: Challenge — Checkerboard
Create an 8x8 array of zeros and set alternating squares to 1 to produce a checkerboard pattern.

```{admonition} Tip
:class: tip
Use `arr[::2, ::2] = 1` and `arr[1::2, 1::2] = 1`.
```

**Expected output:**
```
[[1 0 1 0 1 0 1 0]
 [0 1 0 1 0 1 0 1]
 [1 0 1 0 1 0 1 0]
 [0 1 0 1 0 1 0 1]
 [1 0 1 0 1 0 1 0]
 [0 1 0 1 0 1 0 1]
 [1 0 1 0 1 0 1 0]
 [0 1 0 1 0 1 0 1]]
```
